from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from scholarrag.cli import app as cli_app
from scholarrag.evaluation.calibration import calibrate
from scholarrag.evaluation.compare import (
    compare_runs,
    comparison_markdown,
    paired_test,
    resolve_run,
)
from scholarrag.evaluation.variants import PRESETS, parse_variant
from scholarrag.service import ScholarRAG


def test_paired_test_known_values() -> None:
    t = paired_test([0.0] * 10, [1.0] * 10, n_iter=5000)
    assert t["delta"] == 1.0 and t["wins"] == 10 and t["ci95"] == [1.0, 1.0]
    assert t["p_value"] < 0.01  # only 2 of 1024 sign patterns are this extreme
    same = paired_test([0.5, 1.0], [0.5, 1.0])
    assert same["p_value"] == 1.0 and same["ties"] == 2
    mixed = paired_test([0, 1, 0, 1], [1, 0, 1, 0])
    assert mixed["delta"] == 0 and mixed["p_value"] > 0.5
    assert paired_test([], [])["p_value"] is None
    with pytest.raises(ValueError):
        paired_test([1.0], [])


def _write_run(root: Path, name: str, rows: list[dict[str, Any]], mode: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps(
        {"n_questions": len(rows), "mrr": sum(r.get("rr", 0) for r in rows) / len(rows)}
    ))
    (d / "config.yaml").write_text(f"retrieval:\n  mode: {mode}\npaths:\n  runs_dir: {name}\n")
    (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return d


def _row(i: int, rr: float | None, answerable: bool = True, **extra: Any) -> dict[str, Any]:
    row = {"id": f"q{i}", "question": f"question {i}", "answerable": answerable, **extra}
    if rr is not None:
        row.update(rr=rr, **{"recall@5": float(rr > 0)})
    return row


def test_compare_runs(tmp_path: Path) -> None:
    a = _write_run(tmp_path, "a", [_row(1, 1.0), _row(2, 0.0), _row(3, 0.5),
                                   _row(4, None, False)], "dense")
    b = _write_run(tmp_path, "b", [_row(1, 1.0), _row(2, 1.0), _row(3, 0.25),
                                   _row(4, None, False), _row(5, 1.0)], "hybrid")
    cmp = compare_runs(a, b)
    assert cmp["n_common"] == 4 and cmp["only_in_b"] == ["q5"]
    assert cmp["config_diff"] == {"retrieval.mode": ["dense", "hybrid"]}  # paths ignored
    rr = cmp["paired"]["rr"]
    assert rr["n"] == 3 and rr["wins"] == 1 and rr["losses"] == 1 and rr["ties"] == 1
    assert rr["delta"] == pytest.approx(0.25)
    assert cmp["regressions"][0]["id"] == "q3" and cmp["improvements"][0]["id"] == "q2"
    assert "mrr" in cmp["metrics"] and "n_questions" not in cmp["metrics"]
    md = comparison_markdown(cmp)
    assert "| retrieval.mode | dense | hybrid |" in md and "| rr | 3 |" in md

    other = _write_run(tmp_path, "c", [{**_row(1, 1.0), "question": "different"}], "dense")
    with pytest.raises(ValueError, match="same gold set"):
        compare_runs(a, other)
    assert resolve_run(tmp_path, "a") == a and resolve_run(tmp_path / "x", a) == a
    with pytest.raises(FileNotFoundError):
        resolve_run(tmp_path, "../a")


def test_refusal_correct_is_paired(tmp_path: Path) -> None:
    rows_a = [_row(1, 1.0, refused=True), _row(2, None, False, refused=False)]
    rows_b = [_row(1, 1.0, refused=False), _row(2, None, False, refused=True)]
    cmp = compare_runs(_write_run(tmp_path, "a", rows_a, "dense"),
                       _write_run(tmp_path, "b", rows_b, "dense"))
    t = cmp["paired"]["refusal_correct"]
    assert t["mean_a"] == 0.0 and t["mean_b"] == 1.0


def test_calibrate(tmp_path: Path) -> None:
    rows = [_row(i, 1.0, top_dense_score=s) for i, s in enumerate([0.8, 0.7, 0.65])]
    rows += [_row(10 + i, None, False, top_dense_score=s) for i, s in enumerate([0.3, 0.4])]
    rows.append(_row(20, None, False, top_dense_score=None))  # nothing retrieved -> 0.0
    run = _write_run(tmp_path, "r", rows, "dense")
    res = calibrate(run, current=None)
    rec = res["recommended"]
    assert rec["min_score"] == pytest.approx(0.525)
    assert rec["balanced_accuracy"] == 1.0 and res["separable"]
    assert res["current"]["refusal_accuracy_not_in_corpus"] == 0.0
    assert res["warning"] and "3 not-in-corpus" in res["warning"]

    only_pos = _write_run(tmp_path, "p", rows[:3], "dense")
    with pytest.raises(ValueError, match="not-in-corpus"):
        calibrate(only_pos)
    old = _write_run(tmp_path, "o", [_row(1, 1.0)], "dense")
    with pytest.raises(ValueError, match="predates"):
        calibrate(old)


def test_parse_variant() -> None:
    assert parse_variant("hybrid") == ("hybrid", PRESETS["hybrid"])
    assert parse_variant("k10:retrieval.top_k=10,rerank.enabled=true") == (
        "k10", {"retrieval": {"top_k": 10}, "rerank": {"enabled": True}}
    )
    for bad in ("nope", "x:", "x:top_k=3", "x:retrieval.top_k", "x:chunking.size=300"):
        with pytest.raises(ValueError):
            parse_variant(bad)


# CLI end to end ----------------------------------------------------------------
@pytest.fixture
def cli_env(service: ScholarRAG, tmp_path: Path) -> tuple[list[str], Path]:
    p = service.settings.paths
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"paths:\n  db_path: {p.db_path}\n  index_dir: {p.index_dir}\n"
                   f"  runs_dir: {p.runs_dir}\nembedding:\n  provider: hash\n"
                   "chunking:\n  size: 200\n  overlap: 40\nllm:\n  provider: fake\n")
    docs = {d.title: d.id for d in service.registry.list_documents()}
    gold = tmp_path / "gold.jsonl"
    items = [
        {"question": "dense retrieval grounding hallucination",
         "expected_docs": [docs["Example RAG Paper"]]},
        {"question": "BM25 reciprocal rank fusion hybrid",
         "expected_docs": [docs["Hybrid Sparse and Dense Retrieval Study"]]},
        {"question": "message passing molecules atoms", "expected_docs": [docs["GNN Molecules"]]},
        {"question": "best pizza dough hydration", "expected_docs": []},
    ]
    gold.write_text("\n".join(json.dumps(i) for i in items))
    return ["--config", str(cfg)], gold


def test_cli_sweep_compare_calibrate(cli_env: tuple[list[str], Path], tmp_path: Path) -> None:
    base, gold = cli_env
    runner = CliRunner()
    r = runner.invoke(cli_app, [*base, "sweep", str(gold), "-v", "dense", "-v", "hybrid",
                                "-v", "k3:retrieval.top_k=3", "--name", "abl"])
    assert r.exit_code == 0, r.output
    assert "| dense |" in r.output and "hybrid vs dense: rr" in r.output
    runs = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert len(runs) == 3 and all("-abl-" in n for n in runs)

    dense = next(n for n in runs if n.endswith("abl-dense"))
    hybrid = next(n for n in runs if n.endswith("abl-hybrid"))
    report = tmp_path / "cmp.md"
    r = runner.invoke(cli_app, [*base, "compare", dense, hybrid, "-o", str(report)])
    assert r.exit_code == 0, r.output
    assert "retrieval.mode | dense | hybrid" in report.read_text()
    r = runner.invoke(cli_app, [*base, "compare", dense, "nope"])
    assert r.exit_code == 1

    r = runner.invoke(cli_app, [*base, "calibrate", dense])
    assert r.exit_code == 0, r.output
    assert "recommended: min_score=" in r.output and "1 not-in-corpus" in r.output
    r = runner.invoke(cli_app, [*base, "calibrate", dense, "--json"])
    assert json.loads(r.output)["n_not_in_corpus"] == 1

    for bad in (["-v", "chunking:chunking.size=10"], ["-v", "dense", "-v", "dense"]):
        r = runner.invoke(cli_app, [*base, "sweep", str(gold), *bad])
        assert r.exit_code == 1


def test_sweep_generate(service: ScholarRAG, cli_env: tuple[list[str], Path]) -> None:
    _, gold = cli_env
    results = service.sweep(gold, [parse_variant("dense"),
                                   parse_variant("strict:retrieval.min_score=0.99")],
                            generate=True)
    (_, _, base), (_, strict_dir, strict) = results
    assert "faithfulness" in base
    assert strict["refusal_accuracy_not_in_corpus"] == 1.0
    assert strict["false_refusal_rate"] == 1.0  # everything refused below the threshold
    cmp = compare_runs(results[0][1], strict_dir)
    assert cmp["config_diff"] == {"retrieval.min_score": [None, 0.99]}


def test_cli_rechunk(cli_env: tuple[list[str], Path]) -> None:
    base, _ = cli_env
    runner = CliRunner()
    r = runner.invoke(cli_app, [*base, "index", "--rechunk", "--strategy", "section"])
    assert r.exit_code == 0, r.output
    assert "Re-chunked 3 documents" in r.output and "(section)" in r.output
    r = runner.invoke(cli_app, [*base, "index", "--strategy", "section"])
    assert r.exit_code == 1
