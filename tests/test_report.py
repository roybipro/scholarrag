"""M7: ablation matrix, error analysis and the results-section draft."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from scholarrag.cli import app as cli_app
from scholarrag.evaluation.ablation import load_manifest, run_ablation
from scholarrag.evaluation.errors import analyse, categorise, errors_markdown
from scholarrag.evaluation.report import (
    bootstrap_ci,
    build_report,
    holm,
    report_latex,
    report_markdown,
)
from scholarrag.evaluation.variants import parse_variant
from scholarrag.service import ScholarRAG


def test_holm_and_bootstrap() -> None:
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    assert holm({"a": 0.6, "b": 0.9}) == {"a": 1.0, "b": 1.0}
    assert holm({}) == {}
    vals = [0.0, 1.0] * 20
    ci = bootstrap_ci(vals)
    assert ci is not None and ci[0] < 0.5 < ci[1]
    assert bootstrap_ci(vals) == ci and bootstrap_ci([1.0]) is None


def _row(i: int, answerable: bool = True, rank: int | None = 1, **gen: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"id": f"q{i}", "question": f"question {i}", "answerable": answerable,
                           "tags": gen.pop("tags", [])}
    if answerable:
        rr = 0.0 if rank is None else 1 / rank
        row.update(first_hit_rank=rank, rr=rr, **{"recall@5": float(bool(rank and rank <= 5)),
                                                  "recall@1": float(rank == 1)})
    row.update(gen)
    return row


def test_categorise_follows_pipeline_order() -> None:
    gen = {"refused": False, "faithfulness": 1.0, "invalid_citations": []}
    assert categorise(_row(1, rank=None, **gen), 5) == "retrieval_miss"
    assert categorise(_row(1, rank=7, **gen), 5) == "retrieval_miss"  # beyond the answer's k
    assert categorise(_row(1, **{**gen, "refused": True}), 5) == "false_refusal"
    assert categorise(_row(1, **{**gen, "faithfulness": 0.5}), 5) == "unfaithful"
    assert categorise(_row(1, **{**gen, "invalid_citations": [9]}), 5) == "invalid_citation"
    assert categorise(_row(1, rank=3, **gen), 5) == "ranked_low"
    assert categorise(_row(1, **gen), 5) == "correct"
    assert categorise(_row(1, rank=None), 5) == "retrieval_miss"  # retrieval-only run
    assert categorise(_row(1, rank=2), 5) == "ranked_low"
    assert categorise(_row(2, False, refused=True), 5) == "correct_refusal"
    assert categorise(_row(2, False, refused=False), 5) == "answered_out_of_corpus"
    assert categorise(_row(2, False), 5) is None  # can't judge without an answer


def _write_run(root: Path, name: str, rows: list[dict[str, Any]], metrics: dict[str, Any],
               mode: str = "dense", strategy: str = "fixed") -> str:
    d = root / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps(metrics))
    (d / "config.yaml").write_text(
        f"chunking:\n  strategy: {strategy}\n  size: 800\n  overlap: 150\n"
        f"retrieval:\n  mode: {mode}\n  top_k: 5\n  candidates: 30\n"
        "embedding:\n  model: BAAI/bge-small-en-v1.5\nllm:\n  provider: ollama\n"
        "  model: llama3.1:8b\nfaithfulness:\n  model: qwen2.5:14b\nseed: 42\n")
    (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return name


def _gen_rows(ranks: list[int | None], faith: list[float]) -> list[dict[str, Any]]:
    rows = [
        _row(i, rank=r, refused=False, faithfulness=f, invalid_citations=[],
             tags=["factual" if i % 2 else "comparison"],
             claims=[{"text": f"claim {i}", "label": "supported" if f == 1 else "unsupported",
                      "rationale": "not in passage" if f < 1 else None}])
        for i, (r, f) in enumerate(zip(ranks, faith, strict=True))
    ]
    rows.append(_row(99, False, refused=True, tags=["not_in_corpus"]))
    return rows


def test_analyse_and_markdown(tmp_path: Path) -> None:
    name = _write_run(tmp_path, "r", _gen_rows([1, 2, None, 1], [1.0, 1.0, 1.0, 0.5]),
                      {"mrr": 0.6})
    a = analyse(tmp_path / name)
    assert a["counts"] == {"correct": 1, "ranked_low": 1, "retrieval_miss": 1,
                           "unfaithful": 1, "correct_refusal": 1}
    assert sum(a["counts"].values()) == a["n_questions"] == 5
    assert a["per_tag"]["not_in_corpus"]["refusal_correct"] == 1.0
    assert a["flagged_claims"] == [{"id": "q3", "claim": "claim 3", "label": "unsupported",
                                    "rationale": "not in passage"}]
    md = errors_markdown(a)
    assert "| retrieval_miss | 1 | 20% | q2 |" in md and "## Claims the judge" in md


def test_per_tag_failures(tmp_path: Path) -> None:
    name = _write_run(tmp_path, "r", _gen_rows([1, None, 1, 1], [1.0, 1.0, 1.0, 0.5]),
                      {"mrr": 0.75})
    per_tag = analyse(tmp_path / name)["per_tag"]
    assert per_tag["factual"]["failures"] == {"retrieval_miss": 1, "unfaithful": 1}
    assert per_tag["comparison"]["failures"] == {}
    assert per_tag["factual"]["mrr"] == 0.5


def test_build_report(tmp_path: Path) -> None:
    n = 12
    base = _write_run(tmp_path, "base", _gen_rows([2] * n, [0.5] * n),
                      {"mrr": 0.5, "recall@1": 0.0, "recall@5": 1.0, "faithfulness": 0.5,
                       "refusal_accuracy_not_in_corpus": 1.0, "false_refusal_rate": 0.0,
                       "invalid_citation_rate": 0.0, "p95_generate_ms": 2500.0})
    better = _write_run(tmp_path, "better", _gen_rows([1] * n, [1.0] * n),
                        {"mrr": 1.0, "recall@1": 1.0, "recall@5": 1.0, "faithfulness": 1.0,
                         "refusal_accuracy_not_in_corpus": 1.0, "false_refusal_rate": 0.0,
                         "invalid_citation_rate": 0.0}, mode="hybrid", strategy="section")
    same = _write_run(tmp_path, "same", _gen_rows([2] * n, [0.5] * n),
                      {"mrr": 0.5, "recall@1": 0.0, "recall@5": 1.0, "faithfulness": 0.5},
                      mode="hybrid")
    rep = build_report(tmp_path, [{"run_id": base}, {"run_id": better}, {"run_id": same}])
    b, s = rep["conditions"][1], rep["conditions"][2]
    assert (b["chunking"], b["variant"]) == ("section", "hybrid")
    assert b["vs_baseline"]["mrr"]["delta"] == 0.5 and b["vs_baseline"]["mrr"]["wins"] == n
    assert b["vs_baseline"]["mrr"]["p_holm"] < 0.01
    assert s["vs_baseline"]["mrr"]["p_holm"] == 1.0
    assert rep["best"] == "better" and rep["setup"]["judge"] == "ollama:qwen2.5:14b"
    assert rep["setup"]["n_answerable"] == n and rep["setup"]["n_not_in_corpus"] == 1

    md = report_markdown(rep)
    # Ties are all bold (R@5 = 1.000 for both).
    assert ("| section | hybrid | **1.000** | **1.000** | **1.000** [1.000, 1.000] | +0.500 | "
            "< 0.001 |") in md
    assert "Holm-corrected across the 2 comparisons" in md
    assert "reranked variants" not in md  # no condition used the reranker
    assert "## Generation" in md and "| 2.5 |" in md
    assert "Only 12 answerable questions" in md and "TODO" in md
    tex = report_latex(rep)
    assert "\\toprule" in tex and "\\textbf{1.000}$^{*}$" in tex and "tab:generation" in tex

    other = _write_run(tmp_path, "other", [_row(1)], {"mrr": 1.0})
    with pytest.raises(ValueError, match="same gold set"):
        build_report(tmp_path, [{"run_id": base}, {"run_id": other}])
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path, [{"run_id": "missing"}])
    with pytest.raises(ValueError):
        build_report(tmp_path, [])


# end to end ------------------------------------------------------------------------
@pytest.fixture
def gold(service: ScholarRAG, tmp_path: Path) -> Path:
    docs = {d.title: d.id for d in service.registry.list_documents()}
    items = [
        {"question": "dense retrieval grounding hallucination",
         "expected_docs": [docs["Example RAG Paper"]], "tags": ["factual"]},
        {"question": "BM25 reciprocal rank fusion hybrid",
         "expected_docs": [docs["Hybrid Sparse and Dense Retrieval Study"]], "tags": ["factual"]},
        {"question": "message passing molecules atoms", "expected_docs": [docs["GNN Molecules"]],
         "tags": ["comparison"]},
        {"question": "best pizza dough hydration", "expected_docs": [], "tags": ["not_in_corpus"]},
    ]
    path = tmp_path / "gold.jsonl"
    path.write_text("\n".join(json.dumps(i) for i in items))
    return path


def test_ablation_leaves_user_index_untouched(service: ScholarRAG, gold: Path) -> None:
    p = service.settings.paths
    before_chunks = [c.id for c in service.registry.all_chunks()]
    index_file = p.index_dir / f"{service.settings.index.name}.faiss"
    before_index = index_file.read_bytes()

    out = run_ablation(service, gold, ["fixed", "section"],
                       [parse_variant("dense"), parse_variant("hybrid")],
                       generate=True, name="thesis v1")
    manifest = load_manifest(p.runs_dir, out.name)
    assert manifest == load_manifest(p.runs_dir, str(out))
    assert [(c["chunking"], c["variant"]) for c in manifest["conditions"]] == [
        ("fixed", "dense"), ("fixed", "hybrid"), ("section", "dense"), ("section", "hybrid")]
    assert manifest["baseline"] == manifest["conditions"][0]["run_id"]
    assert all(c["n_docs"] == 3 for c in manifest["conditions"])
    assert not (out / "work").exists()  # scratch copies (with paper text) removed
    assert out.name.endswith("-thesis-v1")

    # The run for section chunking really used section chunks, and says so...
    sec_run = p.runs_dir / manifest["conditions"][2]["run_id"]
    assert yaml.safe_load((sec_run / "config.yaml").read_text())["chunking"]["strategy"] \
        == "section"
    # ...while the user's own registry and index are byte-for-byte unchanged.
    assert [c.id for c in service.registry.all_chunks()] == before_chunks
    assert index_file.read_bytes() == before_index
    assert service.index.chunking is not None
    assert service.index.chunking["strategy"] == "fixed"

    rep = build_report(p.runs_dir, manifest["conditions"], source=manifest["id"])
    md = report_markdown(rep)
    assert "## Generation" in md and md.count("| section |") >= 2
    assert "with section chunking" in md

    with pytest.raises(ValueError, match="unknown chunking"):
        run_ablation(service, gold, ["semantic"], [parse_variant("dense")])
    with pytest.raises(FileNotFoundError):
        load_manifest(p.runs_dir, "../etc")


def test_cli_ablate_errors_report(service: ScholarRAG, gold: Path, tmp_path: Path) -> None:
    p = service.settings.paths
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"paths:\n  db_path: {p.db_path}\n  index_dir: {p.index_dir}\n"
                   f"  runs_dir: {p.runs_dir}\nembedding:\n  provider: hash\n"
                   "chunking:\n  size: 200\n  overlap: 40\n")
    runner = CliRunner()
    base = ["--config", str(cfg)]
    r = runner.invoke(cli_app, [*base, "ablate", str(gold), "-c", "section", "-v", "dense",
                                "-v", "hybrid", "--name", "cli"])
    assert r.exit_code == 0, r.output
    assert "| section | hybrid |" in r.output and "scholarrag report --ablation" in r.output
    abl = r.output.split("Ablation ")[1].split(".")[0]

    out_md, out_tex = tmp_path / "results.md", tmp_path / "tables.tex"
    r = runner.invoke(cli_app, [*base, "report", "--ablation", abl, "-o", str(out_md),
                                "--latex", str(out_tex)])
    assert r.exit_code == 0, r.output
    assert out_md.read_text().startswith("# Results (draft)")
    assert "\\begin{table}" in out_tex.read_text()

    run_id = json.loads((p.runs_dir / "ablations" / abl / "manifest.json").read_text())[
        "conditions"][0]["run_id"]
    r = runner.invoke(cli_app, [*base, "errors", run_id])
    assert r.exit_code == 0 and "# Error analysis" in r.output
    assert "Retrieval only" in r.output
    r = runner.invoke(cli_app, [*base, "report", run_id, run_id])
    assert r.exit_code == 0, r.output

    for bad in (["report"], ["report", run_id, "--ablation", abl], ["report", "--ablation", "x"],
                ["errors", "nope"], ["ablate", str(gold), "-c", "semantic"],
                ["ablate", str(gold), "-v", "dense", "-v", "dense"]):
        assert runner.invoke(cli_app, [*base, *bad]).exit_code == 1, bad
