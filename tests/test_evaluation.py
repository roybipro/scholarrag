from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scholarrag.evaluation.metrics import (
    doc_coverage_at_k,
    first_hit_rank,
    mean,
    recall_at_k,
    reciprocal_rank,
)
from scholarrag.evaluation.runner import load_gold, load_run
from scholarrag.service import ScholarRAG


def test_metrics() -> None:
    docs = ["d2", "d2", "d1", "d3"]
    assert first_hit_rank(docs, ["d1"]) == 3
    assert recall_at_k(docs, ["d1"], 3) == 1.0
    assert recall_at_k(docs, ["d1"], 2) == 0.0
    assert reciprocal_rank(docs, ["d1", "d3"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(docs, ["d9"]) == 0.0
    assert doc_coverage_at_k(docs, ["d1", "d9"], 4) == 0.5
    assert doc_coverage_at_k(docs, [], 4) == 0.0
    assert mean([]) is None
    assert mean([1.0, 0.0]) == 0.5


def test_load_gold_assigns_ids_and_validates(tmp_path: Path) -> None:
    p = tmp_path / "g.jsonl"
    p.write_text('{"question": "a?", "expected_docs": ["d1"]}\n\n// comment\n'
                 '{"id": "x", "question": "b?"}\n')
    items = load_gold(p)
    assert [i.id for i in items] == ["q001", "x"]
    assert items[0].answerable and not items[1].answerable
    p.write_text('{"expected_docs": []}\n')
    with pytest.raises(ValueError, match=r"g\.jsonl:1"):
        load_gold(p)


def _gold(service: ScholarRAG, tmp_path: Path) -> Path:
    ids = {d.title.split()[0]: d.id for d in service.registry.list_documents()}
    rows = [
        {"question": "message passing molecular properties", "expected_docs": [ids["GNN"]]},
        {"question": "BM25 reciprocal rank fusion hybrid", "expected_docs": [ids["Hybrid"]]},
        {"question": "best pizza topping", "expected_docs": [], "tags": ["not_in_corpus"]},
    ]
    p = tmp_path / "gold.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def test_retrieval_eval_writes_run(service: ScholarRAG, tmp_path: Path) -> None:
    run_dir, metrics = service.evaluate(_gold(service, tmp_path), run_name="base line")
    assert run_dir.name.endswith("base-line")
    assert metrics["n_answerable"] == 2 and metrics["n_not_in_corpus"] == 1
    assert metrics["recall@5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert "faithfulness" not in metrics
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["embedding"]["provider"] == "hash"
    assert json.loads((run_dir / "metrics.json").read_text()) == metrics
    assert len((run_dir / "results.jsonl").read_text().splitlines()) == 3

    run = load_run(service.settings.paths.runs_dir, run_dir.name)
    assert run is not None and run["metrics"] == metrics
    assert load_run(service.settings.paths.runs_dir, "../etc") is None
    assert load_run(service.settings.paths.runs_dir, "missing") is None


def test_generation_eval(service: ScholarRAG, tmp_path: Path) -> None:
    _, metrics = service.evaluate(_gold(service, tmp_path), generate=True)
    assert metrics["faithfulness"] == 1.0
    assert metrics["refusal_accuracy_not_in_corpus"] == 1.0
    assert metrics["false_refusal_rate"] == 0.0
    assert metrics["invalid_citation_rate"] == 0.0
    assert "p95_generate_ms" in metrics


def test_run_dirs_do_not_collide(service: ScholarRAG, tmp_path: Path) -> None:
    gold = _gold(service, tmp_path)
    a, _ = service.evaluate(gold, run_name="same")
    b, _ = service.evaluate(gold, run_name="same")
    assert a != b
