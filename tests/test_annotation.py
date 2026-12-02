from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scholarrag.cli import app as cli_app
from scholarrag.evaluation.agreement import (
    agreement_report,
    bootstrap_kappa_ci,
    cohen_kappa,
    confusion,
    interpret_kappa,
    report_markdown,
    to_binary,
)
from scholarrag.evaluation.annotation import (
    LabelItem,
    Passage,
    collect_claims,
    judges_in,
    load_items,
    rejudge,
    sample_items,
    save_items,
)
from scholarrag.evaluation.runner import _with_passage
from scholarrag.generation.faithfulness import JUDGE_SYSTEM, LLMJudge
from scholarrag.generation.llm import FakeLLM
from scholarrag.models import Citation, RetrievedChunk
from scholarrag.service import ScholarRAG

S, P, U = "supported", "partially_supported", "unsupported"


# kappa maths ---------------------------------------------------------------
def test_kappa_known_values() -> None:
    # po = 0.75, pe = 0.5*0.25 + 0.5*0.75 = 0.5  ->  kappa = 0.5
    assert cohen_kappa([S, S, U, U], [S, U, U, U]) == pytest.approx(0.5)
    assert cohen_kappa([S, P, U], [S, P, U]) == pytest.approx(1.0)
    # Systematic disagreement is worse than chance.
    assert cohen_kappa([S, U, S, U], [U, S, U, S]) == pytest.approx(-1.0)
    assert cohen_kappa([S, S], [S, S]) is None  # chance agreement = 1: undefined
    assert cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa([S], [S, U])


def test_kappa_matches_textbook_example() -> None:
    # Classic 2x2 example: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> kappa = 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_bootstrap_ci_brackets_kappa_and_is_deterministic() -> None:
    a = [S, S, U, U, P, S, U, S, P, U] * 3
    b = [S, U, U, U, P, S, U, S, S, U] * 3
    k = cohen_kappa(a, b)
    ci = bootstrap_kappa_ci(a, b, n_boot=500, seed=1)
    assert ci is not None and k is not None
    assert ci[0] <= k <= ci[1]
    assert ci == bootstrap_kappa_ci(a, b, n_boot=500, seed=1)
    assert bootstrap_kappa_ci([S], [S]) is None


def test_helpers() -> None:
    assert to_binary([S, P, U]) == [S, "not_supported", "not_supported"]
    assert interpret_kappa(None) == "undefined"
    assert interpret_kappa(-0.1) == "poor"
    assert interpret_kappa(0.5) == "moderate"
    assert interpret_kappa(0.85) == "almost perfect"
    m = confusion([S, S, U], [S, U, U], (S, P, U))
    assert m[S][S] == 1 and m[S][U] == 1 and m[U][U] == 1 and m[P][P] == 0


def _item(i: int, auto: str, human: str | None = None, judge: str = "j1") -> LabelItem:
    return LabelItem(
        id=f"cl_{i:03d}", run_id="r", question_id=None, question="q", claim=f"claim {i}",
        passages=[Passage(chunk_id=f"c{i}", title="T", page=1, text="text")],
        auto_labels={judge: auto}, human_label=human,  # type: ignore[arg-type]
    )


def test_agreement_report_ignores_unlabelled_and_skipped() -> None:
    items = [_item(0, S, S), _item(1, S, U), _item(2, U, U), _item(3, P, P), _item(4, S)]
    skipped = _item(5, U, S)
    skipped.skipped = True
    r = agreement_report([*items, skipped], "j1")
    assert r["n_labelled"] == 4 and r["n_total"] == 6 and r["n_skipped"] == 1
    assert r["accuracy_3way"] == 0.75
    assert r["faithfulness_human"] == 0.25 and r["faithfulness_judge"] == 0.5
    assert r["confusion"][U][S] == 1
    assert r["per_class"][S] == {"support": 1, "precision": 0.5, "recall": 1.0}
    md = report_markdown([r])
    assert "| j1 | 4 | 0.750 |" in md and "Confusion matrix: j1" in md


def test_sampling_is_deterministic_and_stratifies() -> None:
    pool = [_item(i, S) for i in range(40)] + [_item(100 + i, U) for i in range(4)]
    a = sample_items(pool, 10, seed=7)
    assert [i.id for i in a] == [i.id for i in sample_items(list(reversed(pool)), 10, seed=7)]
    strat = sample_items(pool, 10, seed=7, stratify_by="j1")
    assert sum(i.auto_labels["j1"] == U for i in strat) == 4  # all rare items kept
    assert len(sample_items(pool, 999)) == len(pool)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "labels.jsonl"
    items = [_item(0, S, S), _item(1, U)]
    save_items(path, items)
    assert load_items(path) == items
    assert not path.with_suffix(".jsonl.tmp").exists()


# end to end ------------------------------------------------------------------
def _responder(system: str, user: str) -> str:
    if system == JUDGE_SYSTEM:
        label = U if "fabricated" in user else S
        return json.dumps({"label": label})
    m = re.search(r"Question: (.+)", user)
    q = m.group(1).strip() if m else "?"
    return f"The papers discuss {q} in detail [1]. A fabricated number of 99 percent [2]."


@pytest.fixture
def judged_run(service: ScholarRAG, fake_llm: FakeLLM, tmp_path: Path) -> Path:
    fake_llm.responder = _responder
    gold = tmp_path / "gold.jsonl"
    qs = ["dense retrieval grounding", "hybrid BM25 fusion", "graph neural networks molecules"]
    gold.write_text("\n".join(json.dumps({"question": q, "expected_docs": ["x"]}) for q in qs))
    run_dir, metrics = service.evaluate(gold, generate=True)
    assert metrics["faithfulness"] == 0.5
    return run_dir


def test_run_rows_store_citations_and_judge(judged_run: Path) -> None:
    row = json.loads((judged_run / "results.jsonl").read_text().splitlines()[0])
    assert row["judge"] == "llm-judge:fake"
    assert [c["index"] for c in row["citations"]] == [1, 2]


def test_collect_and_rejudge(service: ScholarRAG, judged_run: Path) -> None:
    items = collect_claims([judged_run, judged_run], service.registry)  # dupes merged
    assert len(items) == 6
    labels = sorted(i.auto_labels["llm-judge:fake"] for i in items)
    assert labels == [S, S, S, U, U, U]
    first = items[0]
    assert first.passages[0].text and first.passages[0].page >= 1
    assert first.question

    strict = LLMJudge(FakeLLM(lambda s, u: json.dumps({"label": P})))
    strict.name = "strict"
    assert rejudge(items, strict) == 6
    assert judges_in(items) == ["llm-judge:fake", "strict"]
    assert all(i.auto_labels["strict"] == P for i in items)


def test_cli_export_label_agreement(service: ScholarRAG, judged_run: Path,
                                    tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    p = service.settings.paths
    cfg.write_text(f"paths:\n  db_path: {p.db_path}\n  index_dir: {p.index_dir}\n"
                   "embedding:\n  provider: hash\n")
    out = tmp_path / "labels.jsonl"
    runner = CliRunner()
    base = ["--config", str(cfg), "claims"]

    r = runner.invoke(cli_app, [*base, "export", str(judged_run), "-o", str(out), "--n", "4",
                                "--stratify"])
    assert r.exit_code == 0, r.output
    items = load_items(out)
    assert len(items) == 4
    assert sum(i.auto_labels["llm-judge:fake"] == U for i in items) == 2  # stratified

    # Exporting again must not clobber hand labels.
    r = runner.invoke(cli_app, [*base, "export", str(judged_run), "-o", str(out)])
    assert r.exit_code == 1 and "--append" in r.output

    # Label two (with a typo and a note), then quit; the judge label must never be shown.
    r = runner.invoke(cli_app, [*base, "label", str(out)], input="x\ns\nn\nhmm\nu\nq\n")
    assert r.exit_code == 0, r.output
    assert "llm-judge" not in r.output and "Please type" in r.output
    items = load_items(out)
    assert [i.human_label for i in items[:2]] == [S, U]
    assert items[1].note == "hmm"
    assert items[2].human_label is None

    # Resume: only the remaining two are shown.
    r = runner.invoke(cli_app, [*base, "label", str(out)], input="p\nk\n")
    assert "[1/2]" in r.output and "All done" in r.output
    items = load_items(out)
    assert items[2].human_label == P and items[3].skipped

    report = tmp_path / "report.md"
    r = runner.invoke(cli_app, [*base, "agreement", str(out), "-o", str(report)])
    assert r.exit_code == 0, r.output
    assert "κ 3-way" in r.output and "at least 100" in r.output
    assert report.read_text().startswith("# Faithfulness checker validation")

    r = runner.invoke(cli_app, [*base, "agreement", str(out), "--json"])
    data = json.loads(r.output.split("\nNote:")[0])
    assert data[0]["n_labelled"] == 3 and data[0]["n_skipped"] == 1

    r = runner.invoke(cli_app, [*base, "export", str(judged_run), "-o", str(out), "--append"])
    assert r.exit_code == 0 and "6 total" in r.output


def test_cli_label_missing_file(tmp_path: Path) -> None:
    r = CliRunner().invoke(cli_app, ["claims", "label", str(tmp_path / "nope.jsonl")])
    assert r.exit_code == 1 and "claims export" in r.output


def test_judge_model_override(make_service, fake_llm: FakeLLM) -> None:  # type: ignore[no-untyped-def]
    svc: ScholarRAG = make_service()
    assert svc.judge_llm is fake_llm  # defaults to the generator
    other = FakeLLM(lambda s, u: json.dumps({"label": U}))
    other.name = "fake-judge"
    svc2 = ScholarRAG(svc.settings, embedder=svc.embedder, llm=fake_llm, judge_llm=other)
    checker = svc2.answerer().checker
    assert checker is not None and checker.name == "llm-judge:fake-judge"
    cfg = svc.settings.faithfulness.model_copy(update={"model": "judge-x"})
    assert cfg.judge_llm_config(svc.settings.llm).model == "judge-x"
    assert cfg.judge_llm_config(svc.settings.llm).provider == svc.settings.llm.provider


# passage snapshots ------------------------------------------------------------
def _rows(run_dir: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in (run_dir / "results.jsonl").read_text().splitlines()]


def _write_run(
    tmp_path: Path, chunk_id: str, snapshot: dict[str, object] | None
) -> Path:
    run_dir = tmp_path / "run_hand"
    run_dir.mkdir()
    cite: dict[str, object] = {
        "index": 1, "doc_id": "d", "title": "Stored title", "page": 7,
        "chunk_id": chunk_id, "quote": "q",
    }
    cite.update(snapshot or {})
    row = {
        "id": "q1", "question": "what?", "judge": "j",
        "citations": [cite],
        "claims": [{"text": "a claim", "citations": [1], "label": S}],
    }
    (run_dir / "results.jsonl").write_text(json.dumps(row) + "\n")
    return run_dir


def test_run_eval_saves_cited_chunk_text(service: ScholarRAG, judged_run: Path) -> None:
    for row in _rows(judged_run):
        citations = row["citations"]
        assert isinstance(citations, list) and citations
        chunks = service.registry.get_chunks([c["chunk_id"] for c in citations])
        for c in citations:
            assert c["text"] == chunks[c["chunk_id"]].text


def test_collect_claims_uses_snapshot_after_rechunk(
    service: ScholarRAG, judged_run: Path
) -> None:
    before = {i.id: i.passages for i in collect_claims([judged_run], service.registry)}
    cited = [c for row in _rows(judged_run) for c in row["citations"]]  # type: ignore[attr-defined]
    chunk_id = cited[0]["chunk_id"]
    chunk = service.registry.get_chunks([chunk_id])[chunk_id]
    service.registry.replace_chunks(
        chunk.doc_id, [chunk.model_copy(update={"text": "REPLACED BY RECHUNK"})]
    )
    assert service.registry.get_chunks([chunk_id])[chunk_id].text == "REPLACED BY RECHUNK"
    after = {i.id: i.passages for i in collect_claims([judged_run], service.registry)}
    assert after == before
    assert all(p.text != "REPLACED BY RECHUNK" for ps in after.values() for p in ps)


def test_collect_claims_snapshot_survives_deleted_document(
    service: ScholarRAG, tmp_path: Path
) -> None:
    run_dir = _write_run(
        tmp_path, "gone-chunk", {"text": "snapshot text", "title": "Stored title", "page": 7}
    )
    items = collect_claims([run_dir], service.registry)
    assert [i.passages for i in items] == [
        [Passage(chunk_id="gone-chunk", title="Stored title", page=7, text="snapshot text")]
    ]


def test_collect_claims_without_snapshot_falls_back_to_registry(
    service: ScholarRAG, tmp_path: Path
) -> None:
    chunk_id = next(iter(service.registry.get_chunks(_some_chunk_ids(service))))
    chunk = service.registry.get_chunks([chunk_id])[chunk_id]
    items = collect_claims([_write_run(tmp_path, chunk_id, None)], service.registry)
    assert len(items) == 1
    (p,) = items[0].passages
    assert (p.chunk_id, p.text, p.page) == (chunk_id, chunk.text, chunk.page)
    assert p.title != "Stored title"


def test_collect_claims_without_snapshot_skips_missing_chunk(
    service: ScholarRAG, tmp_path: Path
) -> None:
    assert collect_claims([_write_run(tmp_path, "gone-chunk", None)], service.registry) == []


def _some_chunk_ids(service: ScholarRAG) -> list[str]:
    ids = [r["chunk_id"] for r in _retrieved(service)]
    assert ids
    return ids[:1]


def _retrieved(service: ScholarRAG) -> list[dict[str, str]]:
    return [{"chunk_id": c.chunk_id} for c in service.retriever.retrieve("retrieval", top_k=1)]


def _rc(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id="d", title="T", page=1, text=text,
                          score=1.0, rank=1)


def _cit(index: int, chunk_id: str) -> Citation:
    return Citation(index=index, doc_id="d", title="T", page=1, chunk_id=chunk_id, quote="q")


def test_with_passage_adds_text_when_chunk_matches() -> None:
    row = _with_passage(_cit(2, "b"), [_rc("a", "first"), _rc("b", "second")])
    assert row["text"] == "second"
    assert row["chunk_id"] == "b"


@pytest.mark.parametrize(
    ("index", "chunk_id"), [(0, "a"), (3, "a"), (1, "other")], ids=["zero", "too-high", "mismatch"]
)
def test_with_passage_omits_text_when_unmatched(index: int, chunk_id: str) -> None:
    row = _with_passage(_cit(index, chunk_id), [_rc("a", "first"), _rc("b", "second")])
    assert "text" not in row
    assert row == _cit(index, chunk_id).model_dump()
