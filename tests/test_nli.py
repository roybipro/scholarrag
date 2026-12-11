from __future__ import annotations

import math
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from scholarrag import cli as cli_module
from scholarrag.cli import app as cli_app
from scholarrag.config import LLMConfig
from scholarrag.evaluation.annotation import LabelItem, Passage, load_items, save_items
from scholarrag.generation import faithfulness as faith
from scholarrag.generation.faithfulness import CrossEncoderNli, LLMJudge, NLIJudge
from scholarrag.generation.llm import FakeLLM, LLMError
from scholarrag.models import Claim, RetrievedChunk
from scholarrag.service import ScholarRAG

Pairs = Sequence[tuple[str, str]]


def _chunk(i: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=f"c{i}", doc_id="d", title="T", page=i, text=text,
                          score=1.0, rank=i)


def _const(entail: float, calls: list[list[tuple[str, str]]] | None = None) -> Any:
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        if calls is not None:
            calls.append(list(pairs))
        return [{"entailment": entail, "neutral": 1 - entail, "contradiction": 0.0}
                for _ in pairs]

    return scorer


def _label(entail: float, **kw: float) -> str | None:
    judge = NLIJudge("m", scorer=_const(entail), **kw)
    return judge.label([Claim(text="c", citations=[1])], [_chunk(1, "p")])[0].label


def test_nli_judge_name() -> None:
    assert NLIJudge("some/model", scorer=_const(1.0)).name == "nli:some/model"


@pytest.mark.parametrize(("entail", "expected"), [
    (1.0, "supported"),
    (0.5, "supported"),
    (0.4999, "partially_supported"),
    (0.2, "partially_supported"),
    (0.1999, "unsupported"),
    (0.0, "unsupported"),
])
def test_nli_judge_default_thresholds(entail: float, expected: str) -> None:
    assert _label(entail) == expected


def test_nli_judge_custom_thresholds() -> None:
    assert _label(0.8, supported=0.9, partial=0.7) == "partially_supported"
    assert _label(0.9, supported=0.9, partial=0.7) == "supported"
    assert _label(0.69, supported=0.9, partial=0.7) == "unsupported"


def test_nli_judge_equal_thresholds_allowed() -> None:
    assert _label(0.5, supported=0.5, partial=0.5) == "supported"
    assert _label(0.49, supported=0.5, partial=0.5) == "unsupported"


@pytest.mark.parametrize(("supported", "partial"), [(0.3, 0.6), (1.1, 0.2), (0.5, -0.1)])
def test_nli_judge_rejects_bad_thresholds(supported: float, partial: float) -> None:
    with pytest.raises(ValueError, match="0 <= partial <= supported <= 1"):
        NLIJudge("m", supported=supported, partial=partial, scorer=_const(1.0))


@pytest.mark.parametrize("citations", [[], [0], [3], [-1, 5]])
def test_nli_judge_out_of_range_citations_are_no_citation(citations: list[int]) -> None:
    calls: list[list[tuple[str, str]]] = []
    judge = NLIJudge("m", scorer=_const(1.0, calls))
    out = judge.label([Claim(text="c", citations=citations)], [_chunk(1, "a"), _chunk(2, "b")])
    assert [c.label for c in out] == ["no_citation"]
    assert out[0].rationale is None
    assert calls == []


def test_nli_judge_single_citation_scores_one_pair() -> None:
    calls: list[list[tuple[str, str]]] = []
    judge = NLIJudge("m", scorer=_const(0.9, calls))
    judge.label([Claim(text="the claim", citations=[2])], [_chunk(1, "a"), _chunk(2, "b")])
    assert calls == [[("b", "the claim")]]


def test_nli_judge_multi_citation_adds_concatenated_premise() -> None:
    calls: list[list[tuple[str, str]]] = []
    judge = NLIJudge("m", scorer=_const(0.9, calls))
    judge.label([Claim(text="cl", citations=[1, 3])],
                [_chunk(1, "a"), _chunk(2, "b"), _chunk(3, "c")])
    assert calls == [[("a", "cl"), ("c", "cl"), ("a\n\nc", "cl")]]


def test_nli_judge_ignores_out_of_range_among_valid_citations() -> None:
    calls: list[list[tuple[str, str]]] = []
    judge = NLIJudge("m", scorer=_const(0.9, calls))
    judge.label([Claim(text="cl", citations=[1, 9])], [_chunk(1, "a")])
    assert calls == [[("a", "cl")]]


def test_nli_judge_best_entailment_wins() -> None:
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        table = {"a": 0.1, "b": 0.7, "a\n\nb": 0.3}
        return [{"entailment": table[p]} for p, _ in pairs]

    out = NLIJudge("m", scorer=scorer).label(
        [Claim(text="cl", citations=[1, 2])], [_chunk(1, "a"), _chunk(2, "b")])
    assert out[0].label == "supported"
    assert out[0].rationale == "entailment probability 0.70"


def test_nli_judge_concatenated_premise_can_win() -> None:
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        return [{"entailment": 0.9 if "\n\n" in p else 0.0} for p, _ in pairs]

    out = NLIJudge("m", scorer=scorer).label(
        [Claim(text="cl", citations=[1, 2])], [_chunk(1, "a"), _chunk(2, "b")])
    assert out[0].label == "supported"


def test_nli_judge_rationale_two_decimals() -> None:
    out = NLIJudge("m", scorer=_const(0.3456)).label(
        [Claim(text="c", citations=[1])], [_chunk(1, "p")])
    assert out[0].rationale == "entailment probability 0.35"
    assert out[0].label == "partially_supported"


def test_nli_judge_missing_entailment_key_is_zero() -> None:
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        return [{"neutral": 0.9, "contradiction": 0.1} for _ in pairs]

    out = NLIJudge("m", scorer=scorer).label(
        [Claim(text="c", citations=[1])], [_chunk(1, "p")])
    assert out[0].label == "unsupported"
    assert out[0].rationale == "entailment probability 0.00"


def test_nli_judge_labels_each_claim_and_keeps_text() -> None:
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        return [{"entailment": 0.9 if h == "good" else 0.0} for _, h in pairs]

    claims = [Claim(text="good", citations=[1]), Claim(text="bad", citations=[1]),
              Claim(text="none", citations=[])]
    out = NLIJudge("m", scorer=scorer).label(claims, [_chunk(1, "p")])
    assert [(c.text, c.label) for c in out] == [
        ("good", "supported"), ("bad", "unsupported"), ("none", "no_citation")]


# CrossEncoderNli -----------------------------------------------------------------
class _FakeEncoder:
    def __init__(self, id2label: dict[int, str], probs: list[list[float]]) -> None:
        self.config = types.SimpleNamespace(id2label=id2label)
        self._probs = probs
        self.predict_calls: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []

    def predict(self, pairs: list[tuple[str, str]], **kw: Any) -> list[list[float]]:
        self.predict_calls.append((pairs, kw))
        return [[math.log(p) for p in row] for row in self._probs]  # logits


def test_cross_encoder_nli_maps_labels_and_softmax() -> None:
    enc = _FakeEncoder({0: "CONTRADICTION", 1: "Entailment", 2: "NEUTRAL"},
                       [[0.1, 0.7, 0.2], [0.5, 0.25, 0.25]])
    nli = CrossEncoderNli("m")
    nli._encoder = enc
    nli._labels = ["contradiction", "entailment", "neutral"]
    out = nli([("p1", "h"), ("p2", "h")])
    assert out[0] == pytest.approx({"contradiction": 0.1, "entailment": 0.7, "neutral": 0.2})
    assert out[1] == pytest.approx({"contradiction": 0.5, "entailment": 0.25, "neutral": 0.25})
    # Softmax is applied in CrossEncoderNli, not via the library's predict() options.
    assert enc.predict_calls == [([("p1", "h"), ("p2", "h")], {})]


def test_cross_encoder_nli_lazy_loads_and_lowercases_labels(
        monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str] = []
    enc = _FakeEncoder({0: "CONTRADICTION", 1: "ENTAILMENT", 2: "Neutral"}, [[0.1, 0.8, 0.1]])

    def factory(model: str) -> _FakeEncoder:
        created.append(model)
        return enc

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.CrossEncoder = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    nli = CrossEncoderNli("my/model")
    assert created == []  # nothing loaded at construction
    assert nli([("p", "h")])[0] == pytest.approx(
        {"contradiction": 0.1, "entailment": 0.8, "neutral": 0.1})
    nli([("p", "h")])
    assert created == ["my/model"]  # loaded once


def test_cross_encoder_nli_falls_back_to_model_config(
        monkeypatch: pytest.MonkeyPatch) -> None:
    enc = types.SimpleNamespace(
        config=None,
        model=types.SimpleNamespace(config=types.SimpleNamespace(
            id2label={0: "entailment", 1: "neutral"})),
        predict=lambda pairs, **kw: [[math.log(0.6), math.log(0.4)]],
    )
    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.CrossEncoder = lambda model: enc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)
    assert CrossEncoderNli()([("p", "h")])[0] == pytest.approx(
        {"entailment": 0.6, "neutral": 0.4})


def test_nli_judge_default_scorer_is_lazy_cross_encoder() -> None:
    judge = NLIJudge("some/model")
    assert isinstance(judge.scorer, CrossEncoderNli)
    assert judge.scorer.model == "some/model"
    assert judge.scorer._encoder is None


# config ---------------------------------------------------------------------------
def test_faithfulness_config_defaults(make_service: Callable[..., ScholarRAG]) -> None:
    f = make_service().settings.faithfulness
    assert (f.checker, f.nli_model, f.nli_supported, f.nli_partial) == (
        "llm", "cross-encoder/nli-deberta-v3-xsmall", 0.5, 0.2)


def test_faithfulness_config_rejects_unknown_checker(
        make_service: Callable[..., ScholarRAG]) -> None:
    with pytest.raises(ValueError):
        make_service(faithfulness={"checker": "magic"})


# service ----------------------------------------------------------------------------
def test_service_checker_defaults_to_llm_judge(make_service: Callable[..., ScholarRAG]) -> None:
    svc = make_service()
    assert isinstance(svc.checker, LLMJudge)
    assert svc.checker is svc.checker
    assert svc.answerer().checker is svc.checker


def test_service_checker_nli_uses_config(make_service: Callable[..., ScholarRAG]) -> None:
    svc = make_service(faithfulness={"checker": "nli", "nli_model": "x/y",
                                     "nli_supported": 0.8, "nli_partial": 0.3})
    chk = svc.checker
    assert isinstance(chk, NLIJudge)
    assert (chk.name, chk.supported, chk.partial) == ("nli:x/y", 0.8, 0.3)
    assert svc.answerer().checker is chk


def test_service_explicit_checker_wins(make_service: Callable[..., ScholarRAG]) -> None:
    custom = NLIJudge("custom", scorer=_const(1.0))
    svc = make_service()
    svc._checker = custom
    assert svc.checker is custom


def _sweep_checkers(svc: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                    overrides: list[dict[str, Any]]) -> list[Any]:
    seen: list[Any] = []

    def fake_run_eval(settings: Any, retriever: Any, gold: Any, answerer: Any,
                      name: Any) -> tuple[Path, dict[str, object]]:
        seen.append(answerer.checker)
        return tmp_path, {}

    monkeypatch.setattr("scholarrag.service.run_eval", fake_run_eval)
    monkeypatch.setattr("scholarrag.service.load_gold", lambda p: [])
    monkeypatch.setattr("scholarrag.service.build_llm", lambda cfg: FakeLLM(lambda s, u: ""))
    svc.sweep(tmp_path / "gold.jsonl",
              [(f"v{i}", o) for i, o in enumerate(overrides)], generate=True)
    return seen


def test_sweep_shares_nli_checker_across_variants_and_llm_override(
        make_service: Callable[..., ScholarRAG], monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path) -> None:
    svc = make_service(faithfulness={"checker": "nli"})
    shared = NLIJudge("shared", scorer=_const(1.0))
    svc._checker = shared
    seen = _sweep_checkers(svc, monkeypatch, tmp_path, [
        {"retrieval": {"top_k": 2}},
        {"llm": {"model": "other"}},
    ])
    assert seen == [shared, shared]


def test_sweep_llm_override_rebuilds_llm_checker(
        make_service: Callable[..., ScholarRAG], monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path) -> None:
    svc = make_service()
    shared = svc.checker
    seen = _sweep_checkers(svc, monkeypatch, tmp_path, [
        {"retrieval": {"top_k": 2}},
        {"llm": {"model": "other"}},
    ])
    assert seen[0] is shared
    assert seen[1] is not shared
    assert isinstance(seen[1], LLMJudge)


def test_sweep_faithfulness_override_rebuilds_checker(
        make_service: Callable[..., ScholarRAG], monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path) -> None:
    svc = make_service(faithfulness={"checker": "nli"})
    shared = NLIJudge("shared", scorer=_const(1.0))
    svc._checker = shared
    seen = _sweep_checkers(svc, monkeypatch, tmp_path, [
        {"faithfulness": {"nli_model": "other/model"}},
    ])
    assert isinstance(seen[0], NLIJudge)
    assert seen[0] is not shared
    assert seen[0].name == "nli:other/model"


# CLI ----------------------------------------------------------------------------------
def _write_items(path: Path) -> None:
    save_items(path, [
        LabelItem(id=f"cl_{i}", run_id="r", question_id=None, question="q", claim=claim,
                  passages=[Passage(chunk_id=f"c{i}", title="T", page=1, text="passage")],
                  auto_labels={"llm-judge:fake": "supported"})
        for i, claim in enumerate(["entailed claim", "other claim"])
    ])


@pytest.fixture
def cli_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("faithfulness:\n  nli_model: cfg/model\n  nli_supported: 0.6\n"
                   "  nli_partial: 0.3\n")
    return cfg


def _patch_scorer(monkeypatch: pytest.MonkeyPatch, seen: list[str]) -> None:
    def call(self: CrossEncoderNli, pairs: Pairs) -> list[dict[str, float]]:
        seen.append(self.model)
        return [{"entailment": 0.7 if h == "entailed claim" else 0.4} for _, h in pairs]

    monkeypatch.setattr(faith.CrossEncoderNli, "__call__", call)


def test_cli_rejudge_nli_uses_config_model_and_thresholds(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cli_cfg: Path) -> None:
    seen: list[str] = []
    _patch_scorer(monkeypatch, seen)
    path = tmp_path / "labels.jsonl"
    _write_items(path)
    r = CliRunner().invoke(cli_app, ["--config", str(cli_cfg), "claims", "rejudge",
                                     str(path), "--nli"])
    assert r.exit_code == 0, r.output
    assert "Labelled 2 claims with nli:cfg/model." in r.output
    assert seen == ["cfg/model", "cfg/model"]
    items = load_items(path)
    assert [i.auto_labels for i in items] == [
        {"llm-judge:fake": "supported", "nli:cfg/model": "supported"},
        {"llm-judge:fake": "supported", "nli:cfg/model": "partially_supported"},
    ]


def test_cli_rejudge_nli_model_option_overrides_config(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cli_cfg: Path) -> None:
    seen: list[str] = []
    _patch_scorer(monkeypatch, seen)
    path = tmp_path / "labels.jsonl"
    _write_items(path)
    r = CliRunner().invoke(cli_app, ["--config", str(cli_cfg), "claims", "rejudge",
                                     str(path), "--nli", "--model", "cli/model"])
    assert r.exit_code == 0, r.output
    assert "nli:cli/model" in r.output
    assert set(seen) == {"cli/model"}
    assert all("nli:cli/model" in i.auto_labels and "nli:cfg/model" not in i.auto_labels
               for i in load_items(path))


def test_cli_rejudge_nli_rejects_provider(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cli_cfg: Path) -> None:
    seen: list[str] = []
    _patch_scorer(monkeypatch, seen)
    path = tmp_path / "labels.jsonl"
    _write_items(path)
    before = path.read_text()
    r = CliRunner().invoke(cli_app, ["--config", str(cli_cfg), "claims", "rejudge",
                                     str(path), "--nli", "--provider", "anthropic"])
    assert r.exit_code == 1
    assert "--provider" in r.output
    assert seen == []
    assert path.read_text() == before


def _capture_judge_config(monkeypatch: pytest.MonkeyPatch) -> list[LLMConfig]:
    seen: list[LLMConfig] = []

    def fake_build(cfg: LLMConfig) -> object:
        seen.append(cfg)
        raise LLMError("stop after capturing the judge config")

    monkeypatch.setattr(cli_module, "build_llm", fake_build)
    return seen


def test_cli_rejudge_llm_defaults_to_configured_judge(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("llm:\n  provider: ollama\n  model: generator\n"
                   "faithfulness:\n  provider: anthropic\n  model: judge\n")
    seen = _capture_judge_config(monkeypatch)
    path = tmp_path / "labels.jsonl"
    _write_items(path)
    CliRunner().invoke(cli_app, ["--config", str(cfg), "claims", "rejudge", str(path)])
    assert [(c.provider, c.model) for c in seen] == [("anthropic", "judge")]


def test_cli_rejudge_llm_model_option_overrides_configured_judge(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("llm:\n  provider: ollama\n  model: generator\n"
                   "faithfulness:\n  provider: anthropic\n  model: judge\n")
    seen = _capture_judge_config(monkeypatch)
    path = tmp_path / "labels.jsonl"
    _write_items(path)
    CliRunner().invoke(cli_app, ["--config", str(cfg), "claims", "rejudge", str(path),
                                 "--model", "other"])
    assert [(c.provider, c.model) for c in seen] == [("anthropic", "other")]


def test_cli_rejudge_llm_without_judge_config_uses_generator(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("llm:\n  provider: ollama\n  model: generator\n")
    seen = _capture_judge_config(monkeypatch)
    path = tmp_path / "labels.jsonl"
    _write_items(path)
    CliRunner().invoke(cli_app, ["--config", str(cfg), "claims", "rejudge", str(path)])
    assert [(c.provider, c.model) for c in seen] == [("ollama", "generator")]


def test_cross_encoder_nli_rejects_model_without_entailment_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Config:
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}  # noqa: RUF012

    class _Encoder:
        config = _Config()

        def __init__(self, model: str) -> None:
            pass

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = _Encoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    with pytest.raises(ValueError, match="entailment"):
        CrossEncoderNli("m")([("p", "h")])


def test_nli_judge_skips_joined_premise_over_limit_but_scores_each() -> None:
    calls: list[list[tuple[str, str]]] = []
    judge = NLIJudge("m", scorer=_const(0.9, calls))
    big = "x" * faith.MAX_JOINED_PREMISE_CHARS
    chunks = [_chunk(1, big), _chunk(2, "short")]
    judge.label([Claim(text="claim", citations=[1, 2])], chunks)
    assert calls == [[(big, "claim"), ("short", "claim")]]


# claim splitting ------------------------------------------------------------------------
_COMPOUND = "A reaches 28.4 BLEU and was trained in one hour."
_PART_A = "A reaches 28.4 BLEU"
_PART_B = "was trained in one hour"


@pytest.mark.parametrize(("text", "expected"), [
    (_COMPOUND, [_PART_A, _PART_B]),
    ("BLEU and ROUGE improve", ["BLEU and ROUGE improve"]),
    ("X is fast; Y is slow; Z is cheap", ["X is fast", "Y is slow", "Z is cheap"]),
    ("A reaches 28.4 BLEU AND was trained in one hour", [_PART_A, _PART_B]),
    ("A reaches 28.4 BLEU, But was trained in one hour", [_PART_A, "was trained in one hour"]),
    ("a b c; d e f; g h i; j k l; m n o; p q r", ["a b c; d e f; g h i; j k l; m n o; p q r"]),
    ("A reaches 28.4 BLEU and was trained in one hour and I win",
     [_PART_A, "was trained in one hour and I win"]),
    ("A reaches 28.4 BLEU with no separator.", ["A reaches 28.4 BLEU with no separator."]),
])
def test_split_claim_table(text: str, expected: list[str]) -> None:
    assert faith.split_claim(text) == expected


def _by_hypothesis(table: dict[str, float],
                   calls: list[list[tuple[str, str]]] | None = None) -> Any:
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        if calls is not None:
            calls.append(list(pairs))
        return [{"entailment": table.get(h, 0.0)} for _, h in pairs]

    return scorer


def _judge_one(scorer: Any, text: str = _COMPOUND, citations: list[int] | None = None,
               chunks: list[RetrievedChunk] | None = None) -> Claim:
    judge = NLIJudge("m", scorer=scorer)
    return judge.label([Claim(text=text, citations=citations or [1])],
                       chunks or [_chunk(1, "p")])[0]


def test_nli_judge_unsupported_whole_with_one_supported_part_is_partial() -> None:
    out = _judge_one(_by_hypothesis({_PART_A: 0.9}))
    assert out.label == "partially_supported"
    assert out.rationale == "entailment probability 0.00; 1 of 2 parts supported"


def test_nli_judge_no_part_supported_stays_unsupported() -> None:
    out = _judge_one(_by_hypothesis({}))
    assert out.label == "unsupported"
    assert out.rationale == "entailment probability 0.00; 0 of 2 parts supported"


def test_nli_judge_supported_whole_is_never_split() -> None:
    calls: list[list[tuple[str, str]]] = []
    out = _judge_one(_by_hypothesis({_COMPOUND: 0.9}, calls))
    assert out.label == "supported"
    assert out.rationale == "entailment probability 0.90"
    assert calls == [[("p", _COMPOUND)]]


def test_nli_judge_partial_whole_without_supported_part_stays_partial() -> None:
    out = _judge_one(_by_hypothesis({_COMPOUND: 0.3}))
    assert out.label == "partially_supported"
    assert out.rationale == "entailment probability 0.30; 0 of 2 parts supported"


def test_nli_judge_partial_whole_with_supported_part_is_partial_with_parts_rationale() -> None:
    out = _judge_one(_by_hypothesis({_COMPOUND: 0.3, _PART_B: 0.9}))
    assert out.label == "partially_supported"
    assert out.rationale == "entailment probability 0.30; 1 of 2 parts supported"


def test_nli_judge_unsplittable_claim_scored_once_without_parts_rationale() -> None:
    calls: list[list[tuple[str, str]]] = []
    out = _judge_one(_by_hypothesis({}, calls), text="BLEU and ROUGE improve")
    assert out.label == "unsupported"
    assert out.rationale == "entailment probability 0.00"
    assert "parts" not in (out.rationale or "")
    assert len(calls) == 1


def test_nli_judge_parts_scored_against_all_premises_including_joined() -> None:
    calls: list[list[tuple[str, str]]] = []
    chunks = [_chunk(1, "a"), _chunk(2, "b")]
    out = _judge_one(_by_hypothesis({}, calls), citations=[1, 2], chunks=chunks)
    assert out.rationale == "entailment probability 0.00; 0 of 2 parts supported"
    assert calls == [
        [("a", _COMPOUND), ("b", _COMPOUND), ("a\n\nb", _COMPOUND)],
        [("a", _PART_A), ("b", _PART_A), ("a\n\nb", _PART_A)],
        [("a", _PART_B), ("b", _PART_B), ("a\n\nb", _PART_B)],
    ]


# sentence windows -----------------------------------------------------------------------
@pytest.mark.parametrize(("text", "expected"), [
    ("One. Two! Three?", ["One.", "Two!", "Three?"]),
    ("It rose from 0.72 to\n0.84. We stop", ["It rose from 0.72 to 0.84.", "We stop"]),
    ("Smith et al. 2020 won. See Fig. 3 for it.", ["Smith et al. 2020 won.", "See Fig. 3 for it."]),
    ("J. Smith won (p < 0.05). \"Yes.\" Done.", ["J. Smith won (p < 0.05).", '"Yes."', "Done."]),
    ("no sentence end", ["no sentence end"]),
    ("  ", []),
])
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert faith.split_sentences(text) == expected


def test_sentence_windows_are_shorter_than_the_text() -> None:
    assert faith.sentence_windows("One.") == []
    assert faith.sentence_windows("") == []
    assert faith.sentence_windows("One. Two.") == ["One.", "Two."]
    assert faith.sentence_windows("One. Two. Three. Four.") == [
        "One.", "Two.", "Three.", "Four.",
        "One. Two.", "Two. Three.", "Three. Four.",
        "One. Two. Three.", "Two. Three. Four.",
    ]


def _by_premise(table: dict[str, tuple[float, float]],
                calls: list[list[tuple[str, str]]] | None = None) -> Any:
    """Scores premises by exact text as (entailment, contradiction); others are neutral."""
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        if calls is not None:
            calls.append(list(pairs))
        rows = [table.get(p, (0.0, 0.0)) for p, _ in pairs]
        return [{"entailment": e, "contradiction": c} for e, c in rows]

    return scorer


def test_nli_judge_finds_claim_inside_longer_passage() -> None:
    calls: list[list[tuple[str, str]]] = []
    text = "Setup. Recall rose to 0.84. Latency."
    out = _judge_one(_by_premise({"Recall rose to 0.84.": (0.99, 0.0)}, calls),
                     text="claim", chunks=[_chunk(1, text)])
    assert out.label == "supported"
    assert out.rationale == "entailment probability 0.99"
    # Windows go in their own batch, so they are not padded to the length of the passage.
    assert calls == [[(text, "claim")], [(w, "claim") for w in faith.sentence_windows(text)]]


def test_nli_judge_skips_windows_when_whole_passage_supports_claim() -> None:
    calls: list[list[tuple[str, str]]] = []
    out = _judge_one(_const(0.9, calls), text="claim", chunks=[_chunk(1, "One. Two.")])
    assert out.label == "supported"
    assert calls == [[("One. Two.", "claim")]]


@pytest.mark.parametrize(("contradiction", "expected"), [
    (0.95, "unsupported"), (0.9, "unsupported"), (0.5, "supported")])
def test_nli_judge_window_needs_more_entailment_than_contradiction(
        contradiction: float, expected: str) -> None:
    scorer = _by_premise({"Many believe it.": (0.9, 0.0), "We refute it.": (0.0, contradiction)})
    out = _judge_one(scorer, text="X", chunks=[_chunk(1, "Many believe it. We refute it.")])
    assert out.label == expected


def test_nli_judge_contradicting_window_does_not_undo_whole_passage_support() -> None:
    scorer = _by_premise({"A. B one. C.": (0.8, 0.0), "C.": (0.0, 1.0)})
    out = _judge_one(scorer, text="x", chunks=[_chunk(1, "A. B one. C.")])
    assert out.label == "supported"


def test_nli_judge_contradiction_only_affects_its_own_passage() -> None:
    scorer = _by_premise({"First yes.": (0.9, 0.0), "Second no.": (0.0, 1.0)})
    chunks = [_chunk(1, "First yes. First other."), _chunk(2, "Second no. Second other.")]
    assert _judge_one(scorer, text="x", citations=[1, 2], chunks=chunks).label == "supported"
    assert _judge_one(scorer, text="x", citations=[2], chunks=chunks).label == "unsupported"


def test_nli_judge_windows_never_cross_passages() -> None:
    calls: list[list[tuple[str, str]]] = []
    chunks = [_chunk(1, "One. Two."), _chunk(2, "Three. Four.")]
    _judge_one(_by_premise({}, calls), text="x", citations=[1, 2], chunks=chunks)
    assert [[p for p, _ in call] for call in calls] == [
        ["One. Two.", "Three. Four.", "One. Two.\n\nThree. Four."],
        ["One.", "Two.", "Three.", "Four."]]


def test_nli_judge_claim_parts_use_windows_too() -> None:
    def scorer(pairs: Pairs) -> list[dict[str, float]]:
        return [{"entailment": 0.9 if (p, h) == ("It reaches 28.4 BLEU.", _PART_A) else 0.0}
                for p, h in pairs]

    out = _judge_one(scorer, chunks=[_chunk(1, "Setup. It reaches 28.4 BLEU. Cost.")])
    assert out.label == "partially_supported"
    assert out.rationale == "entailment probability 0.00; 1 of 2 parts supported"
