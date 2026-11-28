"""Pick the FR-23 refusal threshold (`retrieval.min_score`) from a gold-set run.

The answerer refuses without calling the LLM when the best cosine score in its context is
below `min_score`. A good threshold separates "not in corpus" questions (should refuse)
from answerable ones (should not). We choose the cut that maximises balanced accuracy:
    (share of not-in-corpus refused + share of answerable not refused) / 2.
Calibrate on one run and confirm on held-out questions; with a small gold set the chosen
value overfits, so treat it as a starting point.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any


def _load(run_dir: Path) -> list[tuple[float, bool]]:
    points = []
    for line in (run_dir / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "top_dense_score" not in row:
            raise ValueError(f"{run_dir.name} predates score logging; re-run `scholarrag eval`")
        score = row["top_dense_score"]
        points.append((float(score) if score is not None else 0.0, bool(row["answerable"])))
    return points


def evaluate_threshold(points: list[tuple[float, bool]], t: float | None) -> dict[str, Any]:
    pos = [s for s, ans in points if ans]
    neg = [s for s, ans in points if not ans]
    refuse = (lambda s: False) if t is None else (lambda s: s < t)
    tnr = sum(map(refuse, neg)) / len(neg) if neg else None  # refusal accuracy
    frr = sum(map(refuse, pos)) / len(pos) if pos else None  # false refusal rate
    bal = None if tnr is None or frr is None else (tnr + (1 - frr)) / 2
    return {
        "min_score": None if t is None else round(t, 4),
        "refusal_accuracy_not_in_corpus": None if tnr is None else round(tnr, 4),
        "false_refusal_rate": None if frr is None else round(frr, 4),
        "balanced_accuracy": None if bal is None else round(bal, 4),
    }


def calibrate(run_dir: Path, current: float | None = None) -> dict[str, Any]:
    points = _load(run_dir)
    n_pos = sum(ans for _, ans in points)
    n_neg = len(points) - n_pos
    if not n_pos or not n_neg:
        raise ValueError(
            "calibration needs both answerable and not-in-corpus questions "
            f"(found {n_pos} answerable, {n_neg} not in corpus); add gold items with "
            '"expected_docs": []'
        )
    scores = sorted({s for s, _ in points})
    # Cut midway between neighbouring observed scores, so the threshold is not sitting on
    # one question's exact score.
    candidates = [scores[0] - 1e-6] + [(a + b) / 2 for a, b in itertools.pairwise(scores)]
    candidates.append(scores[-1] + 1e-6)
    table = [evaluate_threshold(points, t) for t in candidates]
    # Best balanced accuracy; ties go to the lower threshold (fewer false refusals).
    best = max(table, key=lambda r: (r["balanced_accuracy"], -(r["min_score"] or 0.0)))
    pos = sorted(s for s, ans in points if ans)
    neg = sorted(s for s, ans in points if not ans)
    return {
        "run": run_dir.name,
        "n_answerable": n_pos,
        "n_not_in_corpus": n_neg,
        "answerable_scores": {"min": round(pos[0], 4), "median": round(pos[len(pos) // 2], 4),
                              "max": round(pos[-1], 4)},
        "not_in_corpus_scores": {"min": round(neg[0], 4), "median": round(neg[len(neg) // 2], 4),
                                 "max": round(neg[-1], 4)},
        "recommended": best,
        "current": evaluate_threshold(points, current),
        "separable": pos[0] > neg[-1],
        "warning": None if n_neg >= 10 else (
            f"only {n_neg} not-in-corpus questions; the threshold will be noisy"
        ),
    }
