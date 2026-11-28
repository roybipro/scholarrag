"""Human-vs-judge agreement for the faithfulness checker (PRD section 11).

Reports Cohen's kappa on the 3-way label and on the binary "supported vs not" split
(the binary one is what the faithfulness score depends on), with bootstrap 95% CIs.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from scholarrag.evaluation.annotation import JUDGED_LABELS, LabelItem


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa for two raters. None when undefined (empty, or chance agreement = 1)."""
    if len(a) != len(b):
        raise ValueError("rater label lists differ in length")
    n = len(a)
    if n == 0:
        return None
    labels = set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if pe >= 1.0:
        return None  # both raters used one identical label throughout
    return (po - pe) / (1 - pe)


def bootstrap_kappa_ci(
    a: Sequence[str], b: Sequence[str], n_boot: int = 2000, seed: int = 42
) -> tuple[float, float] | None:
    """Percentile 95% CI by resampling items with replacement."""
    n = len(a)
    if n < 2:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            stats.append(k)
    if not stats:
        return None
    stats.sort()
    return stats[int(0.025 * (len(stats) - 1))], stats[int(0.975 * (len(stats) - 1))]


def to_binary(labels: Sequence[str]) -> list[str]:
    return ["supported" if x == "supported" else "not_supported" for x in labels]


def interpret_kappa(k: float | None) -> str:
    """Landis & Koch (1977) bands."""
    if k is None:
        return "undefined"
    for upper, name in ((0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
                        (0.80, "substantial")):
        if k <= upper:
            return name
    return "almost perfect"


def confusion(human: Sequence[str], judge: Sequence[str],
              labels: Sequence[str]) -> dict[str, dict[str, int]]:
    """rows = human label, columns = judge label."""
    m = {h: dict.fromkeys(labels, 0) for h in labels}
    for h, j in zip(human, judge, strict=True):
        if h in m and j in m[h]:
            m[h][j] += 1
    return m


def per_class(human: Sequence[str], judge: Sequence[str],
              labels: Sequence[str]) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for lab in labels:
        tp = sum(h == lab and j == lab for h, j in zip(human, judge, strict=True))
        pred = sum(j == lab for j in judge)
        gold = sum(h == lab for h in human)
        out[lab] = {
            "support": gold,
            "precision": round(tp / pred, 4) if pred else None,
            "recall": round(tp / gold, 4) if gold else None,
        }
    return out


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def agreement_report(items: Sequence[LabelItem], judge: str, seed: int = 42) -> dict[str, Any]:
    pairs = [
        (i.human_label, i.auto_labels[judge])
        for i in items
        if i.human_label is not None and not i.skipped and judge in i.auto_labels
    ]
    human = [h for h, _ in pairs]
    auto = [a if a in JUDGED_LABELS else "unsupported" for _, a in pairs]
    k3 = cohen_kappa(human, auto)
    k2 = cohen_kappa(to_binary(human), to_binary(auto))
    ci3 = bootstrap_kappa_ci(human, auto, seed=seed)
    ci2 = bootstrap_kappa_ci(to_binary(human), to_binary(auto), seed=seed)
    n = len(pairs)
    human_faith = sum(h == "supported" for h in human) / n if n else None
    judge_faith = sum(a == "supported" for a in auto) / n if n else None
    return {
        "judge": judge,
        "n_labelled": n,
        "n_total": len(items),
        "n_skipped": sum(i.skipped for i in items),
        "accuracy_3way": _r(sum(h == a for h, a in pairs) / n) if n else None,
        "kappa_3way": _r(k3),
        "kappa_3way_ci95": [_r(x) for x in ci3] if ci3 else None,
        "kappa_3way_band": interpret_kappa(k3),
        "kappa_binary": _r(k2),
        "kappa_binary_ci95": [_r(x) for x in ci2] if ci2 else None,
        "kappa_binary_band": interpret_kappa(k2),
        "faithfulness_human": _r(human_faith),
        "faithfulness_judge": _r(judge_faith),
        "confusion": confusion(human, auto, JUDGED_LABELS),
        "per_class": per_class(human, auto, JUDGED_LABELS),
    }


def report_markdown(reports: Sequence[dict[str, Any]]) -> str:
    short = {"supported": "S", "partially_supported": "P", "unsupported": "U"}
    lines = ["# Faithfulness checker validation", "",
             "| Judge | n | Acc (3-way) | κ 3-way [95% CI] | κ binary [95% CI] | "
             "Faith. human | Faith. judge |",
             "|---|---|---|---|---|---|---|"]

    def ci(r: dict[str, Any], key: str) -> str:
        v = r[key]
        bounds = r[f"{key}_ci95"]
        if v is None:
            return "-"
        return f"{v:.3f} [{bounds[0]:.2f}, {bounds[1]:.2f}]" if bounds else f"{v:.3f}"

    def f(x: float | None) -> str:
        return "-" if x is None else f"{x:.3f}"

    for r in reports:
        lines.append(
            f"| {r['judge']} | {r['n_labelled']} | {f(r['accuracy_3way'])} | "
            f"{ci(r, 'kappa_3way')} ({r['kappa_3way_band']}) | "
            f"{ci(r, 'kappa_binary')} ({r['kappa_binary_band']}) | "
            f"{f(r['faithfulness_human'])} | {f(r['faithfulness_judge'])} |"
        )
    for r in reports:
        lines += ["", f"## Confusion matrix: {r['judge']}", "",
                  "rows = human, columns = judge", "",
                  "| | " + " | ".join(short[x] for x in JUDGED_LABELS) + " |",
                  "|---|" + "---|" * len(JUDGED_LABELS)]
        for h in JUDGED_LABELS:
            row = r["confusion"][h]
            lines.append(f"| **{short[h]}** | " + " | ".join(str(row[j]) for j in JUDGED_LABELS)
                         + " |")
    lines += ["", "S = supported, P = partially_supported, U = unsupported. "
              "Binary κ treats P and U as not supported. Bands: Landis & Koch (1977)."]
    return "\n".join(lines) + "\n"
