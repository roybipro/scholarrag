"""Paired comparison of two eval runs on the same gold set (M5 exit criterion).

Per-question scores are paired by question ID, so the test asks "on the same questions, is
B better than A?", which needs far fewer questions than comparing two unpaired means.
Significance uses a paired randomisation (sign-flip) test, the usual choice in IR, and the
95% CI of the mean difference comes from a paired bootstrap.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import yaml

# Per-question values that can be paired: row key -> which questions it applies to.
PAIRED: dict[str, str] = {
    "rr": "answerable",
    "recall@1": "answerable",
    "recall@3": "answerable",
    "recall@5": "answerable",
    "recall@10": "answerable",
    "faithfulness": "answerable",
    "refusal_correct": "all",
}
LOWER_IS_BETTER = ("false_refusal_rate", "invalid_citation_rate", "p95_generate_ms")


def resolve_run(runs_dir: Path, ref: str | Path) -> Path:
    """Accept a run folder path or a run ID under runs_dir."""
    path = Path(ref)
    if (path / "metrics.json").exists():
        return path
    name = str(ref)
    if Path(name).name == name and (runs_dir / name / "metrics.json").exists():
        return runs_dir / name
    raise FileNotFoundError(f"no eval run at {ref} (or {runs_dir / name})")


def _rows(run_dir: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for line in (run_dir / "results.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if "refused" in row:
                # A refusal is correct exactly when the question is not in the corpus.
                row["refusal_correct"] = float(bool(row["refused"]) != bool(row["answerable"]))
            rows[str(row["id"])] = row
    return rows


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def config_diff(a_dir: Path, b_dir: Path) -> dict[str, tuple[Any, Any]]:
    """Settings that differ between the two runs (what the comparison actually tests)."""
    def load(p: Path) -> dict[str, Any]:
        f = p / "config.yaml"
        return _flatten(yaml.safe_load(f.read_text()) or {}) if f.exists() else {}

    a, b = load(a_dir), load(b_dir)
    return {
        k: (a.get(k), b.get(k))
        for k in sorted(set(a) | set(b))
        if a.get(k) != b.get(k) and not k.startswith("paths.")
    }


def paired_test(
    a: list[float], b: list[float], n_iter: int = 10000, n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Mean difference (b - a), two-sided sign-flip p-value, and paired bootstrap 95% CI."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    n = len(a)
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    out: dict[str, Any] = {
        "n": n,
        "mean_a": round(sum(a) / n, 4) if n else None,
        "mean_b": round(sum(b) / n, 4) if n else None,
        "delta": round(sum(diffs) / n, 4) if n else None,
        "wins": sum(d > 0 for d in diffs),
        "losses": sum(d < 0 for d in diffs),
        "ties": sum(d == 0 for d in diffs),
        "p_value": None,
        "ci95": None,
    }
    if n == 0:
        return out
    rng = random.Random(seed)
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        out["p_value"] = 1.0
    else:
        observed = abs(sum(nonzero))
        hits = sum(
            abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) >= observed - 1e-12
            for _ in range(n_iter)
        )
        out["p_value"] = round((hits + 1) / (n_iter + 1), 4)
    if n >= 2:
        means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
        out["ci95"] = [round(means[int(0.025 * n_boot)], 4),
                       round(means[int(0.975 * n_boot) - 1], 4)]
    return out


def compare_runs(a_dir: Path, b_dir: Path, seed: int = 42) -> dict[str, Any]:
    ma = json.loads((a_dir / "metrics.json").read_text())
    mb = json.loads((b_dir / "metrics.json").read_text())
    ra, rb = _rows(a_dir), _rows(b_dir)
    common = sorted(set(ra) & set(rb))
    mismatched = [q for q in common if ra[q]["question"] != rb[q]["question"]]
    if not common or mismatched:
        detail = f" (different question text for {mismatched[:3]})" if mismatched else ""
        raise ValueError(
            f"runs {a_dir.name} and {b_dir.name} are not on the same gold set{detail}"
        )

    metrics = {}
    for key in sorted(set(ma) & set(mb)):
        va, vb = ma[key], mb[key]
        if (isinstance(va, int | float) and isinstance(vb, int | float)
                and not key.startswith("n_")):
            metrics[key] = {"a": va, "b": vb, "delta": round(vb - va, 4)}

    paired = {}
    for key, scope in PAIRED.items():
        qs = [
            q for q in common
            if (scope == "all" or ra[q]["answerable"])
            and ra[q].get(key) is not None and rb[q].get(key) is not None
        ]
        if qs:
            paired[key] = paired_test([float(ra[q][key]) for q in qs],
                                      [float(rb[q][key]) for q in qs], seed=seed)

    changed = []  # per-question reciprocal-rank changes, for error analysis
    for q in common:
        a_rr, b_rr = ra[q].get("rr"), rb[q].get("rr")
        if a_rr is not None and b_rr is not None and a_rr != b_rr:
            changed.append({"id": q, "question": ra[q]["question"], "rr_a": a_rr,
                            "rr_b": b_rr, "delta": round(b_rr - a_rr, 4)})
    changed.sort(key=lambda r: (r["delta"], r["id"]))

    return {
        "run_a": a_dir.name,
        "run_b": b_dir.name,
        "n_common": len(common),
        "only_in_a": sorted(set(ra) - set(rb)),
        "only_in_b": sorted(set(rb) - set(ra)),
        "config_diff": {k: list(v) for k, v in config_diff(a_dir, b_dir).items()},
        "metrics": metrics,
        "paired": paired,
        "regressions": [r for r in changed if r["delta"] < 0][:10],
        "improvements": [r for r in reversed(changed) if r["delta"] > 0][:10],
    }


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def comparison_markdown(cmp: dict[str, Any], alpha: float = 0.05) -> str:
    lines = [
        f"# Run comparison: {cmp['run_a']} (A) vs {cmp['run_b']} (B)",
        "",
        f"{cmp['n_common']} questions in common.",
    ]
    if cmp["config_diff"]:
        lines += ["", "## What changed", "", "| setting | A | B |", "|---|---|---|"]
        lines += [f"| {k} | {_fmt(a)} | {_fmt(b)} |" for k, (a, b) in cmp["config_diff"].items()]
    lines += [
        "",
        "## Paired per-question tests (B - A)",
        "",
        "| metric | n | A | B | delta | 95% CI | p | W/L/T |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, t in cmp["paired"].items():
        ci = f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]" if t["ci95"] else "-"
        sig = " *" if t["p_value"] is not None and t["p_value"] < alpha else ""
        lines.append(
            f"| {key} | {t['n']} | {_fmt(t['mean_a'])} | {_fmt(t['mean_b'])} | "
            f"{t['delta']:+.3f}{sig} | {ci} | {_fmt(t['p_value'])} | "
            f"{t['wins']}/{t['losses']}/{t['ties']} |"
        )
    lines += [
        "",
        f"\\* p < {alpha} (two-sided paired randomisation test). W/L/T = questions where B "
        "scored higher / lower / the same.",
        "",
        "## All metrics",
        "",
        "| metric | A | B | delta |",
        "|---|---|---|---|",
    ]
    lines += [f"| {k} | {_fmt(m['a'])} | {_fmt(m['b'])} | {m['delta']:+.4f} |"
              for k, m in cmp["metrics"].items()]
    lines += ["", "Lower is better for: " + ", ".join(LOWER_IS_BETTER) + "."]
    for title, key in (("Largest regressions (RR)", "regressions"),
                       ("Largest improvements (RR)", "improvements")):
        if cmp[key]:
            lines += ["", f"## {title}", "", "| id | question | A | B |", "|---|---|---|---|"]
            lines += [
                f"| {r['id']} | {r['question'][:80]} | {r['rr_a']:.3f} | {r['rr_b']:.3f} |"
                for r in cmp[key]
            ]
    return "\n".join(lines) + "\n"
