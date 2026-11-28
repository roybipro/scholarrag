"""Error analysis for one eval run (M7): where each question fails, and per-tag breakdowns.

Every question gets exactly one category, checked in pipeline order, so the counts add up
and each failure is blamed on the earliest stage that went wrong:

  not-in-corpus questions:  correct_refusal | answered_out_of_corpus
  answerable questions:     retrieval_miss    expected paper not in the answer's top-k
                            false_refusal     retrieved it, but refused anyway
                            unfaithful        answered, but some claim is not supported
                            invalid_citation  answered, but cited a passage it was not given
                            ranked_low        correct, expected paper found but not at rank 1
                            correct           expected paper at rank 1, answer fully supported
Retrieval-only runs use the retrieval categories only; not-in-corpus questions need a
generated answer to be judged and are left out of the counts.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from scholarrag.evaluation.metrics import mean

CATEGORIES = (
    "correct",
    "ranked_low",
    "retrieval_miss",
    "false_refusal",
    "unfaithful",
    "invalid_citation",
    "correct_refusal",
    "answered_out_of_corpus",
)
FAILURES = ("retrieval_miss", "false_refusal", "unfaithful", "invalid_citation",
            "answered_out_of_corpus")


def load_rows(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()
            if line.strip()]


def run_top_k(run_dir: Path) -> int:
    cfg = run_dir / "config.yaml"
    data = (yaml.safe_load(cfg.read_text()) or {}) if cfg.exists() else {}
    return int(data.get("retrieval", {}).get("top_k", 5))


def categorise(row: dict[str, Any], top_k: int) -> str | None:
    generated = "refused" in row
    if not row["answerable"]:
        if not generated:
            return None
        return "correct_refusal" if row["refused"] else "answered_out_of_corpus"
    rank = row.get("first_hit_rank")
    if rank is None or rank > top_k:
        return "retrieval_miss"
    if generated:
        if row["refused"]:
            return "false_refusal"
        faith = row.get("faithfulness")
        if faith is not None and faith < 1.0:
            return "unfaithful"
        if row.get("invalid_citations"):
            return "invalid_citation"
    return "correct" if rank == 1 else "ranked_low"


def analyse(run_dir: Path) -> dict[str, Any]:
    rows = load_rows(run_dir)
    top_k = run_top_k(run_dir)
    generated = bool(rows) and "refused" in rows[0]
    by_cat: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        cat = categorise(row, top_k)
        row["category"] = cat
        if cat is not None:
            by_cat[cat].append(str(row["id"]))

    # Per-tag breakdown (gold `tags`, e.g. factual / comparison / not_in_corpus).
    tags: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for tag in row.get("tags") or ["untagged"]:
            tags[tag].append(row)
    per_tag = {}
    for tag, trows in sorted(tags.items()):
        ans = [r for r in trows if r["answerable"]]
        entry: dict[str, Any] = {
            "n": len(trows),
            "mrr": mean([r["rr"] for r in ans]),
            "recall@5": mean([r["recall@5"] for r in ans]),
        }
        if generated:
            entry["faithfulness"] = mean([r["faithfulness"] for r in ans
                                          if r.get("faithfulness") is not None])
            entry["refusal_correct"] = mean(
                [float(bool(r["refused"]) != bool(r["answerable"])) for r in trows]
            )
        entry["failures"] = dict(Counter(r["category"] for r in trows
                                         if r["category"] in FAILURES))
        per_tag[tag] = entry

    # The claims behind "unfaithful", for reading through by hand.
    flagged_claims = [
        {"id": r["id"], "claim": c["text"], "label": c["label"], "rationale": c.get("rationale")}
        for r in rows if r["category"] == "unfaithful"
        for c in r.get("claims", [])
        if c.get("label") in ("unsupported", "partially_supported")
    ]
    return {
        "run": run_dir.name,
        "n_questions": len(rows),
        "generated": generated,
        "top_k": top_k,
        "counts": {c: len(by_cat[c]) for c in CATEGORIES if c in by_cat},
        "questions": dict(by_cat),
        "per_tag": per_tag,
        "flagged_claims": flagged_claims,
    }


def _cell(text: str | None, limit: int) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")[:limit]


def errors_markdown(a: dict[str, Any], max_examples: int = 8) -> str:
    total = sum(a["counts"].values()) or 1
    scope = "" if a["generated"] else " Retrieval only: no answers were generated."
    lines = [f"# Error analysis: {a['run']}", "",
             f"{a['n_questions']} questions, top-k = {a['top_k']}.{scope}", "",
             "| outcome | questions | share | examples |", "|---|---|---|---|"]
    for cat in CATEGORIES:
        if cat in a["counts"]:
            ids = a["questions"][cat]
            ex = ", ".join(ids[:max_examples]) + (" ..." if len(ids) > max_examples else "")
            lines.append(f"| {cat} | {a['counts'][cat]} | {a['counts'][cat] / total:.0%} | {ex} |")
    keys = [k for k in ("mrr", "recall@5", "faithfulness", "refusal_correct")
            if any(k in t for t in a["per_tag"].values())]
    lines += ["", "## By question tag", "", "| tag | n | " + " | ".join(keys) + " | failures |",
              "|---" * (len(keys) + 3) + "|"]
    for tag, t in a["per_tag"].items():
        vals = " | ".join("-" if t.get(k) is None else f"{t[k]:.3f}" for k in keys)
        fails = ", ".join(f"{k} {v}" for k, v in sorted(t["failures"].items())) or "none"
        lines.append(f"| {tag} | {t['n']} | {vals} | {fails} |")
    if a["flagged_claims"]:
        lines += ["", "## Claims the judge did not accept", "",
                  "| id | label | claim | judge's reason |", "|---|---|---|---|"]
        lines += [f"| {c['id']} | {c['label']} | {_cell(c['claim'], 140)} | "
                  f"{_cell(c['rationale'], 120)} |" for c in a["flagged_claims"][:30]]
    return "\n".join(lines) + "\n"
