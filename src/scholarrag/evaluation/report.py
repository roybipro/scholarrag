"""Draft results section from eval runs (M7): tables, CIs, significance, error analysis.

Numbers come only from saved runs. Setup facts come from each run's config.yaml.
Interpretation is left as TODO lines for the author: this produces the evidence, not the
argument.

Statistics
- 95% CIs: percentile bootstrap over questions (2000 resamples, fixed seed).
- Each condition vs the baseline: paired randomisation test on per-question scores
  (compare.paired_test), Holm-Bonferroni corrected across the comparisons for each metric.
"""

from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from scholarrag.evaluation.compare import paired_test
from scholarrag.evaluation.errors import CATEGORIES, analyse, load_rows

RETRIEVAL_COLS = (("recall@1", "R@1"), ("recall@5", "R@5"), ("mrr", "MRR"))
GENERATION_COLS = (
    ("faithfulness", "Faithfulness"),
    ("refusal_accuracy_not_in_corpus", "Refusal acc."),
    ("false_refusal_rate", "False refusal"),
    ("invalid_citation_rate", "Invalid cit."),
)
LOWER_IS_BETTER = {"false_refusal_rate", "invalid_citation_rate"}
# Paired per-question key for each tested metric.
TESTED = {"mrr": "rr", "recall@5": "recall@5", "faithfulness": "faithfulness"}


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42
                 ) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot) - 1], 4)]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    out: dict[str, float] = {}
    running = 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[key]))
        out[key] = round(running, 4)
    return out


def _per_question(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    return {str(r["id"]): float(r[key]) for r in rows
            if r["answerable"] and r.get(key) is not None}


def _config(run_dir: Path) -> dict[str, Any]:
    f = run_dir / "config.yaml"
    data: dict[str, Any] = (yaml.safe_load(f.read_text()) or {}) if f.exists() else {}
    return data


def build_report(runs_dir: Path, conditions: list[dict[str, Any]],
                 source: str | None = None, seed: int = 42) -> dict[str, Any]:
    """`conditions`: dicts with run_id and optional chunking / variant / n_docs / n_chunks.
    The first condition is the baseline."""
    if not conditions:
        raise ValueError("no runs to report on")
    rows: dict[str, list[dict[str, Any]]] = {}
    out_conds = []
    for c in conditions:
        run_dir = runs_dir / c["run_id"]
        if not (run_dir / "metrics.json").exists():
            raise FileNotFoundError(f"run {c['run_id']} not found in {runs_dir}")
        rows[c["run_id"]] = load_rows(run_dir)
        cfg = _config(run_dir)
        out_conds.append({
            **{k: v for k, v in c.items() if k != "metrics"},
            "chunking": c.get("chunking") or cfg.get("chunking", {}).get("strategy"),
            "variant": c.get("variant") or _variant_label(cfg),
            "metrics": json.loads((run_dir / "metrics.json").read_text()),
            "ci": {},
            "vs_baseline": {},
        })

    base = out_conds[0]
    base_ids = {str(r["id"]): r["question"] for r in rows[base["run_id"]]}
    for c in out_conds[1:]:
        ids = {str(r["id"]): r["question"] for r in rows[c["run_id"]]}
        if ids != base_ids:
            raise ValueError(f"run {c['run_id']} is not on the same gold set as the baseline")

    for c in out_conds:
        for metric, key in TESTED.items():
            vals = list(_per_question(rows[c["run_id"]], key).values())
            if vals:
                c["ci"][metric] = bootstrap_ci(vals, seed=seed)

    # Paired tests vs baseline, then Holm across conditions for each metric.
    for metric, key in TESTED.items():
        raw: dict[str, float] = {}  # keyed by condition position: runs may repeat
        b = _per_question(rows[base["run_id"]], key)
        for pos, c in enumerate(out_conds[1:], start=1):
            v = _per_question(rows[c["run_id"]], key)
            common = sorted(set(b) & set(v))
            if not common:
                continue
            t = paired_test([b[q] for q in common], [v[q] for q in common], seed=seed)
            c["vs_baseline"][metric] = {"delta": t["delta"], "p": t["p_value"],
                                        "wins": t["wins"], "losses": t["losses"]}
            if t["p_value"] is not None:
                raw[str(pos)] = t["p_value"]
        for pos_key, p_adj in holm(raw).items():
            out_conds[int(pos_key)]["vs_baseline"][metric]["p_holm"] = p_adj

    best = max(out_conds, key=lambda c: (c["metrics"].get("mrr") or 0.0))
    base_rows = rows[base["run_id"]]
    cfg = _config(runs_dir / base["run_id"])
    generated = "faithfulness" in base["metrics"]
    tags = sorted({t for r in base_rows for t in (r.get("tags") or [])})
    return {
        "source": source,
        "date": date.today().isoformat(),
        "generated": generated,
        "setup": {
            "n_questions": len(base_rows),
            "n_answerable": sum(bool(r["answerable"]) for r in base_rows),
            "n_not_in_corpus": sum(not r["answerable"] for r in base_rows),
            "tags": tags,
            "embedding_model": cfg.get("embedding", {}).get("model"),
            "chunk_size": cfg.get("chunking", {}).get("size"),
            "chunk_overlap": cfg.get("chunking", {}).get("overlap"),
            "top_k": cfg.get("retrieval", {}).get("top_k"),
            "candidates": cfg.get("retrieval", {}).get("candidates"),
            "reranker": cfg.get("rerank", {}).get("model"),
            "llm": f"{cfg.get('llm', {}).get('provider')}:{cfg.get('llm', {}).get('model')}",
            "judge": _judge(cfg),
            "seed": cfg.get("seed"),
            "corpus": {c["chunking"]: {"docs": c.get("n_docs"), "chunks": c.get("n_chunks")}
                       for c in out_conds if c.get("n_docs") is not None},
        },
        "baseline": base["run_id"],
        "best": best["run_id"],
        "conditions": out_conds,
        "errors": {base["run_id"]: analyse(runs_dir / base["run_id"]),
                   best["run_id"]: analyse(runs_dir / best["run_id"])},
    }


def _variant_label(cfg: dict[str, Any]) -> str:
    mode = cfg.get("retrieval", {}).get("mode", "dense")
    return f"{mode}-rerank" if cfg.get("rerank", {}).get("enabled") else str(mode)


def _judge(cfg: dict[str, Any]) -> str:
    f, llm = cfg.get("faithfulness", {}), cfg.get("llm", {})
    return f"{f.get('provider') or llm.get('provider')}:{f.get('model') or llm.get('model')}"


# rendering ------------------------------------------------------------------------
def _best_values(conds: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(c["metrics"][key]) for c in conds if c["metrics"].get(key) is not None]
    if not vals:
        return None
    return min(vals) if key in LOWER_IS_BETTER else max(vals)


def _num(v: Any) -> str:
    return "-" if v is None else f"{v:.3f}"


def _p(v: dict[str, Any] | None) -> str:
    if not v or v.get("p") is None:
        return "-"
    p = v.get("p_holm", v["p"])
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def report_markdown(rep: dict[str, Any]) -> str:
    s, conds = rep["setup"], rep["conditions"]
    corpus = ", ".join(
        f"{v['chunks']} passages with {k} chunking" for k, v in s["corpus"].items()
    )
    n_docs = next((v["docs"] for v in s["corpus"].values()), None)
    lines = [
        "# Results (draft)",
        "",
        f"Generated by `scholarrag report` on {rep['date']}"
        + (f" from {rep['source']}" if rep["source"] else "")
        + ". Every number comes from a saved run; lines starting with TODO are yours to write.",
        "",
        "## Setup",
        "",
        f"- Corpus: {n_docs if n_docs is not None else 'see runs'} papers"
        + (f" ({corpus})." if corpus else "."),
        f"- Gold set: {s['n_questions']} questions, {s['n_answerable']} answerable and "
        f"{s['n_not_in_corpus']} not in the corpus"
        + (f"; tags: {', '.join(s['tags'])}." if s["tags"] else "."),
        f"- Retrieval: {s['embedding_model']}, top-{s['top_k']} passages from "
        f"{s['candidates']} candidates"
        + (f"; reranked variants use {s['reranker']}"
           if any("rerank" in str(c["variant"]) for c in conds) else "")
        + f". Chunks of {s['chunk_size']} characters with {s['chunk_overlap']} overlap.",
    ]
    if rep["generated"]:
        lines.append(f"- Generation: {s['llm']}. Claims judged by {s['judge']}.")
    lines += [
        f"- Seed {s['seed']}. 95% confidence intervals: bootstrap over questions (2000 "
        "resamples). Differences from the baseline: two-sided paired randomisation test, "
        f"Holm-corrected across the {len(conds) - 1} comparisons per metric.",
        "",
        "## Retrieval",
        "",
        f"Baseline: {conds[0]['chunking']} chunking, {conds[0]['variant']} retrieval. "
        "Best value per column in bold.",
        "",
        "| Chunking | Retrieval | R@1 | R@5 | MRR [95% CI] | \u0394MRR | p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    best = {k: _best_values(conds, k) for k, _ in RETRIEVAL_COLS + GENERATION_COLS}

    def cell(c: dict[str, Any], key: str) -> str:
        v = c["metrics"].get(key)
        txt = _num(v)
        return f"**{txt}**" if v is not None and v == best[key] and len(conds) > 1 else txt

    for i, c in enumerate(conds):
        ci = c["ci"].get("mrr")
        ci_txt = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        vs = c["vs_baseline"].get("mrr")
        delta = "baseline" if i == 0 else (f"{vs['delta']:+.3f}" if vs else "-")
        lines.append(f"| {c['chunking']} | {c['variant']} | {cell(c, 'recall@1')} | "
                     f"{cell(c, 'recall@5')} | {cell(c, 'mrr')}{ci_txt} | {delta} | "
                     f"{'' if i == 0 else _p(vs)} |")
    lines += ["", "TODO: which factor matters more, chunking or retrieval mode? Are the "
                  "differences significant after correction?"]

    if rep["generated"]:
        lines += ["", "## Generation", "",
                  "| Chunking | Retrieval | Faithfulness [95% CI] | p (Holm) | Refusal acc. | "
                  "False refusal | Invalid cit. | p95 generate (s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for i, c in enumerate(conds):
            ci = c["ci"].get("faithfulness")
            ci_txt = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
            p95 = c["metrics"].get("p95_generate_ms")
            lines.append(
                f"| {c['chunking']} | {c['variant']} | {cell(c, 'faithfulness')}{ci_txt} | "
                f"{'' if i == 0 else _p(c['vs_baseline'].get('faithfulness'))} | "
                f"{cell(c, 'refusal_accuracy_not_in_corpus')} | "
                f"{cell(c, 'false_refusal_rate')} | {cell(c, 'invalid_citation_rate')} | "
                f"{'-' if p95 is None else f'{p95 / 1000:.1f}'} |")
        lines += ["", "Faithfulness is scored by an LLM judge. Report its agreement with your "
                      "hand labels (`scholarrag claims agreement`, Cohen's kappa) next to these "
                      "numbers.", "",
                  "TODO: does better retrieval translate into more faithful answers?"]

    errs = rep["errors"]
    runs = list(dict.fromkeys([rep["baseline"], rep["best"]]))
    names = {c["run_id"]: f"{c['chunking']}/{c['variant']}" for c in conds}
    lines += ["", "## Error analysis", "",
              "Each question is assigned to the earliest stage that failed.", "",
              "| Outcome | " + " | ".join(names[r] for r in runs) + " |",
              "|---" * (len(runs) + 1) + "|"]
    for cat in CATEGORIES:
        if any(cat in errs[r]["counts"] for r in runs):
            lines.append(f"| {cat} | "
                         + " | ".join(str(errs[r]["counts"].get(cat, 0)) for r in runs) + " |")
    tags = [t for t in errs[runs[-1]]["per_tag"] if t != "untagged"]
    if tags:
        lines += ["", "MRR by question tag:", "",
                  "| Tag | n | " + " | ".join(names[r] for r in runs) + " |",
                  "|---" * (len(runs) + 2) + "|"]
        for t in tags:
            pt = [errs[r]["per_tag"].get(t, {}) for r in runs]
            lines.append(f"| {t} | {pt[0].get('n', '-')} | "
                         + " | ".join(_num(x.get("mrr")) for x in pt) + " |")
    lines += ["", "TODO: read the retrieval_miss and unfaithful questions "
                  "(`scholarrag errors <run>`) and group them into causes."]

    caveats = []
    if s["n_answerable"] < 30:
        caveats.append(f"Only {s['n_answerable']} answerable questions: confidence intervals "
                       "are wide and small differences will not be significant.")
    if s["n_not_in_corpus"] < 10:
        caveats.append(f"Only {s['n_not_in_corpus']} not-in-corpus questions: refusal "
                       "accuracy rests on very few cases.")
    if caveats:
        lines += ["", "## Caveats", ""] + [f"- {c}" for c in caveats]
    return "\n".join(lines) + "\n"


def report_latex(rep: dict[str, Any]) -> str:
    """booktabs tables for the thesis (\\usepackage{booktabs})."""
    conds = rep["conditions"]
    best = {k: _best_values(conds, k) for k, _ in RETRIEVAL_COLS + GENERATION_COLS}

    def val(c: dict[str, Any], key: str) -> str:
        v = c["metrics"].get(key)
        if v is None:
            return "--"
        txt = f"{v:.3f}"
        return f"\\textbf{{{txt}}}" if v == best[key] and len(conds) > 1 else txt

    def sig(c: dict[str, Any], metric: str) -> str:
        v = c["vs_baseline"].get(metric)
        p = None if not v or v.get("p") is None else v.get("p_holm", v["p"])
        return "$^{*}$" if p is not None and p < 0.05 else ""

    out = [
        "% Generated by scholarrag report. Requires \\usepackage{booktabs}.",
        "\\begin{table}[t]", "\\centering",
        "\\begin{tabular}{llrrr}", "\\toprule",
        "Chunking & Retrieval & R@1 & R@5 & MRR \\\\", "\\midrule",
    ]
    out += [f"{c['chunking']} & {c['variant']} & {val(c, 'recall@1')} & {val(c, 'recall@5')}"
            f" & {val(c, 'mrr')}{sig(c, 'mrr')} \\\\" for c in conds]
    out += ["\\bottomrule", "\\end{tabular}",
            f"\\caption{{Retrieval on {rep['setup']['n_answerable']} answerable questions. "
            "$^{*}$: differs from the baseline (first row), $p<0.05$, paired randomisation "
            "test, Holm-corrected.}", "\\label{tab:retrieval}", "\\end{table}"]
    if rep["generated"]:
        out += ["", "\\begin{table}[t]", "\\centering", "\\begin{tabular}{llrrrr}", "\\toprule",
                "Chunking & Retrieval & Faithful. & Refusal acc. & False ref. & Invalid cit. \\\\",
                "\\midrule"]
        out += [f"{c['chunking']} & {c['variant']} & {val(c, 'faithfulness')}"
                f"{sig(c, 'faithfulness')} & {val(c, 'refusal_accuracy_not_in_corpus')} & "
                f"{val(c, 'false_refusal_rate')} & {val(c, 'invalid_citation_rate')} \\\\"
                for c in conds]
        out += ["\\bottomrule", "\\end{tabular}",
                "\\caption{Answer quality. Faithfulness is the share of claims an LLM judge "
                "found supported by their cited passage.}", "\\label{tab:generation}",
                "\\end{table}"]
    return "\n".join(out) + "\n"
