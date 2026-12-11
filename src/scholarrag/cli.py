"""Typer CLI (FR-33): ingest, index, docs, ask, eval, serve."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Annotated, Any

import typer

from scholarrag.config import load_settings
from scholarrag.evaluation.ablation import load_manifest, run_ablation
from scholarrag.evaluation.agreement import agreement_report
from scholarrag.evaluation.agreement import report_markdown as agreement_markdown
from scholarrag.evaluation.annotation import (
    DEFAULT_LABEL_FILE,
    LabelItem,
    collect_claims,
    judges_in,
    load_items,
    rejudge,
    sample_items,
    save_items,
)
from scholarrag.evaluation.calibration import calibrate as calibrate_threshold
from scholarrag.evaluation.compare import compare_runs, comparison_markdown, resolve_run
from scholarrag.evaluation.errors import analyse, errors_markdown
from scholarrag.evaluation.report import build_report, report_latex, report_markdown
from scholarrag.evaluation.variants import parse_variant
from scholarrag.generation.faithfulness import FaithfulnessChecker, LLMJudge, NLIJudge
from scholarrag.generation.llm import LLMError, build_llm
from scholarrag.generation.summary import DEFAULT_PASSAGES
from scholarrag.ingest.ocr import OcrUnavailableError
from scholarrag.logs import setup_logging
from scholarrag.models import Filters
from scholarrag.retrieval.index import IndexMismatchError
from scholarrag.service import NoTextError, ScholarRAG

app = typer.Typer(
    help="ScholarRAG: grounded Q&A over your research papers, with citations.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)


def _service(ctx: typer.Context, overrides: dict[str, Any] | None = None) -> ScholarRAG:
    settings = load_settings(ctx.obj.get("config"), overrides)
    return ScholarRAG(settings)


def _fail(msg: str) -> None:
    typer.secho(msg, fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="YAML config file.")
    ] = None,
    log_level: Annotated[str, typer.Option(help="DEBUG, INFO, WARNING.")] = "WARNING",
) -> None:
    setup_logging(log_level.upper())
    ctx.obj = {"config": config}


@app.command()
def ingest(
    ctx: typer.Context,
    folder: Annotated[Path, typer.Argument(
        help="Folder of documents (.pdf, .md, .markdown, .txt, .tex; searched recursively).")],
    tag: Annotated[list[str] | None, typer.Option("--tag", "-t", help="Tag to attach.")] = None,
) -> None:
    """Add documents to the corpus (PDF, Markdown, TXT, LaTeX). Other files in the folder are
    ignored. Duplicates are skipped; bad files are logged and skipped. .bib files anywhere in
    the folder are then linked to the new and existing papers that have no entry yet."""
    try:
        report = _service(ctx).ingest(folder, tags=tag or [])
    except (FileNotFoundError, IndexMismatchError) as exc:
        _fail(str(exc))
        return
    for doc in report.added:
        status = "" if doc.status == "indexed" else f"  [{doc.status}]"
        typer.echo(f"+ {doc.id}  {doc.title[:70]}  ({doc.num_pages} p, {doc.num_chunks} chunks)"
                   f"{status}")
    for path in report.skipped_duplicates:
        typer.echo(f"= duplicate  {path}")
    for path, err in report.failed.items():
        typer.secho(f"! failed     {path}: {err}", fg=typer.colors.YELLOW)
    for doc_id, key in report.bib_linked.items():
        typer.echo(f"@ linked     {doc_id}  <- {key}")
    if report.bib_unmatched:
        keys = report.bib_unmatched
        shown = ", ".join(keys[:10]) + (f" and {len(keys) - 10} more" if len(keys) > 10 else "")
        typer.secho(f"? no paper for BibTeX keys: {shown}", fg=typer.colors.YELLOW)
    typer.echo(json.dumps(report.summary()))


@app.command("ocr")
def ocr_cmd(ctx: typer.Context) -> None:
    """OCR papers added as "no text layer" before OCR was on, and index them (FR-5).
    Needs `ocr.enabled: true` and the `ocr` extra plus Tesseract."""
    svc = _service(ctx)
    try:
        report = svc.retry_ocr()
    except OcrUnavailableError as exc:
        _fail(str(exc))
        return
    typer.echo(f"OCR'd {len(report.fixed)} papers into {report.chunks} chunks.")
    for doc_id in report.still_empty:
        typer.echo(f"  still no usable text: {doc_id}")
    for path in report.missing:
        typer.echo(f"  skipped, source file missing or changed: {path}")


@app.command("index")
def index_cmd(
    ctx: typer.Context,
    rechunk: Annotated[bool, typer.Option(
        "--rechunk", help="Re-extract and re-chunk all documents first (after changing `chunking`)."
    )] = False,
    strategy: Annotated[str | None, typer.Option(help="Chunking strategy: fixed or section.")]
    = None,
) -> None:
    """Rebuild the vector index with the current embedding config (and chunking, with
    --rechunk)."""
    if strategy and not rechunk:
        _fail("--strategy only applies together with --rechunk")
    svc = _service(ctx, {"chunking": {"strategy": strategy}} if strategy else None)
    if rechunk:
        report = svc.rechunk()
        typer.echo(f"Re-chunked {report.documents} documents into {report.chunks} chunks "
                   f"({svc.settings.chunking.strategy}).")
        for path in report.missing:
            typer.echo(f"  kept old chunks, source file missing or changed: {path}")
        if strategy and strategy != load_settings(ctx.obj.get("config")).chunking.strategy:
            typer.secho(f"Note: your config still says chunking.strategy: "
                        f"{load_settings(ctx.obj.get('config')).chunking.strategy}; set it to "
                        f"{strategy} so newly ingested papers match.", fg=typer.colors.YELLOW)
        return
    n = svc.rebuild_index()
    typer.echo(f"Indexed {n} chunks.")


@app.command()
def docs(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List documents in the corpus."""
    items = _service(ctx).registry.list_documents()
    if as_json:
        typer.echo(json.dumps([d.model_dump() for d in items], indent=2))
        return
    if not items:
        typer.echo("No documents yet. Run `scholarrag ingest data/raw/`.")
    for d in items:
        tags = f"  #{' #'.join(d.tags)}" if d.tags else ""
        typer.echo(f"{d.id}  {d.year or '----'}  {d.status:<13} {d.num_chunks:>4} ch  "
                   f"{d.title[:60]}{tags}")


@app.command()
def edit(
    ctx: typer.Context,
    doc_id: str,
    title: Annotated[str | None, typer.Option()] = None,
    year: Annotated[int | None, typer.Option()] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", "-t")] = None,
    author: Annotated[list[str] | None, typer.Option(
        "--author", "-a", help="Author name. Repeat for several; replaces the whole list.")] = None,
    venue: Annotated[str | None, typer.Option(help="Journal, conference or publisher.")] = None,
    doi: Annotated[str | None, typer.Option(help="DOI, stored as given.")] = None,
) -> None:
    """Edit a document's title, year, tags, authors, venue or DOI (repeated options such as
    --tag and --author replace the existing list)."""
    doc = _service(ctx).registry.update_document(
        doc_id, title=title, year=year, tags=tag, authors=author, venue=venue, doi=doi
    )
    if doc is None:
        _fail(f"no document {doc_id}")
        return
    typer.echo(json.dumps(doc.model_dump(), indent=2))


def _print_answer(resp_json: dict[str, Any]) -> None:
    typer.echo()
    typer.secho(resp_json["answer"], bold=True)
    if resp_json["refused"]:
        return
    if resp_json["citations"]:
        typer.echo("\nSources:")
        for c in resp_json["citations"]:
            ocr = " [OCR]" if c.get("ocr") else ""
            typer.echo(f"  [{c['index']}] {c['title']}, p.{c['page']}{ocr}  ({c['chunk_id']})")
            typer.secho(f"      \"{c['quote']}\"", dim=True)
    if resp_json["invalid_citations"]:
        typer.secho(f"\n! Citation markers with no matching source: "
                    f"{resp_json['invalid_citations']}", fg=typer.colors.RED)
    flagged = [c for c in resp_json["claims"] if c["label"] not in (None, "supported")]
    if flagged:
        typer.echo("\nClaim check:")
        colors = {"partially_supported": typer.colors.YELLOW}
        for c in flagged:
            typer.secho(f"  {c['label']:<20} {c['text']}",
                        fg=colors.get(c["label"], typer.colors.RED))
    if resp_json["faithfulness"] is not None:
        typer.echo(f"\nFaithfulness: {resp_json['faithfulness']:.2f}")
    typer.secho(f"Latency (ms): {resp_json['latency_ms']}", dim=True)


@app.command()
def ask(
    ctx: typer.Context,
    question: str,
    top_k: Annotated[int | None, typer.Option("--top-k", "-k")] = None,
    doc: Annotated[list[str] | None, typer.Option("--doc", help="Restrict to doc ID.")] = None,
    year: Annotated[list[int] | None, typer.Option("--year")] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", "-t")] = None,
    section: Annotated[list[str] | None, typer.Option(
        "--section", "-s", help="Restrict to a section, e.g. method, results, related_work."
    )] = None,
    mode: Annotated[str | None, typer.Option(help="dense or hybrid.")] = None,
    llm_provider: Annotated[str | None, typer.Option(
        help="ollama, groq, gemini, openrouter, cerebras, mistral, anthropic or openai.")] = None,
    llm_model: Annotated[str | None, typer.Option()] = None,
    check: Annotated[bool | None, typer.Option("--check/--no-check",
                                               help="Run the faithfulness checker.")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Ask a question; every claim in the answer cites a numbered source passage."""
    overrides: dict[str, Any] = {}
    if mode:
        overrides["retrieval"] = {"mode": mode}
    llm: dict[str, Any] = {}
    if llm_provider:
        llm["provider"] = llm_provider
    if llm_model:
        llm["model"] = llm_model
    if llm:
        overrides["llm"] = llm
    filters = Filters(doc_ids=doc or None, years=year or None, tags=tag or None,
                      sections=section or None)
    try:
        resp = _service(ctx, overrides).ask(question, top_k=top_k, filters=filters, check=check)
    except (LLMError, IndexMismatchError) as exc:
        _fail(str(exc))
        return
    data = resp.model_dump()
    if as_json:
        typer.echo(json.dumps(data, indent=2))
    else:
        _print_answer(data)


@app.command()
def summarize(
    ctx: typer.Context,
    doc_ids: Annotated[list[str] | None, typer.Argument(
        help="Document IDs (see `scholarrag docs`).")] = None,
    tag: Annotated[list[str] | None, typer.Option(
        "--tag", "-t", help="Also summarize every searchable paper with this tag.")] = None,
    passages: Annotated[int, typer.Option(
        "--passages", "-n", min=1, help="Passages read per paper, spread over its sections."
    )] = DEFAULT_PASSAGES,
    check: Annotated[bool | None, typer.Option("--check/--no-check",
                                               help="Run the faithfulness checker.")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Summarize papers, one cited summary each, to decide what to read in depth."""
    service = _service(ctx)
    wanted = list(doc_ids or [])
    if tag:
        wanted += [d.id for d in service.registry.list_documents()
                   if d.status == "indexed" and set(tag) & set(d.tags)]
    if not wanted:
        _fail(f"no searchable papers tagged {', '.join(tag)}" if tag
              else "give at least one document ID or --tag")
    try:
        result = service.summarize(wanted, passages=passages, check=check)
    except KeyError as exc:
        _fail(f"no document {exc.args[0]}")
        return
    except (LLMError, NoTextError) as exc:
        _fail(str(exc))
        return
    if as_json:
        typer.echo(json.dumps(result.model_dump(), indent=2))
        return
    for paper in result.papers:
        typer.echo(f"\n{paper.title}  ({paper.doc_id})")
        typer.secho(f"Read {paper.passages_read} of {paper.passages_total} passages", dim=True)
        _print_answer(paper.response.model_dump())


@app.command("eval")
def eval_cmd(
    ctx: typer.Context,
    gold: Annotated[Path, typer.Argument(help="Gold set JSONL.")] = Path("gold/questions.jsonl"),
    generate: Annotated[bool, typer.Option("--generate/--retrieval-only",
                                           help="Also generate + check answers.")] = False,
    name: Annotated[str | None, typer.Option(help="Suffix for the run folder.")] = None,
    mode: Annotated[str | None, typer.Option(help="dense or hybrid.")] = None,
    top_k: Annotated[int | None, typer.Option("--top-k", "-k")] = None,
) -> None:
    """Evaluate on a gold set; writes runs/<timestamp>/{config.yaml,metrics.json,results.jsonl}."""
    if not gold.exists():
        _fail(f"gold set not found: {gold} (see gold/questions.example.jsonl)")
    retrieval: dict[str, Any] = {}
    if mode:
        retrieval["mode"] = mode
    if top_k:
        retrieval["top_k"] = top_k
    try:
        svc = _service(ctx, {"retrieval": retrieval} if retrieval else None)
        run_dir, metrics = svc.evaluate(gold, generate=generate, run_name=name)
    except (LLMError, IndexMismatchError) as exc:
        _fail(str(exc))
        return
    typer.echo(json.dumps(metrics, indent=2))
    typer.echo(f"Saved run to {run_dir}")


def _runs_dir(ctx: typer.Context) -> Path:
    return load_settings(ctx.obj.get("config")).paths.runs_dir


@app.command()
def compare(
    ctx: typer.Context,
    run_a: Annotated[str, typer.Argument(help="Baseline run (folder or run ID).")],
    run_b: Annotated[str, typer.Argument(help="Candidate run (folder or run ID).")],
    output: Annotated[Path | None, typer.Option("--output", "-o",
                                                help="Write a markdown report.")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Paired comparison of two eval runs: deltas, 95% CIs and p-values per metric."""
    runs = _runs_dir(ctx)
    try:
        cmp = compare_runs(resolve_run(runs, run_a), resolve_run(runs, run_b))
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc))
        return
    md = comparison_markdown(cmp)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md)
    typer.echo(json.dumps(cmp, indent=2) if as_json else md)


@app.command()
def sweep(
    ctx: typer.Context,
    gold: Annotated[Path, typer.Argument(help="Gold set JSONL.")] = Path("gold/questions.jsonl"),
    variant: Annotated[list[str] | None, typer.Option(
        "--variant", "-v",
        help="Preset (dense, hybrid, dense-rerank, hybrid-rerank) or name:section.key=value,"
             "... Repeatable; the first is the baseline.",
    )] = None,
    generate: Annotated[bool, typer.Option("--generate/--retrieval-only")] = False,
    name: Annotated[str | None, typer.Option(help="Prefix for the run folders.")] = None,
) -> None:
    """Run several retrieval variants on the same index and compare each to the first."""
    if not gold.exists():
        _fail(f"gold set not found: {gold}")
    try:
        specs = [parse_variant(v) for v in (variant or ["dense", "hybrid"])]
    except ValueError as exc:
        _fail(str(exc))
        return
    if len({n for n, _ in specs}) != len(specs):
        _fail("variant names must be unique")
    try:
        results = _service(ctx).sweep(gold, specs, generate=generate, run_name=name)
    except (LLMError, IndexMismatchError) as exc:
        _fail(str(exc))
        return
    keys = ["recall@1", "recall@5", "mrr"] + (
        ["faithfulness", "refusal_accuracy_not_in_corpus", "false_refusal_rate"]
        if generate else []
    )
    typer.echo("| variant | " + " | ".join(keys) + " | run |")
    typer.echo("|---" * (len(keys) + 2) + "|")
    for vname, run_dir, metrics in results:
        vals = " | ".join(
            f"{metrics[k]:.3f}" if isinstance(metrics.get(k), int | float) else "-"
            for k in keys
        )
        typer.echo(f"| {vname} | {vals} | {run_dir.name} |")
    base_name, base_dir, _ = results[0]
    for vname, run_dir, _ in results[1:]:
        p = compare_runs(base_dir, run_dir)["paired"]
        parts = [
            f"{k} {p[k]['delta']:+.3f} (p={p[k]['p_value']})"
            for k in ("rr", "recall@5") if k in p
        ]
        typer.echo(f"{vname} vs {base_name}: " + ", ".join(parts))
    typer.echo(f"Full report: scholarrag compare {base_dir.name} <run>")


@app.command()
def calibrate(
    ctx: typer.Context,
    run: Annotated[str, typer.Argument(help="An eval run whose gold set has not-in-corpus "
                                            "questions.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Suggest retrieval.min_score (FR-23) from a run's retrieval scores."""
    settings = load_settings(ctx.obj.get("config"))
    try:
        result = calibrate_threshold(resolve_run(settings.paths.runs_dir, run),
                                     settings.retrieval.min_score)
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc))
        return
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    rec, cur = result["recommended"], result["current"]
    a, n = result["answerable_scores"], result["not_in_corpus_scores"]
    typer.echo(f"Top cosine score, answerable ({result['n_answerable']}): "
               f"min {a['min']}, median {a['median']}, max {a['max']}")
    typer.echo(f"Top cosine score, not in corpus ({result['n_not_in_corpus']}): "
               f"min {n['min']}, median {n['median']}, max {n['max']}")
    for label, r in (("current", cur), ("recommended", rec)):
        typer.echo(
            f"{label:>11}: min_score={r['min_score']}  refusal accuracy="
            f"{r['refusal_accuracy_not_in_corpus']}  false refusals={r['false_refusal_rate']}"
            f"  balanced={r['balanced_accuracy']}"
        )
    if not result["separable"]:
        typer.echo("Scores overlap: no threshold separates the two groups cleanly; the LLM's "
                   "own refusal has to handle the rest.")
    if result["warning"]:
        typer.secho(f"Note: {result['warning']}", fg=typer.colors.YELLOW)
    typer.echo(f"Apply with `retrieval.min_score: {rec['min_score']}` in your config "
               f"or SCHOLARRAG_RETRIEVAL__MIN_SCORE={rec['min_score']}.")


@app.command("check-llm")
def check_llm(
    ctx: typer.Context,
    judge: Annotated[bool, typer.Option("--judge", help="Check the judge model instead.")]
    = False,
) -> None:
    """Send one tiny request to the configured LLM to check the key, model and endpoint."""
    import time

    settings = load_settings(ctx.obj.get("config"))
    cfg = settings.faithfulness.judge_llm_config(settings.llm) if judge else settings.llm
    try:
        llm = build_llm(cfg)
        start = time.perf_counter()
        reply = llm.complete("Reply with exactly: OK", "Say OK.")
    except LLMError as exc:
        _fail(str(exc))
        return
    ms = (time.perf_counter() - start) * 1000
    where = "local" if llm.is_local else "hosted: your questions and passages are sent to it"
    typer.echo(f"{llm.name} answered {reply[:40]!r} in {ms:.0f} ms ({where}).")


# ---------------------------------------------------------------------------
# M7: ablation, error analysis, results draft
# ---------------------------------------------------------------------------
@app.command()
def ablate(
    ctx: typer.Context,
    gold: Annotated[Path, typer.Argument(help="Gold set JSONL.")] = Path("gold/questions.jsonl"),
    chunking: Annotated[list[str] | None, typer.Option(
        "--chunking", "-c", help="Chunking strategies (fixed, section). Repeatable.")] = None,
    variant: Annotated[list[str] | None, typer.Option(
        "--variant", "-v", help="Retrieval variants as in `sweep`. Repeatable.")] = None,
    generate: Annotated[bool, typer.Option("--generate/--retrieval-only")] = False,
    name: Annotated[str | None, typer.Option(help="Name for the ablation.")] = None,
    keep_work: Annotated[bool, typer.Option(
        help="Keep the scratch registries/indexes built per chunking strategy.")] = False,
) -> None:
    """Run every chunking x retrieval combination; your own index is left untouched."""
    if not gold.exists():
        _fail(f"gold set not found: {gold}")
    try:
        specs = [parse_variant(v) for v in (variant or ["dense", "hybrid", "hybrid-rerank"])]
    except ValueError as exc:
        _fail(str(exc))
        return
    if len({n for n, _ in specs}) != len(specs):
        _fail("variant names must be unique")
    svc = _service(ctx)
    try:
        out = run_ablation(svc, gold, chunking or ["fixed", "section"], specs,
                           generate=generate, name=name, keep_work=keep_work)
    except (ValueError, LLMError, IndexMismatchError) as exc:
        _fail(str(exc))
        return
    manifest = json.loads((out / "manifest.json").read_text())
    typer.echo("| chunking | retrieval | R@1 | R@5 | MRR | run |")
    typer.echo("|---|---|---|---|---|---|")
    for c in manifest["conditions"]:
        m = c["metrics"]
        typer.echo(f"| {c['chunking']} | {c['variant']} | {m['recall@1']:.3f} | "
                   f"{m['recall@5']:.3f} | {m['mrr']:.3f} | {c['run_id']} |")
    for strategy, paths in manifest["missing_pdfs"].items():
        typer.secho(f"Note: {len(paths)} PDFs missing for {strategy}; those papers kept their "
                    "old chunks.", fg=typer.colors.YELLOW)
    typer.echo(f"Ablation {manifest['id']}. Draft the results with: "
               f"scholarrag report --ablation {manifest['id']} -o docs/results.md")


@app.command()
def errors(
    ctx: typer.Context,
    run: Annotated[str, typer.Argument(help="Eval run (folder or run ID).")],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Sort every question in a run into a failure category, overall and by tag."""
    try:
        result = analyse(resolve_run(_runs_dir(ctx), run))
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc))
        return
    md = errors_markdown(result)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md)
    typer.echo(json.dumps(result, indent=2) if as_json else md)


@app.command()
def report(
    ctx: typer.Context,
    runs: Annotated[list[str] | None, typer.Argument(
        help="Runs to tabulate (first = baseline); or use --ablation.")] = None,
    ablation: Annotated[str | None, typer.Option(help="Ablation ID or folder.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o",
                                                help="Markdown draft.")] = None,
    latex: Annotated[Path | None, typer.Option(help="Also write booktabs tables.")] = None,
) -> None:
    """Draft a results section: tables with CIs, significance vs baseline, error analysis."""
    runs_dir = _runs_dir(ctx)
    if bool(runs) == bool(ablation):
        _fail("give either run IDs or --ablation, not both")
    try:
        if ablation:
            manifest = load_manifest(runs_dir, ablation)
            conditions, source = manifest["conditions"], f"ablation {manifest['id']}"
        else:
            conditions = [{"run_id": resolve_run(runs_dir, r).name} for r in runs or []]
            source = None
        rep = build_report(runs_dir, conditions, source=source)
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc))
        return
    md = report_markdown(rep)
    for path, text in ((output, md), (latex, report_latex(rep) if latex else None)):
        if path and text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    typer.echo(md)


@app.command()
def serve(
    ctx: typer.Context,
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False,
) -> None:
    """Start the REST API (FastAPI)."""
    import os

    import uvicorn

    if ctx.obj.get("config"):
        os.environ["SCHOLARRAG_CONFIG"] = str(ctx.obj["config"])
    uvicorn.run("scholarrag.api.app:create_app", factory=True, host=host, port=port,
                reload=reload)


# ---------------------------------------------------------------------------
# M4: faithfulness checker validation
# ---------------------------------------------------------------------------
claims_app = typer.Typer(
    help="Hand-label claims and measure agreement with the faithfulness checker (M4).",
    no_args_is_help=True,
)
app.add_typer(claims_app, name="claims")

_KEYS = {"s": "supported", "p": "partially_supported", "u": "unsupported"}


@claims_app.command("export")
def claims_export(
    ctx: typer.Context,
    runs: Annotated[list[Path], typer.Argument(help="Run folders from `eval --generate`.")],
    out: Annotated[Path, typer.Option("--out", "-o")] = DEFAULT_LABEL_FILE,
    n: Annotated[int, typer.Option("--n", help="Claims to sample.")] = 100,
    seed: Annotated[int, typer.Option()] = 42,
    stratify: Annotated[bool, typer.Option(
        help="Balance the sample across the judge's labels.")] = False,
    append: Annotated[bool, typer.Option(help="Add new claims to an existing file.")] = False,
    force: Annotated[bool, typer.Option(help="Overwrite an existing file (loses labels).")]
    = False,
) -> None:
    """Sample judged claims from eval runs into a label file (paper text: keep it local)."""
    existing: list[LabelItem] = []
    if out.exists():
        existing = load_items(out)
        labelled = sum(i.human_label is not None for i in existing)
        if not (append or force):
            _fail(f"{out} exists with {labelled} human labels. "
                  "Use --append to add claims or --force to overwrite.")
            return
        if force:
            existing = []
    svc = _service(ctx)
    pool = collect_claims(runs, svc.registry)
    seen = {i.id for i in existing}
    pool = [i for i in pool if i.id not in seen]
    if not pool:
        _fail("no new judged claims found. Run `scholarrag eval <gold> --generate` first.")
        return
    stratify_by = judges_in(pool)[0] if stratify else None
    sample = sample_items(pool, n, seed=seed, stratify_by=stratify_by)
    save_items(out, existing + sample)
    typer.echo(f"Wrote {len(sample)} claims to {out} ({len(existing) + len(sample)} total; "
               f"{len(pool)} available). Next: scholarrag claims label {out}")


def _show_item(item: LabelItem, pos: int, total: int) -> None:
    typer.echo("\n" + "─" * 80)
    typer.secho(f"[{pos}/{total}]  {item.id}", dim=True)
    typer.echo(f"Question: {item.question}")
    typer.secho("\nCLAIM:", bold=True)
    typer.secho(textwrap.fill(item.claim, 80, initial_indent="  ", subsequent_indent="  "),
                bold=True)
    for k, p in enumerate(item.passages, start=1):
        typer.secho(f"\nSOURCE {k}: {p.title}, p.{p.page}", fg=typer.colors.CYAN)
        typer.echo(textwrap.fill(p.text, 80, initial_indent="  ", subsequent_indent="  "))


@claims_app.command("label")
def claims_label(
    file: Annotated[Path, typer.Argument()] = DEFAULT_LABEL_FILE,
    relabel: Annotated[bool, typer.Option(help="Revisit already labelled claims.")] = False,
) -> None:
    """Label claims interactively. The judge's label is hidden. Saves after every answer."""
    if not file.exists():
        _fail(f"{file} not found. Create it with `scholarrag claims export`.")
        return
    items = load_items(file)
    todo = [i for i in items if relabel or (i.human_label is None and not i.skipped)]
    done = sum(i.human_label is not None for i in items)
    typer.echo(f"{done}/{len(items)} labelled, {len(todo)} to go.\n"
               "Is the CLAIM supported by the SOURCE text alone (no outside knowledge)?\n"
               "  s = supported   p = partially supported   u = unsupported\n"
               "  k = skip (can't judge)   n = add note   q = save and quit")
    for pos, item in enumerate(todo, start=1):
        _show_item(item, pos, len(todo))
        while True:
            current = f" (now: {item.human_label})" if item.human_label else ""
            key = typer.prompt(f"\nLabel{current} [s/p/u/k/n/q]").strip().lower()
            if key in _KEYS:
                item.human_label = _KEYS[key]  # type: ignore[assignment]
                item.skipped = False
                break
            if key == "k":
                item.skipped = True
                break
            if key == "n":
                item.note = typer.prompt("Note", default=item.note or "").strip() or None
                save_items(file, items)
                continue
            if key == "q":
                save_items(file, items)
                typer.echo(f"Saved. {sum(i.human_label is not None for i in items)}"
                           f"/{len(items)} labelled.")
                return
            typer.echo("Please type s, p, u, k, n or q.")
        save_items(file, items)
    typer.echo(f"\nAll done: {sum(i.human_label is not None for i in items)}/{len(items)} "
               f"labelled. Next: scholarrag claims agreement {file}")


@claims_app.command("rejudge")
def claims_rejudge(
    ctx: typer.Context,
    file: Annotated[Path, typer.Argument()] = DEFAULT_LABEL_FILE,
    provider: Annotated[str | None, typer.Option(help="ollama or anthropic.")] = None,
    model: Annotated[str | None, typer.Option(
        help="LLM judge model (default: faithfulness.model, else llm.model), "
        "or the NLI model with --nli.")] = None,
    nli: Annotated[bool, typer.Option(
        "--nli", help="Use the NLI checker (FR-27) instead of an LLM judge.")] = False,
) -> None:
    """Label the same claims with another judge model, to compare judges on one human set."""
    if not file.exists():
        _fail(f"{file} not found")
        return
    if nli and provider:
        _fail("--provider picks an LLM judge and can't be combined with --nli")
        return
    settings = load_settings(ctx.obj.get("config"))
    update = {k: v for k, v in {"provider": provider, "model": model}.items() if v}
    try:
        judge: FaithfulnessChecker
        if nli:
            f = settings.faithfulness
            judge = NLIJudge(model or f.nli_model, supported=f.nli_supported,
                             partial=f.nli_partial)
        else:
            # Start from the eval-time judge (`faithfulness.provider/model`, else the
            # generator), so a bare rejudge reproduces the labels' original judge.
            base = settings.faithfulness.judge_llm_config(settings.llm)
            judge = LLMJudge(build_llm(base.model_copy(update=update)))
        items = load_items(file)
        rejudge(items, judge)
    except LLMError as exc:
        _fail(str(exc))
        return
    save_items(file, items)
    typer.echo(f"Labelled {len(items)} claims with {judge.name}.")


@claims_app.command("agreement")
def claims_agreement(
    file: Annotated[Path, typer.Argument()] = DEFAULT_LABEL_FILE,
    judge: Annotated[list[str] | None, typer.Option(help="Judge name(s); default all.")]
    = None,
    out: Annotated[Path | None, typer.Option("--out", "-o",
                                             help="Also write the markdown report here.")]
    = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Cohen's kappa (3-way and binary, with 95% CIs) between your labels and each judge."""
    if not file.exists():
        _fail(f"{file} not found")
        return
    items = load_items(file)
    judges = judge or judges_in(items)
    if not judges:
        _fail("no judge labels in file")
        return
    reports = [agreement_report(items, j) for j in judges]
    if reports[0]["n_labelled"] == 0:
        _fail(f"no human labels yet. Run `scholarrag claims label {file}`.")
        return
    md = agreement_markdown(reports)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md)
    if as_json:
        typer.echo(json.dumps(reports, indent=2))
    else:
        typer.echo(md)
    if any(r["n_labelled"] < 100 for r in reports):
        typer.secho("Note: PRD section 11 asks for at least 100 labelled claims before "
                    "reporting faithfulness numbers.", fg=typer.colors.YELLOW)


if __name__ == "__main__":
    app()
