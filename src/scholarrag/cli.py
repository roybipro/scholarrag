"""Typer CLI (FR-33): ingest, index, docs, ask, eval, serve."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from scholarrag.config import load_settings
from scholarrag.generation.llm import LLMError
from scholarrag.logs import setup_logging
from scholarrag.models import Filters
from scholarrag.retrieval.index import IndexMismatchError
from scholarrag.service import ScholarRAG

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
    folder: Annotated[Path, typer.Argument(help="Folder of PDFs (searched recursively).")],
    tag: Annotated[list[str] | None, typer.Option("--tag", "-t", help="Tag to attach.")] = None,
) -> None:
    """Add PDFs to the corpus. Duplicates are skipped; bad files are logged and skipped."""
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
    typer.echo(json.dumps(report.summary()))


@app.command("index")
def index_cmd(ctx: typer.Context) -> None:
    """Rebuild the vector index with the current chunking/embedding config."""
    n = _service(ctx).rebuild_index()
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
) -> None:
    """Edit a document's title, year or tags (tags replace existing ones)."""
    doc = _service(ctx).registry.update_document(doc_id, title=title, year=year, tags=tag)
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
            typer.echo(f"  [{c['index']}] {c['title']}, p.{c['page']}  ({c['chunk_id']})")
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
    mode: Annotated[str | None, typer.Option(help="dense or hybrid.")] = None,
    llm_provider: Annotated[str | None, typer.Option(help="ollama or anthropic.")] = None,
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
    filters = Filters(doc_ids=doc or None, years=year or None, tags=tag or None)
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


if __name__ == "__main__":
    app()
