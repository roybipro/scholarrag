"""Full ablation matrix (M7): chunking strategies x retrieval variants on one gold set.

Chunking changes the index, so each non-current strategy is built in a scratch copy of the
registry (document IDs, titles and tags kept; PDFs re-read from their recorded paths) with
its own index. The user's working database and index are never modified. Every cell is an
ordinary eval run under runs/, and runs/ablations/<id>/manifest.json lists them with their
factors, which is what `scholarrag report` reads.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from scholarrag.config import with_overrides
from scholarrag.logs import get_logger
from scholarrag.service import ScholarRAG

log = get_logger("ablation")
CHUNKINGS = ("fixed", "section")


def ablations_dir(runs_dir: Path) -> Path:
    return runs_dir / "ablations"


def run_ablation(
    svc: ScholarRAG,
    gold: Path,
    chunkings: list[str],
    variants: list[tuple[str, dict[str, Any]]],
    *,
    generate: bool = False,
    name: str | None = None,
    keep_work: bool = False,
) -> Path:
    for c in chunkings:
        if c not in CHUNKINGS:
            raise ValueError(f"unknown chunking strategy {c!r}; use {', '.join(CHUNKINGS)}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", name or "").strip("-")[:40]
    out = ablations_dir(svc.settings.paths.runs_dir) / (f"{stamp}-{safe}" if safe else stamp)
    out.mkdir(parents=True)
    current = (svc.index.chunking or svc.settings.chunking.model_dump()).get("strategy")

    conditions: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    try:
        for strategy in chunkings:
            if strategy == current and not svc.index.mixed_chunking:
                cond_svc = svc
            else:
                work = out / "work" / strategy
                work.mkdir(parents=True)
                db = work / "registry.db"
                shutil.copyfile(svc.settings.paths.db_path, db)
                settings = with_overrides(svc.settings, {
                    "paths": {"db_path": str(db), "index_dir": str(work / "indexes")},
                    "chunking": {"strategy": strategy},
                })
                cond_svc = ScholarRAG(settings, embedder=svc.embedder, llm=svc._llm,
                                      judge_llm=svc._judge_llm, checker=svc._checker)
                report = cond_svc.rechunk()
                if report.missing:
                    missing[strategy] = report.missing
                    log.warning("ablation_missing_pdfs",
                                extra={"strategy": strategy, "missing": report.missing})
            docs = [d for d in cond_svc.registry.list_documents() if d.status == "indexed"]
            label = f"{safe}-{strategy}" if safe else f"abl-{strategy}"
            for vname, run_dir, metrics in cond_svc.sweep(gold, variants, generate=generate,
                                                          run_name=label):
                conditions.append({
                    "run_id": run_dir.name,
                    "chunking": strategy,
                    "variant": vname,
                    "n_docs": len(docs),
                    "n_chunks": sum(d.num_chunks for d in docs),
                    "metrics": metrics,
                })
            if cond_svc is not svc and svc._llm is None:
                svc._llm = cond_svc._llm  # reuse a client built for this condition
    finally:
        if not keep_work:
            shutil.rmtree(out / "work", ignore_errors=True)  # holds a copy of paper text

    manifest = {
        "id": out.name,
        "created": stamp,
        "gold": str(gold),
        "generate": generate,
        "factors": {"chunking": chunkings, "variant": [v for v, _ in variants]},
        "baseline": conditions[0]["run_id"] if conditions else None,
        "conditions": conditions,
        "missing_pdfs": missing,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("ablation_done", extra={"id": out.name, "runs": len(conditions)})
    return out


def load_manifest(runs_dir: Path, ref: str) -> dict[str, Any]:
    path = Path(ref)
    if path.is_dir():
        path = path / "manifest.json"
    elif path.name != "manifest.json":
        if Path(ref).name != ref:
            raise FileNotFoundError(f"no ablation at {ref}")
        path = ablations_dir(runs_dir) / ref / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no ablation manifest at {path}")
    data: dict[str, Any] = json.loads(path.read_text())
    return data
