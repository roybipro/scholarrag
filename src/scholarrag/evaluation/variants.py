"""Retrieval variants for `scholarrag sweep` (ablations on one ingested corpus).

A variant is a named set of config overrides. Presets cover the M5 comparison (dense vs
hybrid, with and without reranking); custom ones are written `name:key=value,key=value`,
e.g. `k10:retrieval.top_k=10` or `t55:retrieval.min_score=0.55`. Chunking and embedding
change the index itself, so they are compared with `scholarrag index --rechunk` and two
separate eval runs instead.
"""

from __future__ import annotations

from typing import Any

import yaml

PRESETS: dict[str, dict[str, Any]] = {
    "dense": {"retrieval": {"mode": "dense"}, "rerank": {"enabled": False}},
    "hybrid": {"retrieval": {"mode": "hybrid"}, "rerank": {"enabled": False}},
    "dense-rerank": {"retrieval": {"mode": "dense"}, "rerank": {"enabled": True}},
    "hybrid-rerank": {"retrieval": {"mode": "hybrid"}, "rerank": {"enabled": True}},
}
SWEEPABLE = ("retrieval", "rerank", "llm", "faithfulness")


def parse_variant(spec: str) -> tuple[str, dict[str, Any]]:
    spec = spec.strip()
    if spec in PRESETS:
        return spec, PRESETS[spec]
    name, sep, body = spec.partition(":")
    if not sep or not name or not body:
        raise ValueError(
            f"unknown variant {spec!r}: use one of {', '.join(PRESETS)} or name:key=value,..."
        )
    overrides: dict[str, Any] = {}
    for pair in body.split(","):
        key, eq, raw = pair.partition("=")
        parts = key.strip().split(".")
        if not eq or len(parts) != 2 or not all(parts):
            raise ValueError(f"bad override {pair!r} in {spec!r}; expected section.key=value")
        if parts[0] not in SWEEPABLE:
            raise ValueError(
                f"{parts[0]!r} cannot be swept on one index; sweepable: {', '.join(SWEEPABLE)}"
                " (change chunking/embedding with `scholarrag index --rechunk`)"
            )
        overrides.setdefault(parts[0], {})[parts[1]] = yaml.safe_load(raw)
    return name, overrides
