"""FAISS vector index with a JSON sidecar mapping positions to chunk IDs (FR-11, FR-12)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from scholarrag.retrieval.embedder import Vectors


class IndexMismatchError(RuntimeError):
    """The stored index was built with a different embedding model; run `scholarrag index`."""


class VectorIndex:
    """Exact inner-product search over normalised vectors (= cosine similarity)."""

    def __init__(self, dim: int, model_name: str) -> None:
        self.dim = dim
        self.model_name = model_name
        self._index: Any = faiss.IndexFlatIP(dim)
        self.chunk_ids: list[str] = []
        # Chunking config the indexed chunks were made with (provenance for eval runs);
        # `mixed_chunking` is set when documents were added under a different config.
        self.chunking: dict[str, Any] | None = None
        self.mixed_chunking = False

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def add(self, chunk_ids: Sequence[str], vectors: Vectors) -> None:
        if len(chunk_ids) != vectors.shape[0]:
            raise ValueError("chunk_ids and vectors length differ")
        if len(chunk_ids) == 0:
            return
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.chunk_ids.extend(chunk_ids)

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]:
        if len(self) == 0:
            return []
        k = min(k, len(self))
        scores, idx = self._index.search(np.ascontiguousarray(query, dtype=np.float32), k)
        return [
            (self.chunk_ids[i], float(s))
            for i, s in zip(idx[0].tolist(), scores[0].tolist(), strict=True)
            if i >= 0
        ]

    def remove(self, chunk_ids: Sequence[str]) -> int:
        drop = set(chunk_ids)
        keep = [i for i, cid in enumerate(self.chunk_ids) if cid not in drop]
        removed = len(self.chunk_ids) - len(keep)
        if removed == 0:
            return 0
        vectors = (
            self._index.reconstruct_n(0, len(self.chunk_ids))[keep]
            if keep
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        ids = [self.chunk_ids[i] for i in keep]
        self._index = faiss.IndexFlatIP(self.dim)
        self.chunk_ids = []
        self.add(ids, vectors)
        return removed

    # persistence -----------------------------------------------------------
    @staticmethod
    def paths(index_dir: Path, name: str) -> tuple[Path, Path]:
        return index_dir / f"{name}.faiss", index_dir / f"{name}.meta.json"

    def save(self, index_dir: Path, name: str) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        vec_path, meta_path = self.paths(index_dir, name)
        faiss.write_index(self._index, str(vec_path))
        meta = {"model": self.model_name, "dim": self.dim, "chunk_ids": self.chunk_ids,
                "chunking": self.chunking, "mixed_chunking": self.mixed_chunking}
        meta_path.write_text(json.dumps(meta))

    @classmethod
    def load(cls, index_dir: Path, name: str, expected_model: str) -> VectorIndex | None:
        vec_path, meta_path = cls.paths(index_dir, name)
        if not (vec_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text())
        if meta["model"] != expected_model:
            raise IndexMismatchError(
                f"index '{name}' was built with '{meta['model']}' but config uses "
                f"'{expected_model}'. Run `scholarrag index` to rebuild."
            )
        inst = cls(int(meta["dim"]), meta["model"])
        inst._index = faiss.read_index(str(vec_path))
        inst.chunk_ids = list(meta["chunk_ids"])
        inst.chunking = meta.get("chunking")
        inst.mixed_chunking = bool(meta.get("mixed_chunking", False))
        if inst._index.ntotal != len(inst.chunk_ids):
            raise IndexMismatchError("index and metadata are out of sync; rebuild the index")
        return inst
