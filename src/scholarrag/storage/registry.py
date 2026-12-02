"""SQLite document registry: `documents` and `chunks` tables (PRD section 9)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from sqlalchemy import (
    Boolean,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from scholarrag.models import Chunk, DocStatus, DocumentInfo


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    file_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    path: Mapped[str] = mapped_column(Text)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tags: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(32), default="indexed")
    num_pages: Mapped[int] = mapped_column(Integer, default=0)
    authors: Mapped[str] = mapped_column(Text, default="[]")
    venue: Mapped[str | None] = mapped_column(Text, nullable=True)
    doi: Mapped[str | None] = mapped_column(Text, nullable=True)
    bibtex_key: Mapped[str | None] = mapped_column(Text, nullable=True)


# Columns added after v0.1, with the SQL type and default used to add them to an existing
# database. create_all() only creates missing tables, never missing columns.
_ADDED_DOCUMENT_COLUMNS = {
    "authors": "TEXT NOT NULL DEFAULT '[]'",
    "venue": "TEXT",
    "doi": "TEXT",
    "bibtex_key": "TEXT",
}
_ADDED_CHUNK_COLUMNS = {
    "ocr": "BOOLEAN NOT NULL DEFAULT 0",
}


class ChunkRow(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    doc_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    page: Mapped[int] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(Text, nullable=True)
    text: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    seq: Mapped[int] = mapped_column(Integer, index=True)
    ocr: Mapped[bool] = mapped_column(Boolean, default=False)


def _to_chunk(row: ChunkRow) -> Chunk:
    return Chunk(
        id=row.id,
        doc_id=row.doc_id,
        page=row.page,
        section=row.section,
        text=row.text,
        char_start=row.char_start,
        char_end=row.char_end,
        ocr=bool(row.ocr),
    )


class Registry:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{db_path}", future=True)
        try:
            Base.metadata.create_all(self.engine)
        except OperationalError as exc:  # another process created the tables first
            if "already exists" not in str(exc).lower():
                raise
            Base.metadata.create_all(self.engine)
        self._migrate()
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def _s(self) -> Session:
        return self._session()

    def _migrate(self) -> None:
        """Add columns that newer versions introduced to older `documents`/`chunks` tables."""
        for table, added in (("documents", _ADDED_DOCUMENT_COLUMNS),
                             ("chunks", _ADDED_CHUNK_COLUMNS)):
            existing = {c["name"] for c in inspect(self.engine).get_columns(table)}
            for name, ddl in added.items():
                if name in existing:
                    continue
                # Another process (say the API server and a CLI command started together) may
                # add the same column between our check and the ALTER. SQLite then reports a
                # duplicate column, which means the migration is done, not failed.
                try:
                    with self.engine.begin() as conn:
                        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
                except OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise

    # documents -----------------------------------------------------------
    def has_hash(self, file_hash: str) -> bool:
        with self._s() as s:
            q = select(DocumentRow.id).where(DocumentRow.file_hash == file_hash)
            return s.scalar(q) is not None

    def add_document(self, doc: DocumentInfo, chunks: Sequence[Chunk]) -> None:
        with self._s() as s, s.begin():
            s.add(
                DocumentRow(
                    id=doc.id,
                    title=doc.title,
                    file_hash=doc.file_hash,
                    path=doc.path,
                    year=doc.year,
                    tags=json.dumps(doc.tags),
                    status=doc.status,
                    num_pages=doc.num_pages,
                    authors=json.dumps(doc.authors),
                    venue=doc.venue,
                    doi=doc.doi,
                    bibtex_key=doc.bibtex_key,
                )
            )
            start = (s.scalar(select(func.max(ChunkRow.seq))) or 0) + 1
            s.add_all(self._chunk_rows(chunks, start))

    def list_documents(self) -> list[DocumentInfo]:
        with self._s() as s:
            q = select(ChunkRow.doc_id, func.count()).group_by(ChunkRow.doc_id)
            counts: dict[str, int] = {doc_id: n for doc_id, n in s.execute(q).all()}
            rows = s.scalars(select(DocumentRow).order_by(DocumentRow.title)).all()
            return [self._to_doc(r, counts.get(r.id, 0)) for r in rows]

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        with self._s() as s:
            row = s.get(DocumentRow, doc_id)
            if row is None:
                return None
            n = s.scalar(select(func.count()).where(ChunkRow.doc_id == doc_id)) or 0
            return self._to_doc(row, n)

    def update_document(
        self,
        doc_id: str,
        *,
        title: str | None = None,
        year: int | None = None,
        tags: list[str] | None = None,
        authors: list[str] | None = None,
        venue: str | None = None,
        doi: str | None = None,
        bibtex_key: str | None = None,
        status: DocStatus | None = None,
    ) -> DocumentInfo | None:
        """Set the given fields; `None` leaves a field unchanged."""
        with self._s() as s, s.begin():
            row = s.get(DocumentRow, doc_id)
            if row is None:
                return None
            if title is not None:
                row.title = title
            if year is not None:
                row.year = year
            if tags is not None:
                row.tags = json.dumps(tags)
            if authors is not None:
                row.authors = json.dumps(authors)
            if venue is not None:
                row.venue = venue
            if doi is not None:
                row.doi = doi
            if bibtex_key is not None:
                row.bibtex_key = bibtex_key
            if status is not None:
                row.status = status
        return self.get_document(doc_id)

    def delete_document(self, doc_id: str) -> list[str]:
        """Delete a document and its chunks; returns the removed chunk IDs."""
        with self._s() as s, s.begin():
            ids = list(s.scalars(select(ChunkRow.id).where(ChunkRow.doc_id == doc_id)))
            s.execute(delete(ChunkRow).where(ChunkRow.doc_id == doc_id))
            s.execute(delete(DocumentRow).where(DocumentRow.id == doc_id))
            return ids

    def replace_chunks(self, doc_id: str, chunks: Sequence[Chunk]) -> list[str]:
        """Swap a document's chunks (re-chunking, FR-12); returns the removed chunk IDs."""
        with self._s() as s, s.begin():
            ids = list(s.scalars(select(ChunkRow.id).where(ChunkRow.doc_id == doc_id)))
            s.execute(delete(ChunkRow).where(ChunkRow.doc_id == doc_id))
            s.flush()
            start = (s.scalar(select(func.max(ChunkRow.seq))) or 0) + 1
            s.add_all(self._chunk_rows(chunks, start))
            return ids

    @staticmethod
    def _chunk_rows(chunks: Sequence[Chunk], start: int) -> list[ChunkRow]:
        return [
            ChunkRow(
                id=c.id,
                doc_id=c.doc_id,
                page=c.page,
                section=c.section,
                text=c.text,
                char_start=c.char_start,
                char_end=c.char_end,
                seq=start + offset,
                ocr=c.ocr,
            )
            for offset, c in enumerate(chunks)
        ]

    @staticmethod
    def _to_doc(row: DocumentRow, num_chunks: int) -> DocumentInfo:
        status: DocStatus = row.status  # type: ignore[assignment]
        return DocumentInfo(
            id=row.id,
            title=row.title,
            file_hash=row.file_hash,
            path=row.path,
            year=row.year,
            tags=json.loads(row.tags or "[]"),
            status=status,
            num_pages=row.num_pages,
            num_chunks=num_chunks,
            authors=json.loads(row.authors or "[]"),
            venue=row.venue,
            doi=row.doi,
            bibtex_key=row.bibtex_key,
        )

    # chunks --------------------------------------------------------------
    def all_chunks(self) -> list[Chunk]:
        with self._s() as s:
            return [_to_chunk(r) for r in s.scalars(select(ChunkRow).order_by(ChunkRow.seq))]

    def chunks_for(self, doc_id: str) -> list[Chunk]:
        with self._s() as s:
            q = select(ChunkRow).where(ChunkRow.doc_id == doc_id).order_by(ChunkRow.seq)
            return [_to_chunk(r) for r in s.scalars(q)]

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, Chunk]:
        ids = list(chunk_ids)
        if not ids:
            return {}
        with self._s() as s:
            rows = s.scalars(select(ChunkRow).where(ChunkRow.id.in_(ids)))
            return {r.id: _to_chunk(r) for r in rows}
