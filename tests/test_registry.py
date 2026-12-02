from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import OperationalError

from scholarrag.storage import registry as reg_mod
from scholarrag.storage.registry import Base, Registry


def _columns(db: Path, table: str) -> list[str]:
    con = sqlite3.connect(db)
    try:
        return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    finally:
        con.close()


def _old_schema_db(tmp_path: Path) -> Path:
    db = tmp_path / "old.db"
    Registry(db).engine.dispose()
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE documents DROP COLUMN venue")
    con.commit()
    con.close()
    assert "venue" not in _columns(db, "documents")
    return db


class _StaleInspector:
    """Inspector wrapper that hides `hidden` columns of `table` (a stale view of the schema)."""

    def __init__(self, real: Any, table: str, hidden: str) -> None:
        self._real = real
        self._table = table
        self._hidden = hidden

    def get_columns(self, table: str) -> list[dict[str, Any]]:
        cols: list[dict[str, Any]] = self._real.get_columns(table)
        if table == self._table:
            return [c for c in cols if c["name"] != self._hidden]
        return cols


@pytest.mark.parametrize(
    ("table", "column"),
    [("documents", "venue"), ("chunks", "ocr")],
)
def test_registry_migrate_ignores_duplicate_column_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    column: str,
) -> None:
    db = tmp_path / "race.db"
    Registry(db).engine.dispose()
    assert column in _columns(db, table)  # column really exists already

    monkeypatch.setattr(
        reg_mod, "inspect", lambda eng: _StaleInspector(sa_inspect(eng), table, column)
    )
    reg = Registry(db)  # stale inspect says missing -> ALTER -> duplicate column, swallowed
    assert _columns(db, table).count(column) == 1
    assert reg.all_chunks() == []
    assert reg.list_documents() == []


def test_registry_migrate_adds_column_after_swallowed_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _old_schema_db(tmp_path)
    # Another process re-adds the column after our (real) inspect would have seen it missing.
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE documents ADD COLUMN venue TEXT")
    con.commit()
    con.close()
    monkeypatch.setattr(
        reg_mod, "inspect", lambda eng: _StaleInspector(sa_inspect(eng), "documents", "venue")
    )
    reg = Registry(db)
    assert reg.list_documents() == []
    assert _columns(db, "documents").count("venue") == 1


def test_registry_migrate_reraises_other_operational_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "bad.db"
    Registry(db).engine.dispose()
    monkeypatch.setitem(reg_mod._ADDED_DOCUMENT_COLUMNS, "bogus_col", "NOT A TYPE (")
    with pytest.raises(OperationalError) as info:
        Registry(db)
    assert "duplicate column" not in str(info.value).lower()
    assert "bogus_col" not in _columns(db, "documents")


def test_registry_concurrent_migration_of_old_schema_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _old_schema_db(tmp_path)
    barrier = threading.Barrier(2, timeout=10)

    def racing_inspect(eng: Any) -> _StaleInspector:
        insp = _StaleInspector(sa_inspect(eng), "unused", "unused")
        real_get = insp._real.get_columns

        def get_columns(table: str) -> list[dict[str, Any]]:
            cols: list[dict[str, Any]] = real_get(table)
            if table == "documents":
                barrier.wait()  # both threads have inspected before either ALTERs
            return cols

        insp._real.get_columns = get_columns
        return insp

    monkeypatch.setattr(reg_mod, "inspect", racing_inspect)
    results: list[Registry] = []
    errors: list[BaseException] = []

    def open_registry() -> None:
        try:
            results.append(Registry(db))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=open_registry) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert errors == []
    assert len(results) == 2
    assert _columns(db, "documents").count("venue") == 1


def test_registry_create_all_retries_once_on_already_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Base.metadata.create_all
    calls: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OperationalError(
                "CREATE TABLE documents", {}, Exception("table documents already exists")
            )
        real(*args, **kwargs)

    monkeypatch.setattr(Base.metadata, "create_all", flaky)
    reg = Registry(tmp_path / "r.db")
    assert len(calls) == 2
    assert reg.list_documents() == []


def test_registry_create_all_other_operational_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def broken(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        raise OperationalError("CREATE TABLE documents", {}, Exception("disk I/O error"))

    monkeypatch.setattr(Base.metadata, "create_all", broken)
    with pytest.raises(OperationalError, match="disk I/O error"):
        Registry(tmp_path / "r.db")
    assert len(calls) == 1


def test_registry_create_all_already_exists_twice_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def always(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        raise OperationalError(
                "CREATE TABLE documents", {}, Exception("table documents already exists")
            )

    monkeypatch.setattr(Base.metadata, "create_all", always)
    with pytest.raises(OperationalError, match="already exists"):
        Registry(tmp_path / "r.db")
    assert len(calls) == 2
