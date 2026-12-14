"""DuckDB bulk ingest inserts buffered rows as one ``INSERT … SELECT unnest(…)`` per chunk.

The stored tables must be identical to the ``executemany`` form row by row, across every
column type the schema uses; binary tables and large-text chunks stay on ``executemany``;
constraint, overflow and bind-processor errors keep their SQLAlchemy classes.
"""

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Any, ClassVar

import pytest
import sqlalchemy
from httk.core.register import register_entry_family, register_entry_record
from httk.core.storage import IdentitySkip, Inline, Large, StorageInfo

from httk.store.backend.sql import Backend, SqlStore, bulk, bulk_parallel
from httk.store.backend.sql.layout import METADATA_TABLE_NAME
from httk.store.backend.sql.mapping import STORE_TIMESTAMP_COLUMN

pytest.importorskip("duckdb_engine")


@dataclass(frozen=True)
class Item:
    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="unnest_item", dedup="none")

    tag: str
    value: float | None
    flag: bool | None


@dataclass(frozen=True)
class Sample:
    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="unnest_sample", identity_name="unnest.sample")

    name: str
    count: int
    ratio: Fraction | None
    weight: float
    measured: Annotated[float | None, IdentitySkip()]
    active: bool
    note: str | None
    text: Annotated[str, Large()]
    data: Annotated[bytes, Large()]
    items: Annotated[tuple[Item, ...], Inline()]
    numbers: tuple[int, ...]


def _sample(index: int, **changes: Any) -> Sample:
    values: dict[str, Any] = {
        "name": f"sample-{index}-ü∑😀",
        "count": (2**31 - 1) if index % 2 else -(2**31) + index,
        "ratio": None if index % 3 == 0 else Fraction(index, 7),
        "weight": [0.1, -2.5, 5e-324, 1e308, 0.0][index % 5],
        "measured": [None, math.inf, -math.inf, 1 / 3][index % 4],
        "active": index % 2 == 0,
        "note": None if index % 2 else ("" if index % 4 == 0 else f"note é {index}"),
        "text": "" if index % 5 == 0 else ("lárge " * (index * 3000)),
        "data": bytes((index * k) % 256 for k in range(index * 9000)),
        "items": tuple(
            Item(
                tag="" if k == 0 else f"t{k}·{index}",
                value=None if k % 3 == 0 else k / 3,
                flag=[None, True, False][k % 3],
            )
            for k in range(index % 7)
        ),
        "numbers": tuple(range(-(index % 4), index % 6)),
    }
    values.update(changes)
    return Sample(**values)


@dataclass(frozen=True)
class Other:
    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="unnest_other")

    label: str
    raw: bytes


class UnnestFamily:
    type = "unnest-entries"


register_entry_family(name="test-duckdb-unnest", family=f"{__name__}:UnnestFamily")
register_entry_record(name="test-duckdb-unnest-sample", family="test-duckdb-unnest", record=f"{__name__}:Sample")
register_entry_record(name="test-duckdb-unnest-other", family="test-duckdb-unnest", record=f"{__name__}:Other")

SAMPLES = [_sample(index) for index in range(1, 13)]
NAN_SAMPLE = _sample(20, measured=math.nan)
OTHERS = [Other(f"other-{index}", b"" if index == 0 else bytes(range(index)) + b"\x00") for index in range(5)]
_INSERT = re.compile(r'INSERT INTO "?(\w+)"? ')


def _executemany(connection: sqlalchemy.Connection, table: sqlalchemy.Table, rows: Any) -> None:
    connection.execute(sqlalchemy.insert(table), rows)


def _normalized(value: Any) -> Any:
    return "NaN" if isinstance(value, float) and math.isnan(value) else value


def _tables(store: SqlStore) -> dict[str, list[tuple[Any, ...]]]:
    """Every record table's rows ordered by all columns, store timestamps left out."""
    contents: dict[str, list[tuple[Any, ...]]] = {}
    with store._read_connection() as connection:
        names = sqlalchemy.inspect(connection).get_table_names()
        for name in sorted(names):
            if name == METADATA_TABLE_NAME:
                continue
            table = store._metadata.tables[name]
            columns = [column for column in table.columns if column.name != STORE_TIMESTAMP_COLUMN]
            rows = connection.execute(sqlalchemy.select(*columns).order_by(*columns)).all()
            contents[name] = [tuple(_normalized(value) for value in row) for row in rows]
    return contents


def _unnested(statements: list[str]) -> set[str]:
    """The tables the captured statements inserted into through unnest."""
    return {
        match.group(1) for statement in statements if "unnest(CAST(" in statement if (match := _INSERT.match(statement))
    }


def _ingest(monkeypatch: pytest.MonkeyPatch, *, unnest: bool) -> tuple[dict[str, list[tuple[Any, ...]]], set[str]]:
    statements: list[str] = []
    with monkeypatch.context() as patch:
        if not unnest:
            # bulk_parallel imports the helper by name, so both modules are patched.
            patch.setattr(bulk, "_insert_rows", _executemany)
            patch.setattr(bulk_parallel, "_insert_rows", _executemany)
        patch.setattr(bulk, "_UNNEST_CHUNK_ROWS", 3)  # several statements per table and flush
        with Backend.duckdb() as database:
            sqlalchemy.event.listen(database.engine, "before_cursor_execute", lambda *args: statements.append(args[2]))
            store = SqlStore(database, entry_records={UnnestFamily: (Sample, Other)})
            store.save(SAMPLES[0])  # pre-existing rows: the chunk's dedup goes through a stage table
            with store.bulk_ingest(
                workers=1, finalize="parity", verify_metadata=False, track_sids=False, chunk_size=4
            ) as ingest:
                for record in [*SAMPLES, NAN_SAMPLE, SAMPLES[0], *OTHERS, SAMPLES[3]]:
                    ingest.save(record)
            contents = _tables(store)
    return contents, _unnested(statements)


def test_unnest_insert_matches_executemany(monkeypatch: pytest.MonkeyPatch) -> None:
    expected, none = _ingest(monkeypatch, unnest=False)
    found, unnested = _ingest(monkeypatch, unnest=True)
    assert not none
    dispatch = next(name for name in found if "dispatch" in name)
    assert {"unnest_sample", "unnest_sample_items", "unnest_sample_numbers", dispatch} <= unnested
    # Every table with a BYTEA column (the Large() chunks, Other.raw) stays on executemany.
    assert {"unnest_other", "unnest_sample_text", "unnest_sample_data"} & unnested == set()
    assert {"unnest_other", "unnest_sample_text", "unnest_sample_data"} <= found.keys()
    assert len(found[dispatch]) == len(SAMPLES) + 1 + len(OTHERS)
    assert found.keys() == expected.keys()
    for name, rows in expected.items():
        assert found[name] == rows, name
    assert not any(name.startswith("bulkstage_") for name in found)  # stage tables are dropped
    samples = expected["unnest_sample"]
    assert len(samples) == len(SAMPLES) + 1
    assert any(value == "NaN" for row in samples for value in row)  # the NaN chunk kept NaN via executemany
    assert len(expected["unnest_sample_items"]) == sum(len(sample.items) for sample in SAMPLES + [NAN_SAMPLE])


def test_insert_rows_errors_keep_their_classes() -> None:
    metadata = sqlalchemy.MetaData()
    table = sqlalchemy.Table(
        "unnest_errors",
        metadata,
        sqlalchemy.Column("key", sqlalchemy.Text, primary_key=True),
        sqlalchemy.Column("count", sqlalchemy.Integer),
        sqlalchemy.Column("flag", sqlalchemy.Boolean),
    )
    with Backend.duckdb() as database, database.engine.connect() as connection:
        metadata.create_all(connection)
        connection.commit()
        with pytest.raises(sqlalchemy.exc.IntegrityError), connection.begin():
            bulk._insert_rows(connection, table, [{"key": "a", "count": 1}, {"key": "a", "count": 2}])
        with pytest.raises(sqlalchemy.exc.DataError), connection.begin():
            bulk._insert_rows(connection, table, [{"key": "b", "count": 2**40}])
        # Rows with differing keys fall back to executemany semantics (a missing key is an error there).
        with pytest.raises(sqlalchemy.exc.StatementError), connection.begin():
            bulk._insert_rows(connection, table, [{"key": "c", "count": 1}, {"key": "d"}])
        # A bind processor's rejection is wrapped as executemany wraps it.
        with (
            pytest.raises(
                sqlalchemy.exc.StatementError, match=r"\(builtins.ValueError\) Value 2 is not None, True, or False"
            ),
            connection.begin(),
        ):
            bulk._insert_rows(connection, table, [{"key": "g", "flag": 2}])
        with connection.begin():
            bulk._insert_rows(connection, table, [{"key": "e"}, {"key": "f"}])
            assert connection.execute(sqlalchemy.select(table).order_by(table.c.key)).all() == [
                ("e", None, None),
                ("f", None, None),
            ]


def test_insert_rows_falls_back_for_blobs_and_large_text() -> None:
    metadata = sqlalchemy.MetaData()
    blobs = sqlalchemy.Table(
        "unnest_blobs",
        metadata,
        sqlalchemy.Column("k", sqlalchemy.Integer),
        sqlalchemy.Column("v", sqlalchemy.LargeBinary),
    )
    texts = sqlalchemy.Table(
        "unnest_texts", metadata, sqlalchemy.Column("k", sqlalchemy.Integer), sqlalchemy.Column("v", sqlalchemy.Text)
    )
    statements: list[str] = []
    with Backend.duckdb() as database, database.engine.connect() as connection:
        sqlalchemy.event.listen(database.engine, "before_cursor_execute", lambda *args: statements.append(args[2]))
        metadata.create_all(connection)
        connection.commit()
        with connection.begin():
            bulk._insert_rows(connection, blobs, [{"k": 1, "v": b"x"}, {"k": 2, "v": None}])
            assert _unnested(statements) == set()
            bulk._insert_rows(connection, texts, [{"k": 1, "v": "x" * 9000}, {"k": 2, "v": "y"}])  # > 4 KiB per row
            assert _unnested(statements) == set()
            bulk._insert_rows(connection, texts, [{"k": 3, "v": "x" * 4000}, {"k": 4, "v": "y"}])
            assert _unnested(statements) == {"unnest_texts"}
            assert connection.execute(sqlalchemy.select(sqlalchemy.func.count()).select_from(texts)).scalar() == 4
            assert connection.execute(sqlalchemy.select(blobs.c.v).order_by(blobs.c.k)).scalars().all() == [b"x", None]
