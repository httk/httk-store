"""``Large()`` str/bytes fields: zlib-compressed, chunked child rows of at most 64 KiB each.

Round trips through save and bulk ingest, chunk bounds, identity, fingerprint, schema
refusals, query refusals, revision/rollback/fsck cleanup, and the MongoDB refusal.
"""

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar

import pytest
import sqlalchemy
from clickhouse_read_support import CLICKHOUSE_PARAM, bulk_store
from httk.core.storage import (
    IdentitySkip,
    IdentitySkipWhenNone,
    Indexed,
    Inline,
    KeepStored,
    Large,
    Related,
    Shape,
    StorageInfo,
    Unique,
    content_id,
    project_storage_record,
)
from postgres_support import POSTGRES_PARAM, postgres_database
from sqlalchemy import event

from httk.store.backend.mongo.documents import encode_record
from httk.store.backend.mongo.mapping import validator_for
from httk.store.backend.schema import SchemaError, resolve_schema
from httk.store.backend.sql import Backend, SqlStore, StoredPropertySqlConfigurationError
from httk.store.backend.sql.rows import _ROW_CHUNK, ExpiredLazyRecordError
from httk.store.backend.sql.stored_properties import _SqlQueryContext
from httk.store.query import UnsupportedQueryError
from httk.store.served_specs import served_specs
from httk.store.storage_layout import _table_fingerprint, classify_schema_upgrade

_CHUNK = 65536


@dataclass(frozen=True)
class Blob:
    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="blob", identity_name="test.large.blob")

    name: str
    text: Annotated[str, Large()]
    data: Annotated[bytes, Large()]
    maybe: Annotated[str | None, Large()] = None


@dataclass(frozen=True)
class PlainBlob:
    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="blob", identity_name="test.large.blob")

    name: str
    text: str
    data: bytes
    maybe: str | None = None


BIG_TEXT = os.urandom(400_000).hex()  # 800 kB of hex: ~400 kB compressed, several chunks
BIG_BYTES = os.urandom(300_000)  # incompressible
RECORDS = [
    Blob("none", "", b"", None),
    Blob("empty", "", b"", ""),
    Blob("small", "héllo", b"\x00\x01", "x"),
    Blob("big", BIG_TEXT, BIG_BYTES, BIG_TEXT),
]


@contextmanager
def _sql_database(backend: str) -> Iterator[Backend]:
    if backend == "postgresql":
        with postgres_database() as postgres:
            yield postgres
        return
    if backend == "duckdb":
        pytest.importorskip("duckdb_engine")
    with Backend.duckdb() if backend == "duckdb" else Backend.sqlite() as local:
        yield local


@pytest.fixture(params=["sqlite", "duckdb", POSTGRES_PARAM])
def database(request) -> Iterator[Backend]:
    with _sql_database(request.param) as database:
        yield database


def _chunks(store: SqlStore, field: str) -> dict[str, list[int]]:
    """Each parent name's chunk sizes of ``field`` in index order."""
    parent = store._table("blob")
    child = store._table(f"blob_{field}")
    with store._read_connection() as connection:
        rows = connection.execute(
            sqlalchemy.select(parent.c["name"], child.c[field])
            .join(parent, parent.c["sid"] == child.c["blob_sid"])
            .order_by(parent.c["name"], child.c[f"{field}_index"])
        ).all()
    found: dict[str, list[int]] = {}
    for name, chunk in rows:
        # ClickHouse returns raw String values as bytes.
        found.setdefault(name.decode() if isinstance(name, bytes) else name, []).append(len(chunk))
    return found


def _check_round_trip(store: SqlStore) -> None:
    search = store.searcher()
    blob = search.variable(Blob)
    rows = sorted((row.blob for row in search.results(blob=blob)), key=lambda record: record.name)
    assert rows == sorted(RECORDS, key=lambda record: record.name)
    by_name = {row.name: row for row in rows}
    assert by_name["none"].maybe is None and by_name["empty"].maybe == ""
    assert type(by_name["big"].data) is bytes and type(by_name["big"].text) is str
    for field in ("text", "data", "maybe"):
        chunks = _chunks(store, field)
        assert all(size <= _CHUNK for sizes in chunks.values() for size in sizes)
        assert len(chunks["big"]) > 1
        assert len(chunks["small"]) == 1 and len(chunks["empty"]) == 1
    assert "none" not in _chunks(store, "maybe")


@pytest.mark.parametrize(
    "options",
    [None, {"finalize": "parity"}, {"finalize": "deferred"}, {"workers": 2}],
    ids=["save", "bulk-parity", "bulk-deferred", "bulk-parallel"],
)
def test_round_trip(database: Backend, options: dict[str, Any] | None) -> None:
    store = SqlStore(database, entry_records={})
    if options is None:
        sids = [store.save(record) for record in RECORDS]
        assert store.fetch_many(Blob, sids, eager=True) == RECORDS
        assert store.fetch_many(Blob, sids) == RECORDS
        assert store.save(RECORDS[-1]) == sids[-1]  # content-id dedup writes no second set of chunks
    else:
        with store.bulk_ingest(chunk_size=2, **options) as ingest:
            for record in RECORDS + RECORDS[:2]:
                ingest.save(record)
    _check_round_trip(store)


@pytest.mark.parametrize("backend", [CLICKHOUSE_PARAM])
def test_clickhouse_bulk_round_trip(backend: str) -> None:
    with bulk_store(RECORDS) as store:
        _check_round_trip(store)


@pytest.mark.parametrize("backend", ["sqlite", "duckdb"])
@pytest.mark.parametrize("options", [None, {"finalize": "parity"}], ids=["save", "bulk"])
def test_none_for_required_large_field_is_refused(backend: str, options: dict[str, Any] | None) -> None:
    with _sql_database(backend) as database:
        store = SqlStore(database, entry_records={})
        store.save(RECORDS[2])  # the tables exist, holding one record
        bad = Blob("bad", None, b"")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"Blob\.text cannot be None"):
            if options is None:
                store.save(bad)
            else:
                with store.bulk_ingest(**options) as ingest:
                    ingest.save(RECORDS[3])
                    ingest.save(bad)
        for name in ("blob", "blob_text", "blob_data", "blob_maybe"):
            table = store._table(name)
            with store._read_connection() as connection:
                count = connection.execute(sqlalchemy.select(sqlalchemy.func.count()).select_from(table)).scalar_one()
            assert count == 1, name


def test_content_id_ignores_marker() -> None:
    for record in RECORDS:
        plain = PlainBlob(record.name, record.text, record.data, record.maybe)
        assert content_id(record) == content_id(plain)


def test_fingerprint_and_reopen_refusal() -> None:
    plain = _table_fingerprint(resolve_schema(PlainBlob))
    large = _table_fingerprint(resolve_schema(Blob))
    assert large["fields"]["text"]["child"]["large"] == "zlib"
    assert plain["fields"]["text"]["child"] is None

    def document(table: dict[str, Any]) -> str:
        return json.dumps({"entry_id_tables": [], "tables": {"blob": table}}, sort_keys=True)

    reason = classify_schema_upgrade(document(plain), document(large))
    assert isinstance(reason, str) and "changed field" in reason
    assert classify_schema_upgrade(document(large), document(plain)) is not None


def _refused(annotation: Any, *, dedup: str = "content_id") -> None:
    namespace: dict[str, Any] = {
        "__annotations__": {"field": annotation},
        "__httk_storage__": StorageInfo(dedup=dedup),  # type: ignore[arg-type]
    }
    cls = dataclass(frozen=True)(type("Refused", (), namespace))
    with pytest.raises(SchemaError):
        resolve_schema(cls)


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[int, Large()],
        Annotated[list[str], Large()],
        Annotated[str, Large(), Indexed()],
        Annotated[str, Large(), Unique()],
        Annotated[str | None, Large(), IdentitySkip(), KeepStored()],
        Annotated[str, Large(), Shape(0, 1)],
        Annotated[str, Large(), Inline()],
        Annotated[str, Large(), IdentitySkip()],
        Annotated[str | None, Large(), IdentitySkipWhenNone()],
        Annotated[str, Large(), Related()],
    ],
)
def test_schema_refusals(annotation: Any) -> None:
    _refused(annotation)


def test_by_value_class_refused() -> None:
    _refused(Annotated[str, Large()], dedup="by_value")


def test_query_refusals() -> None:
    with Backend.sqlite() as database:
        store = SqlStore(database, entry_records={})
        store.save(RECORDS[2])
        search = store.searcher()
        blob = search.variable(Blob)
        with pytest.raises(UnsupportedQueryError, match=r"Blob\.text is stored Large\(\)"):
            search.add(blob.text == "x")
        with pytest.raises(UnsupportedQueryError, match=r"fetching the record"):
            search.results(data=blob.data)

        def evaluate(build: Any) -> None:
            search = store.searcher()
            blob = search.variable(Blob)
            search.add(build(_SqlQueryContext(search, blob)))

        with pytest.raises(StoredPropertySqlConfigurationError, match=r"stored Large\(\)"):
            evaluate(lambda ctx: ctx.equal(ctx.field("text"), ctx.constant("x")))
        with pytest.raises(StoredPropertySqlConfigurationError, match=r"stored Large\(\)"):
            evaluate(lambda ctx: ctx.count(ctx.scope("maybe")))
    assert [name for name, _spec, _type in served_specs(resolve_schema(Blob), "_test_")] == ["_test_custom_name"]


def test_revisions_rollback_and_fsck_leave_no_orphan_chunks() -> None:
    with Backend.sqlite() as database:
        store = SqlStore(database, entry_records={})
        first_sid = store.save(Blob("r", "one", b"1"))
        second = store.fetch(Blob, store.replace(store.fetch(Blob, first_sid), Blob("r", "two", b"2", "m")))
        assert store.fetch(Blob, first_sid).text == "one" and second.text == "two"
        assert [revision.text for revision in store.history(second)] == ["one", "two"]
        assert sum(len(sizes) for sizes in _chunks(store, "text").values()) == 2

        with pytest.raises(RuntimeError, match="abort"), store.transaction():
            store.save(Blob("rolled back", BIG_TEXT, BIG_BYTES))
            raise RuntimeError("abort")
        assert sum(len(sizes) for sizes in _chunks(store, "text").values()) == 2

        with store._database.engine.begin() as connection:
            connection.execute(
                sqlalchemy.delete(store._table("blob")).where(store._table("blob").c["sid"] == first_sid)
            )
        report = store.fsck(known_types=(Blob,))
        assert report.tables["blob_text"].deleted == 1 and report.tables["blob_data"].deleted == 1
        child = store._table("blob_text")
        with store._read_connection() as connection:
            assert connection.execute(sqlalchemy.select(sqlalchemy.func.count()).select_from(child)).scalar_one() == 1


def test_mongo_validator_types_large_fields_as_bindata() -> None:
    validator = validator_for(resolve_schema(Blob))["$jsonSchema"]["properties"]["f"]
    assert validator["properties"]["text"] == {"bsonType": "binData"}
    assert validator["properties"]["maybe"] == {"bsonType": "binData"}
    assert "maybe" not in validator["required"] and "text" in validator["required"]


COMPRESSIBLE = Blob("compressible", "loop_\n_atom_site_label\n" * 120_000, b"\0" * 2_000_000, "y" * 1_000_000)


@pytest.mark.parametrize("eager", [False, True])
def test_mongo_round_trip_and_refusals(mongo_test_database: Any, eager: bool) -> None:
    from httk.store.backend.mongo import MongoStore, RecordTooLargeError
    from httk.store.backend.mongo.stored_properties import MongoStoredPropertyConfigurationError, _MongoQueryContext

    store = MongoStore(mongo_test_database, entry_records={})
    records = [*RECORDS, COMPRESSIBLE]
    sids = [store.save(record) for record in records]
    assert store.fetch_many(Blob, sids, eager=eager) == records
    assert store.save(RECORDS[-1]) == sids[-2]
    collection = mongo_test_database.database["blob"]
    big = collection.find_one({"_id": sids[-1]})["f"]
    assert type(big["text"]) is bytes and len(big["text"]) < len(COMPRESSIBLE.text) // 50  # one compressed value
    assert "maybe" not in collection.find_one({"_id": sids[0]})["f"]  # None is an absent key

    search = store.searcher()
    blob = search.variable(Blob)
    with pytest.raises(UnsupportedQueryError, match=r"Blob\.text is stored Large\(\)"):
        search.add(blob.text == "x")
    with pytest.raises(UnsupportedQueryError, match=r"fetching the record"):
        search.results(data=blob.data)
    ctx = _MongoQueryContext(Blob, store)
    with pytest.raises(MongoStoredPropertyConfigurationError, match=r"stored Large\(\)"):
        ctx.field("text")
    with pytest.raises(MongoStoredPropertyConfigurationError, match=r"stored Large\(\)"):
        ctx.scope("maybe")

    store._max_bson_size = 64 * 1024  # incompressible: BIG_BYTES stays ~300 kB compressed
    with pytest.raises(RecordTooLargeError, match="Blob"):
        store.save(Blob("too large", "", BIG_BYTES))


def test_required_none_refused_by_parallel_bulk_and_mongo_encoder() -> None:
    bad = Blob("bad", None, b"")  # type: ignore[arg-type]
    with Backend.sqlite() as database:
        store = SqlStore(database, entry_records={})
        with pytest.raises(ValueError, match=r"Blob\.text cannot be None"), store.bulk_ingest(workers=2) as ingest:
            ingest.save(RECORDS[2])
            ingest.save(bad)
        assert "blob" not in sqlalchemy.inspect(store._database.engine).get_table_names()
    with pytest.raises(ValueError, match=r"Blob\.text cannot be None"):
        encode_record(resolve_schema(Blob), project_storage_record(Blob, bad), bad, Blob, lambda *_: 0)


def _lazy_store(database: Backend) -> tuple[SqlStore, list[int]]:
    store = SqlStore(database, entry_records={})
    sids = [store.save(RECORDS[2]), store.save(RECORDS[3])]
    store._clear_identity_caches()
    return store, sids


def test_chunks_are_reassembled_in_index_order_and_read_per_record() -> None:
    with Backend.sqlite() as database:
        store, sids = _lazy_store(database)
        child = store._table("blob_data")
        with store._database.engine.begin() as connection:
            rows = connection.execute(sqlalchemy.select(child).where(child.c["blob_sid"] == sids[1])).mappings().all()
            assert len(rows) > 1
            connection.execute(sqlalchemy.delete(child).where(child.c["blob_sid"] == sids[1]))
            connection.execute(
                sqlalchemy.insert(child), [dict(row) for row in reversed(rows)]
            )  # reversed physical order
        statements: list[str] = []

        def capture(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
            statements.append(statement)

        rows_ = store.fetch_many(Blob, sids)
        event.listen(store._database.engine, "before_cursor_execute", capture)
        try:
            assert rows_[1].data == BIG_BYTES
        finally:
            event.remove(store._database.engine, "before_cursor_execute", capture)
        assert rows_[1].__dict__[_ROW_CHUNK].children == {}  # nothing batch-cached
        chunk_reads = [statement for statement in statements if "FROM blob_data" in statement]
        assert chunk_reads and all(" IN " not in statement for statement in chunk_reads), chunk_reads


def test_large_read_expiry_is_per_row() -> None:
    with Backend.sqlite() as database:
        store, sids = _lazy_store(database)
        rows = store.fetch_many(Blob, sids)
        with pytest.raises(RuntimeError, match="boom"), store.transaction():
            assert rows[0].text == RECORDS[2].text
            raise RuntimeError("boom")
        assert rows[1].text == RECORDS[3].text  # another row of the same batch is unaffected
        with pytest.raises(ExpiredLazyRecordError):
            _ = rows[0].text


def test_missing_chunks_raise_a_clear_error() -> None:
    with Backend.sqlite() as database:
        store, sids = _lazy_store(database)
        child = store._table("blob_text")
        with store._database.engine.begin() as connection:
            connection.execute(sqlalchemy.delete(child).where(child.c["blob_sid"] == sids[0]))
        with pytest.raises(ValueError, match=rf"Blob\.text \(sid {sids[0]}\).*no chunks"):
            _ = store.fetch(Blob, sids[0]).text


def test_fsck_does_not_read_large_chunk_values() -> None:
    with Backend.sqlite() as database:
        store = SqlStore(database, entry_records={})
        store.save(RECORDS[3])
        statements: list[str] = []

        def capture(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
            statements.append(statement)

        event.listen(store._database.engine, "before_cursor_execute", capture)
        try:
            report = store.fsck(known_types=(Blob,))
        finally:
            event.remove(store._database.engine, "before_cursor_execute", capture)
        assert report.violations == ()
        chunk_column = re.compile(r"\bblob_(text|data|maybe)\.(text|data|maybe)\b")
        assert not [statement for statement in statements if chunk_column.search(statement)]
