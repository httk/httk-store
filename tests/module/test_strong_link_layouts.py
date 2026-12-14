"""StrongLink edges in both storage layouts: ``Inline()`` child rows and the link layout.

The built-in edge fields (``Run.inputs``/``artifacts``/``outputs``, every ``product_of``) are
``Inline()``: their child table carries ``label``/``entry_type``/``entry_id``. A user record may
still declare a link-layout StrongLink field (child rows of edge sids into the shared
``core_run_edge`` table). Both layouts must serve, filter, search and bulk-ingest identically;
each test runs once per layout on every backend that supports the operation.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar

import pytest
import sqlalchemy
from clickhouse_read_support import CLICKHOUSE_PARAM, clickhouse_database
from httk.core import RelatedEntry, RunEdge
from httk.core.data_records import RECORDS_DEFINITION_ID
from httk.core.provenance import RUNS_DEFINITION_ID
from httk.core.register import register_entry_family, register_entry_record
from httk.core.storage import IdentitySkip, Indexed, Inline, StorageInfo, StrongLink, Unique
from postgres_support import POSTGRES_PARAM, postgres_database

from httk.store import EntryIdScheme
from httk.store.backend.sql import Backend, SqlStore, StoredEntrySource
from httk.store.backend.sql.stored_federation import StoredEntryFederation


@dataclass(frozen=True)
class LinkRun:
    """A run backing whose edge fields use the link layout (shared ``core_run_edge`` rows)."""

    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="layout_link_run")

    name: str
    inputs: Annotated[tuple[RunEdge, ...], StrongLink("has_input", reverse="is_input", role="input")] = ()
    outputs: Annotated[tuple[RunEdge, ...], StrongLink("has_output", reverse="is_output", role="output")] = ()
    id: Annotated[str | None, IdentitySkip(), Indexed()] = field(default=None, compare=False)
    immutable_id: Annotated[str | None, IdentitySkip(), Unique()] = field(default=None, compare=False)


@dataclass(frozen=True)
class InlineRun:
    """The same run backing with ``Inline()`` edge fields, as the built-in records declare them."""

    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="layout_inline_run")

    name: str
    inputs: Annotated[tuple[RunEdge, ...], StrongLink("has_input", reverse="is_input", role="input"), Inline()] = ()
    outputs: Annotated[tuple[RunEdge, ...], StrongLink("has_output", reverse="is_output", role="output"), Inline()] = ()
    id: Annotated[str | None, IdentitySkip(), Indexed()] = field(default=None, compare=False)
    immutable_id: Annotated[str | None, IdentitySkip(), Unique()] = field(default=None, compare=False)


@dataclass(frozen=True)
class RecordRow:
    """A minimal ``records`` backing the edges point at (wire type ``_httk_records``)."""

    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(storage_name="layout_record")

    name: str
    id: Annotated[str | None, IdentitySkip(), Indexed()] = field(default=None, compare=False)
    immutable_id: Annotated[str | None, IdentitySkip(), Unique()] = field(default=None, compare=False)


class LinkRunFamily:
    type = "runs"
    definition_id = RUNS_DEFINITION_ID


class InlineRunFamily:
    type = "runs"
    definition_id = RUNS_DEFINITION_ID


class RecordFamily:
    type = "records"
    definition_id = RECORDS_DEFINITION_ID


for _name, _family, _record, _definition in (
    ("layout-link-runs", "LinkRunFamily", "LinkRun", RUNS_DEFINITION_ID),
    ("layout-inline-runs", "InlineRunFamily", "InlineRun", RUNS_DEFINITION_ID),
    ("layout-records", "RecordFamily", "RecordRow", RECORDS_DEFINITION_ID),
):
    register_entry_family(name=_name, family=f"{__name__}:{_family}", definition_id=_definition)
    register_entry_record(name=f"{_name}-rec", family=_name, record=f"{__name__}:{_record}")

FAMILIES = {LinkRun: LinkRunFamily, InlineRun: InlineRunFamily}
LAYOUTS = pytest.mark.parametrize("run_cls", [LinkRun, InlineRun], ids=["link", "inline"])


def _entry_records(run_cls: type) -> dict[type, type]:
    return {FAMILIES[run_cls]: run_cls, RecordFamily: RecordRow}


def _save(store: Any, record: Any) -> str:
    return store.fetch(type(record), store.save(record), eager=True).id


def _populate(store: Any, run_cls: Any) -> tuple[str, str, str, str]:
    r1 = _save(store, RecordRow("r1"))
    r2 = _save(store, RecordRow("r2"))
    run = _save(
        store,
        run_cls(
            "a",
            inputs=(RunEdge("in", "records", r1),),
            outputs=(RunEdge("out-1", "records", r1), RunEdge("out-2", "records", r2)),
        ),
    )
    other = _save(store, run_cls("b", inputs=(RunEdge("in", "records", r2),)))
    return r1, r2, run, other


def _expected(r1: str, r2: str, run: str, other: str) -> dict[str, list[RelatedEntry]]:
    def entry(entry_type: str, entry_id: str, role: str, label: str, key: str) -> RelatedEntry:
        return RelatedEntry(entry_type, entry_id, role=role, label=label, relationship=key)

    return {
        run: [
            entry("_httk_records", r1, "input", "in", "_httk_has_input"),
            entry("_httk_records", r1, "output", "out-1", "_httk_has_output"),
            entry("_httk_records", r2, "output", "out-2", "_httk_has_output"),
        ],
        other: [entry("_httk_records", r2, "input", "in", "_httk_has_input")],
        r1: [
            entry("_httk_runs", run, "input", "in", "_httk_is_input"),
            entry("_httk_runs", run, "output", "out-1", "_httk_is_output"),
        ],
        r2: [
            entry("_httk_runs", run, "output", "out-2", "_httk_is_output"),
            entry("_httk_runs", other, "input", "in", "_httk_is_input"),
        ],
    }


def _sorted(entries: Any) -> list[RelatedEntry]:
    return sorted(entries, key=lambda e: (e.relationship, e.entry_type, e.id, e.label))


def _provider_relationships(store: Any, run_cls: type) -> dict[str, list[RelatedEntry]]:
    if isinstance(store, SqlStore):
        from httk.store.backend.sql.entry_provider import StoreEntryProvider
    else:
        from httk.store.backend.mongo import StoreEntryProvider
    provider = StoreEntryProvider(store, {"_httk_runs": run_cls, "_httk_records": RecordRow})
    served: dict[str, list[RelatedEntry]] = {}
    for entry_type in ("_httk_runs", "_httk_records"):
        for source, entries in provider.relationships(entry_type).items():
            served[source] = _sorted(entries)
    return served


def _federation(store: SqlStore, family: type) -> StoredEntryFederation:
    return StoredEntryFederation((StoredEntrySource(store, family, "src"),))


def _federation_relationships(store: SqlStore, run_cls: type) -> dict[str, list[RelatedEntry]]:
    served: dict[str, list[RelatedEntry]] = {}
    for family in (FAMILIES[run_cls], RecordFamily):
        page = _federation(store, family).query()
        for row, relationships in zip(page.rows, page.relationships, strict=True):
            entries = [entry for block in dict(relationships).values() for entry in block]
            if entries:
                served[row["id"]] = _sorted(entries)
    return served


def _ids(store: SqlStore, family: type, filter_string: str) -> list[str]:
    return sorted(row["id"] for row in _federation(store, family).query(filter_string).rows)


@LAYOUTS
def test_served_relationships_agree(store_factory: Any, run_cls: type) -> None:
    store = store_factory(entry_records=_entry_records(run_cls), entry_ids=EntryIdScheme("httk.test", "1"))
    ids = _populate(store, run_cls)
    expected = {key: _sorted(value) for key, value in _expected(*ids).items()}
    assert _provider_relationships(store, run_cls) == expected
    if isinstance(store, SqlStore):
        assert _federation_relationships(store, run_cls) == expected


@LAYOUTS
def test_relationship_filters_agree(store_factory: Any, run_cls: type) -> None:
    store = store_factory(entry_records=_entry_records(run_cls), entry_ids=EntryIdScheme("httk.test", "1"))
    if not isinstance(store, SqlStore):
        pytest.skip("relationship filtering runs through the SQL federation")
    r1, r2, run, other = _populate(store, run_cls)
    runs = FAMILIES[run_cls]
    assert _ids(store, runs, f'_httk_relationships._httk_has_input.id HAS "{r1}"') == [run]
    assert _ids(store, runs, f'_httk_relationships._httk_has_output.id HAS ALL "{r1}","{r2}"') == [run]
    assert _ids(store, runs, f'_httk_relationships._httk_has_output.id HAS ONLY "{r2}"') == [other]  # vacuous
    assert _ids(store, RecordFamily, f'_httk_relationships._httk_is_output.id HAS "{run}"') == sorted([r1, r2])
    assert _ids(store, RecordFamily, f'_httk_relationships._httk_is_input.id HAS ANY "{other}"') == [r2]
    assert _ids(store, RecordFamily, f'_httk_relationships._httk_is_input.id HAS ONLY "{run}"') == [r1]


@LAYOUTS
def test_strong_link_search_agrees(store_factory: Any, run_cls: Any) -> None:
    store = store_factory(entry_records=_entry_records(run_cls), entry_ids=EntryIdScheme("httk.test", "1"))
    if not isinstance(store, SqlStore):
        pytest.skip("strong-link search is SQL-only")
    _populate(store, run_cls)

    def pairs(build: Any) -> list[tuple[str, str]]:
        search = store.searcher()
        run, record = search.variable(run_cls), search.variable(RecordRow)
        search.add(build(run, record))
        return sorted((row.run.name, row.record.name) for row in search.results(run=run, record=record))

    assert pairs(lambda run, record: run.links.has_output == record) == [("a", "r1"), ("a", "r2")]
    assert pairs(lambda run, record: record.links.is_input == run) == [("a", "r1"), ("b", "r2")]

    def labelled(run: Any, record: Any) -> Any:
        output = run.links.has_output  # one strong-link object: both conditions on the same edge
        return (output == record) & (output.label == "out-2")

    assert pairs(labelled) == [("a", "r2")]


@LAYOUTS
def test_physical_edge_tables(store_factory: Any, run_cls: Any) -> None:
    store = store_factory(entry_records=_entry_records(run_cls), entry_ids=EntryIdScheme("httk.test", "1"))
    if not isinstance(store, SqlStore):
        pytest.skip("SQL table layout")
    _populate(store, run_cls)
    child = store._table(f"{run_cls.__httk_storage__.storage_name}_inputs")
    indexed = {tuple(column.name for column in index.columns) for index in child.indexes}
    names = set(sqlalchemy.inspect(store._database.engine).get_table_names())
    if run_cls is InlineRun:
        assert [column.name for column in child.c][2:] == ["label", "entry_type", "entry_id"]
        assert ("entry_id", "entry_type") in indexed
        assert "core_run_edge" not in names
    else:
        assert [column.name for column in child.c][2:] == ["inputs_sid"]
        assert ("inputs_sid",) in indexed
        assert "core_run_edge" in names
    if store._database.engine.dialect.name != "duckdb":  # DuckDB does not reflect indexes
        reflected = {index["name"] for index in sqlalchemy.inspect(store._database.engine).get_indexes(child.name)}
        assert {index.name for index in child.indexes} <= reflected


@contextmanager
def _bulk_database(param: str) -> Iterator[Any]:
    if param == "clickhousedb":
        context: Any = clickhouse_database()
    elif param == "postgresql":
        context = postgres_database()
    elif param == "duckdb":
        pytest.importorskip("duckdb_engine")
        context = Backend.duckdb()
    else:
        context = Backend.sqlite()
    with context as database:
        yield database


BULK_RUNS = (
    (
        "a",
        (RunEdge("in", "records", "ext-1"),),
        (RunEdge("out-1", "records", "ext-1"), RunEdge("out-2", "records", "ext-2")),
    ),
    ("b", (RunEdge("in", "records", "ext-2"),), ()),
    ("c", (), ()),
)


@LAYOUTS
@pytest.mark.parametrize(
    ("param", "options"),
    [
        ("sqlite", {"finalize": "parity"}),
        ("sqlite", {"workers": 2}),
        ("duckdb", {"finalize": "parity"}),
        ("duckdb", {"workers": 2}),
        pytest.param("postgresql", {"finalize": "parity"}, marks=POSTGRES_PARAM.marks),
        pytest.param("postgresql", {"workers": 2}, marks=POSTGRES_PARAM.marks),
        pytest.param("clickhousedb", {"finalize": "deferred"}, marks=CLICKHOUSE_PARAM.marks),
    ],
)
def test_bulk_ingest_round_trips_edges(run_cls: Any, param: str, options: dict[str, Any]) -> None:
    runs = [run_cls(name, inputs=inputs, outputs=outputs) for name, inputs, outputs in BULK_RUNS]
    with _bulk_database(param) as database:
        store = SqlStore(database, entry_records=_entry_records(run_cls), entry_ids=EntryIdScheme("httk.test", "1"))
        with store.bulk_ingest(chunk_size=2, **options) as bulk:
            for run in runs + runs[:1]:
                bulk.save(run)
        search = store.searcher()
        variable = search.variable(run_cls)
        stored = sorted((row.run for row in search.results(run=variable)), key=lambda run: run.name)
        assert stored == runs
        assert [(run.inputs, run.outputs) for run in stored] == [(run.inputs, run.outputs) for run in runs]
        served = _federation_relationships(store, run_cls)
        by_name = {run.name: run.id for run in stored}
        assert [(e.id, e.label) for e in served[by_name["a"]]] == [
            ("ext-1", "in"),
            ("ext-1", "out-1"),
            ("ext-2", "out-2"),
        ]
        assert by_name["c"] not in served
