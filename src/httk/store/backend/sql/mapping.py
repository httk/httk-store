"""Schema-to-SQL mapping: build SQLAlchemy Core tables from resolved :class:`~httk.store.backend.schema.TableSchema` IR.

:func:`table_for` turns one resolved schema into a :class:`sqlalchemy.Table`
registered in a :class:`sqlalchemy.MetaData` (idempotently: an already-built
table is returned as-is), recursing into referenced and child-element storable
classes so that the complete logical layout is present in the same metadata.
:func:`sqlalchemy_metadata` is the convenience wrapper that maps a batch of
schemas into one fresh metadata.

The relational layout produced here is exactly the one the schema IR
documents, plus the store-managed columns:

- every parent table gets an ``sid`` integer primary key (autoincrementing,
  with an attached ``<table>_sid_seq`` sequence for dialects such as DuckDB
  that need one; SQLite ignores it) and — only under the ``"content_id"``
  dedup policy — a unique-indexed ``content_id`` text column;
- every child table gets a ``<parent table>_sid`` integer sid column (NOT NULL,
  indexed) and a ``<field>_index`` integer ordering column ahead of its element
  columns; logical references are defined by :mod:`httk.store.backend.sql.graph`;
- a :class:`~httk.core.storage.StrongLink` field's child table also indexes its
  edge column, and its edge table indexes ``entry_id``; an ``Inline`` StrongLink
  child table indexes ``(entry_id, entry_type)`` itself (performance only,
  outside the schema fingerprint).

An :class:`IndexPolicy` leaves chosen non-unique indexes out of the built
tables; the store applies its policy here, so table creation, upgrades and bulk
ingest all see the same index set.

Index names are deterministic and table-scoped — ``ix_<table>_<column>`` for
plain indexes, ``uq_<table>_<column>`` for unique ones, columns joined by
underscores for composites — truncated with a stable hash suffix when they
would exceed common identifier-length limits.
"""

import dataclasses
import hashlib
from collections.abc import Collection, Iterable, Sequence
from typing import Any, Final

import sqlalchemy

from httk.store.backend.codecs import ScalarKind
from httk.store.backend.schema import (
    _MAX_IDENTIFIER_LENGTH,
    ChildTableSpec,
    ColumnSpec,
    FieldSpec,
    LinkSpec,
    TableSchema,
    _bounded_identifier,
    _index_column,
    _parent_sid_column,
    _present_column,
    _sid_sequence_name,
    resolve_schema,
)

__all__ = [
    "ALT_ID_COLUMN",
    "ALT_KIND_COLUMN",
    "CONTENT_ID_COLUMN",
    "DISPATCH_CONTENT_ID_COLUMN",
    "ENTRY_ID_OWNERS_TABLE_NAME",
    "IMMUTABLE_ID_OWNERS_TABLE_NAME",
    "LOGICAL_ID_COLUMN",
    "RETRACTED_COLUMN",
    "ROLE_COLUMN",
    "SID_COLUMN",
    "SOURCE_LID_COLUMN",
    "STORE_TIMESTAMP_COLUMN",
    "TARGET_LID_COLUMN",
    "IndexPolicy",
    "added_column_ddl",
    "backing_dispatch_column_name",
    "dispatch_table_for",
    "entry_dispatch_table_name",
    "identity_owner_tables",
    "link_table_for",
    "sqlalchemy_metadata",
    "table_for",
]

SID_COLUMN: Final = "sid"
"""The store-managed integer primary-key column present on every table."""

CONTENT_ID_COLUMN: Final = "content_id"
"""The store-managed content-identity column of tables with the ``"content_id"`` dedup policy."""

ROLE_COLUMN: Final = "_httk_role"
"""The permanentization role of a parent record — ``0`` dependency, ``1`` main."""

STORE_TIMESTAMP_COLUMN: Final = "store_timestamp"
"""The store-managed integer timestamp on every parent record table."""

LOGICAL_ID_COLUMN: Final = "logical_id"
"""The store-managed lineage identity on every parent record table (a fresh record's own sid, copied by a replacement)."""

ALT_ID_COLUMN: Final = "alt_id"
"""The store-managed alternative-group identity on every parent record table (a main's ``logical_id``; self for mains)."""

ALT_KIND_COLUMN: Final = "alt_kind"
"""The store-managed alternative kind on every parent record table (``NULL`` for mains, a kind name for alternatives)."""

DISPATCH_CONTENT_ID_COLUMN: Final = "content_id"
"""The content identity primary key of an entry-family dispatch table."""

SOURCE_LID_COLUMN: Final = "source_lid"
"""The source lineage id (a source record's ``logical_id``) of a weak-link row."""

TARGET_LID_COLUMN: Final = "target_lid"
"""The target lineage id (a target record's ``logical_id``) of a weak-link row."""

RETRACTED_COLUMN: Final = "retracted"
"""Whether a weak-link revision retracts the pair (``1``) or asserts it (``0``)."""

ENTRY_ID_OWNERS_TABLE_NAME: Final = "_httk_entry_id_owners"
IMMUTABLE_ID_OWNERS_TABLE_NAME: Final = "_httk_immutable_id_owners"

_TYPE_FOR_KIND: Final[dict[ScalarKind, type[sqlalchemy.types.TypeEngine[Any]]]] = {
    "int": sqlalchemy.Integer,
    # Double (a Float subclass), not Float: a Python float is a C double, and on
    # dialects that distinguish the two (DuckDB renders Float as a 4-byte FLOAT)
    # plain Float would silently round the stored floats. A plain float field is
    # this column alone, and a tensor's "" exact sentinel rebuilds from these
    # doubles, so they must be full binary64. Signed zero is not content: the codec
    # binds 0.0 for -0.0 (SQLite REAL affinity and DuckDB compression fold it anyway).
    "float": sqlalchemy.Double,
    "str": sqlalchemy.Text,
    "bool": sqlalchemy.Boolean,
    "bytes": sqlalchemy.LargeBinary,
}


_INDEX_ROLE: Final = "httk_index_role"
"""The ``Index.info`` key tagging the indexes a minimal :class:`IndexPolicy` may leave out."""


@dataclasses.dataclass(frozen=True)
class IndexPolicy:
    """The non-unique indexes :func:`table_for` leaves out of the tables it builds.

    Unique indexes and primary keys are integrity constraints and are always kept.

    :param minimal: Whether to leave out every child table's parent-sid index
        and the ``store_timestamp``, ``logical_id``, ``alt_id`` and
        ``(alt_id, alt_kind)`` indexes of parent tables outside ``entry_tables``.
    :param entry_tables: The entry-family backing tables, which keep their bookkeeping indexes.
    :param skip: Further index names to leave out.
    """

    minimal: bool = False
    entry_tables: frozenset[str] = frozenset()
    skip: frozenset[str] = frozenset()

    def keeps(self, table: sqlalchemy.Table, index: sqlalchemy.Index) -> bool:
        """Whether ``index`` of ``table`` is created under this policy.

        :param table: The table owning the index.
        :param index: The index.
        :return: ``False`` when the policy leaves the index out.
        """
        if index.unique:
            return True
        if index.name in self.skip:
            return False
        role = index.info.get(_INDEX_ROLE)
        return not self.minimal or role is None or (role == "bookkeeping" and table.name in self.entry_tables)


def sqlalchemy_metadata(
    schemas: Iterable[TableSchema], *, store_timestamps: bool = True, indexes: IndexPolicy | None = None
) -> sqlalchemy.MetaData:
    """A fresh :class:`sqlalchemy.MetaData` holding the tables of ``schemas`` (recursively)."""
    metadata = sqlalchemy.MetaData()
    for schema in schemas:
        table_for(schema, metadata, store_timestamps=store_timestamps, indexes=indexes)
    return metadata


def _stable_identifier(prefix: str, value: str) -> str:
    """Return a portable, readable identifier with a collision-resistant suffix."""
    safe = "".join(character if character.isalnum() else "_" for character in value.lower()).strip("_") or "entry"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    body = f"{prefix}_{safe}_{digest}"
    if len(body) <= _MAX_IDENTIFIER_LENGTH:
        return body
    return f"{body[: _MAX_IDENTIFIER_LENGTH - 9]}_{digest}"


def entry_dispatch_table_name(family_name: str) -> str:
    """The deterministic reserved table name for one registered entry family."""
    return _bounded_identifier(_stable_identifier("_httk_entry_dispatch", family_name))


def backing_dispatch_column_name(backing_name: str) -> str:
    """The deterministic nullable foreign-key column for one backing in a dispatch table."""
    return _bounded_identifier(_stable_identifier("backing", backing_name), "_sid")


def dispatch_table_for(
    family_name: str,
    backings: Sequence[tuple[str, TableSchema]],
    metadata: sqlalchemy.MetaData,
) -> sqlalchemy.Table:
    """Build the one-of-many dispatch table for an entry family.

    A single-backing family has no dispatch table and must not call this
    helper. The primary key is the backing record's canonical content id;
    every nullable backing sid is unique on its own, and the named check
    constraint makes precisely one of them non-null.
    """
    if len(backings) < 2:
        raise ValueError("an entry dispatch table requires at least two backings")
    name = entry_dispatch_table_name(family_name)
    existing = metadata.tables.get(name)
    if existing is not None:
        return existing
    columns: list[Any] = [
        sqlalchemy.Column(DISPATCH_CONTENT_ID_COLUMN, sqlalchemy.Text, primary_key=True, nullable=False),
    ]
    column_names: list[str] = []
    for backing_name, schema in backings:
        column_name = backing_dispatch_column_name(backing_name)
        if column_name in column_names:
            raise ValueError(
                f"entry family {family_name!r} has colliding dispatch columns for backing {backing_name!r}"
            )
        column_names.append(column_name)
        columns.append(
            sqlalchemy.Column(
                column_name,
                sqlalchemy.Integer,
                nullable=True,
                unique=True,
            )
        )
    terms = " + ".join(f"CASE WHEN {column_name} IS NOT NULL THEN 1 ELSE 0 END" for column_name in column_names)
    columns.append(sqlalchemy.CheckConstraint(f"({terms}) = 1", name=_index_name("ck", name, ("exactly_one",))))
    return sqlalchemy.Table(name, metadata, *columns)


def identity_owner_tables(
    metadata: sqlalchemy.MetaData,
) -> tuple[sqlalchemy.Table, sqlalchemy.Table]:
    """Build the two family-wide entry-identity ownership tables."""
    entry = metadata.tables.get(ENTRY_ID_OWNERS_TABLE_NAME)
    if entry is None:
        entry = sqlalchemy.Table(
            ENTRY_ID_OWNERS_TABLE_NAME,
            metadata,
            sqlalchemy.Column("family", sqlalchemy.Text, primary_key=True, nullable=False),
            sqlalchemy.Column("entry_id", sqlalchemy.Text, primary_key=True, nullable=False),
            sqlalchemy.Column("backing", sqlalchemy.Text, nullable=False),
            sqlalchemy.Column("logical_id", sqlalchemy.BigInteger, nullable=False),
            sqlalchemy.UniqueConstraint("family", "backing", "logical_id"),
        )
    immutable = metadata.tables.get(IMMUTABLE_ID_OWNERS_TABLE_NAME)
    if immutable is None:
        immutable = sqlalchemy.Table(
            IMMUTABLE_ID_OWNERS_TABLE_NAME,
            metadata,
            sqlalchemy.Column("family", sqlalchemy.Text, primary_key=True, nullable=False),
            sqlalchemy.Column("immutable_id", sqlalchemy.Text, primary_key=True, nullable=False),
            sqlalchemy.Column("backing", sqlalchemy.Text, nullable=False),
            sqlalchemy.Column("sid", sqlalchemy.BigInteger, nullable=False),
            sqlalchemy.UniqueConstraint("family", "backing", "sid"),
        )
    return entry, immutable


def table_for(
    schema: TableSchema,
    metadata: sqlalchemy.MetaData,
    *,
    store_timestamps: bool = True,
    indexes: IndexPolicy | None = None,
) -> sqlalchemy.Table:
    """The :class:`sqlalchemy.Table` of ``schema`` within ``metadata``, building it on first use.

    Building is idempotent per metadata — if the table is already registered it
    is returned unchanged — and recursive: the child tables of the schema and
    the tables of every referenced storable class (reference fields and
    storable child elements alike) are built into the same metadata, so the
    complete logical layout is available to the storage algorithms.

    ``indexes`` removes the indexes it leaves out from every table of
    ``metadata``; pass the same policy for every build into one metadata.
    """
    existing = metadata.tables.get(schema.table_name)
    if existing is not None:
        return existing
    table = _build_parent_table(schema, metadata, store_timestamps=store_timestamps)
    for spec in schema.fields:
        if spec.child is not None:
            _build_child_table(schema, spec, spec.child, metadata)
    # Link tables live beside their source parent table: creating them together
    # guarantees a link table exists whenever its source table does (weak-link
    # targets are NOT recursed into — a link table holds plain lid columns, no
    # foreign key onto the target table object).
    for link in schema.links:
        link_table_for(link, metadata, store_timestamps=store_timestamps)
    for target in schema.referenced_classes():
        table_for(resolve_schema(target), metadata, store_timestamps=store_timestamps, indexes=indexes)
    for spec in schema.fields:
        if spec.strong_link is not None:
            _index_strong_link_edges(spec, metadata)
    if indexes is not None:
        # The single filtering point of the store's index policy.
        for built in metadata.tables.values():
            for index in tuple(built.indexes):
                if not indexes.keeps(built, index):
                    built.indexes.discard(index)
    return table


def _index_strong_link_edges(spec: FieldSpec, metadata: sqlalchemy.MetaData) -> None:
    """Index a StrongLink field's link rows by edge and its edge table by ``entry_id`` (Inline: its child rows).

    Inverted relationship filters walk edge id -> edge row -> link row -> run;
    these two indexes make every step an index search. They are physical
    performance indexes only: no :class:`~httk.store.backend.schema.ColumnSpec`
    changes, so the schema fingerprint is unchanged and existing stores open as
    before (``upgrade=True`` creates them there).
    """
    assert spec.child is not None
    link = metadata.tables[spec.child.table_name]
    if spec.child.inline is not None:
        # Inline edges live in the field's own child table. One composite: the leading
        # ``entry_id`` serves the forward id filters, the full key the reverse
        # ``entry_type = ? AND entry_id IN (...)`` lookups. "ixe" as for element indexes.
        columns = ("entry_id", "entry_type")
        name = _index_name("ixe", link.name, columns)
        if all(index.name != name for index in link.indexes):
            sqlalchemy.Index(name, *(link.c[column] for column in columns))
        return
    assert spec.target is not None
    edge = metadata.tables[resolve_schema(spec.target).table_name]
    for table, column in ((link, spec.child.element_columns[0].name), (edge, "entry_id")):
        name = _index_name("ix", table.name, (column,))
        if all(index.name != name for index in table.indexes):
            sqlalchemy.Index(name, table.c[column])


def link_table_for(link: LinkSpec, metadata: sqlalchemy.MetaData, *, store_timestamps: bool = True) -> sqlalchemy.Table:
    """The append-only link table backing one weak-link declaration, built on first use.

    Columns: an autoincrement ``sid`` primary key, a non-unique-indexed
    ``logical_id`` lineage column (a fresh row's own sid, copied by a revision),
    an optional ``store_timestamp`` (present exactly when the store keeps
    timestamps), the ``source_lid``/``target_lid`` endpoint lineage ids, and a
    ``retracted`` flag. Indexes cover ``(source_lid, target_lid)`` and
    ``(target_lid)``.
    """
    name = link.table_name
    existing = metadata.tables.get(name)
    if existing is not None:
        return existing
    items: list[Any] = [
        sqlalchemy.Column(
            SID_COLUMN,
            sqlalchemy.Integer,
            # Bounded: PostgreSQL truncates an over-long sequence name, and for a
            # 63-character link table the truncation is the table's own name.
            sqlalchemy.Sequence(_sid_sequence_name(name)),
            primary_key=True,
            autoincrement=True,
        ),
        sqlalchemy.Column(LOGICAL_ID_COLUMN, sqlalchemy.BigInteger, nullable=False),
        sqlalchemy.Index(_index_name("ix", name, (LOGICAL_ID_COLUMN,)), LOGICAL_ID_COLUMN),
    ]
    if store_timestamps:
        items.append(sqlalchemy.Column(STORE_TIMESTAMP_COLUMN, sqlalchemy.BigInteger, nullable=False))
        items.append(sqlalchemy.Index(_index_name("ix", name, (STORE_TIMESTAMP_COLUMN,)), STORE_TIMESTAMP_COLUMN))
    items.append(sqlalchemy.Column(SOURCE_LID_COLUMN, sqlalchemy.BigInteger, nullable=False))
    items.append(sqlalchemy.Column(TARGET_LID_COLUMN, sqlalchemy.BigInteger, nullable=False))
    items.append(
        sqlalchemy.Column(RETRACTED_COLUMN, sqlalchemy.Integer, nullable=False, server_default=sqlalchemy.text("0"))
    )
    items.append(
        sqlalchemy.Index(
            _index_name("ix", name, (SOURCE_LID_COLUMN, TARGET_LID_COLUMN)), SOURCE_LID_COLUMN, TARGET_LID_COLUMN
        )
    )
    items.append(sqlalchemy.Index(_index_name("ix", name, (TARGET_LID_COLUMN,)), TARGET_LID_COLUMN))
    return sqlalchemy.Table(name, metadata, *items)


def _index_name(prefix: str, table_name: str, columns: Sequence[str]) -> str:
    """A deterministic, table-scoped index name, hash-truncated if absurdly long."""
    return _bounded_identifier(f"{prefix}_{table_name}_{'_'.join(columns)}")


def _column(spec: ColumnSpec) -> sqlalchemy.Column[Any]:
    return sqlalchemy.Column(spec.name, _TYPE_FOR_KIND[spec.kind](), nullable=spec.nullable)


def added_column_ddl(
    table_name: str, spec: ColumnSpec, connection: sqlalchemy.Connection, *, indexes: Collection[str] | None = None
) -> list[str]:
    """The DDL statements adding one nullable column (and its declared index) to an existing table.

    The column type and the deterministic index name reuse the same mappings
    :func:`table_for` builds tables with, so an additively upgraded table is
    physically identical to one that lazy DDL would build from scratch.

    :param table_name: The existing parent table being altered.
    :param spec: The nullable column to add (an additive upgrade only adds nullable columns).
    :param connection: The live connection whose dialect renders types and quotes identifiers.
    :param indexes: The index names the table keeps under the store's
        :class:`IndexPolicy`, or ``None`` to keep every declared index.
    :return: One ``ALTER TABLE ... ADD COLUMN`` statement, plus an idempotent
        ``CREATE INDEX IF NOT EXISTS`` statement when the column declares a kept index.
    """
    assert spec.nullable, "additive upgrade columns must be nullable"
    dialect = connection.dialect
    quote = dialect.identifier_preparer.quote
    type_sql = _TYPE_FOR_KIND[spec.kind]().compile(dialect=dialect)
    statements = [f"ALTER TABLE {quote(table_name)} ADD COLUMN {quote(spec.name)} {type_sql}"]
    index_name = _index_name("uq" if spec.unique else "ix", table_name, (spec.name,))
    if (spec.unique or spec.indexed) and (indexes is None or index_name in indexes):
        unique = "UNIQUE " if spec.unique else ""
        statements.append(
            f"CREATE {unique}INDEX IF NOT EXISTS {quote(index_name)} ON {quote(table_name)} ({quote(spec.name)})"
        )
    return statements


def _column_index(table_name: str, spec: ColumnSpec) -> sqlalchemy.Index | None:
    if spec.unique:
        return sqlalchemy.Index(_index_name("uq", table_name, (spec.name,)), spec.name, unique=True)
    if spec.indexed:
        return sqlalchemy.Index(_index_name("ix", table_name, (spec.name,)), spec.name)
    return None


def _build_parent_table(
    schema: TableSchema, metadata: sqlalchemy.MetaData, *, store_timestamps: bool = True
) -> sqlalchemy.Table:
    name = schema.table_name
    items: list[Any] = [
        sqlalchemy.Column(
            SID_COLUMN,
            sqlalchemy.Integer,
            sqlalchemy.Sequence(_sid_sequence_name(name)),
            primary_key=True,
            autoincrement=True,
        )
    ]
    # This is storage bookkeeping, deliberately not part of a schema's value
    # identity, canonical content encoding, or hydrated entry surface.
    items.append(sqlalchemy.Column(ROLE_COLUMN, sqlalchemy.SmallInteger, nullable=False))
    items.append(
        sqlalchemy.CheckConstraint(f"{ROLE_COLUMN} IN (0, 1)", name=_index_name("ck", name, (ROLE_COLUMN, "valid")))
    )
    # The bookkeeping indexes are tagged: a minimal IndexPolicy keeps them only on entry-family tables.
    bookkeeping = {_INDEX_ROLE: "bookkeeping"}
    if store_timestamps:
        items.append(sqlalchemy.Column(STORE_TIMESTAMP_COLUMN, sqlalchemy.BigInteger, nullable=False))
        items.append(
            sqlalchemy.Index(
                _index_name("ix", name, (STORE_TIMESTAMP_COLUMN,)), STORE_TIMESTAMP_COLUMN, info=bookkeeping
            )
        )
    # Unconditional lineage column (unlike the opt-in store_timestamp): a fresh
    # record carries its own sid here, a replacement copies its predecessor's.
    items.append(sqlalchemy.Column(LOGICAL_ID_COLUMN, sqlalchemy.BigInteger, nullable=False))
    items.append(sqlalchemy.Index(_index_name("ix", name, (LOGICAL_ID_COLUMN,)), LOGICAL_ID_COLUMN, info=bookkeeping))
    # Alternative-group identity (a main's logical_id, self for mains) and kind
    # (NULL for mains). The composite index serves group/kind lookups. It is
    # deliberately NOT unique: "one alternative lineage per (group, kind)" is
    # enforced by the _prepare_entry_ids lineage scan (the immutable_id unique
    # index is only the race backstop, where two revision-1 alternatives of the
    # same kind both mint <id>~<kind>~1), and a unique (alt_id, alt_kind) would
    # instead reject an alternative's OWN revisions, which append rows copying
    # the same (group, kind). See replace().
    items.append(sqlalchemy.Column(ALT_ID_COLUMN, sqlalchemy.BigInteger, nullable=False))
    items.append(sqlalchemy.Index(_index_name("ix", name, (ALT_ID_COLUMN,)), ALT_ID_COLUMN, info=bookkeeping))
    items.append(sqlalchemy.Column(ALT_KIND_COLUMN, sqlalchemy.Text, nullable=True))
    items.append(
        sqlalchemy.Index(
            _index_name("ix", name, (ALT_ID_COLUMN, ALT_KIND_COLUMN)), ALT_ID_COLUMN, ALT_KIND_COLUMN, info=bookkeeping
        )
    )
    if schema.dedup == "content_id":
        items.append(sqlalchemy.Column(CONTENT_ID_COLUMN, sqlalchemy.Text, nullable=False))
        items.append(sqlalchemy.Index(_index_name("uq", name, (CONTENT_ID_COLUMN,)), CONTENT_ID_COLUMN, unique=True))
    for spec in schema.fields:
        if spec.role == "child":
            if spec.optional:
                items.append(sqlalchemy.Column(_present_column(spec.field), sqlalchemy.Boolean, nullable=False))
            continue
        for column_spec in spec.columns:
            items.append(_column(column_spec))
            index = _column_index(name, column_spec)
            if index is not None:
                items.append(index)
    for columns in schema.composite_indexes:
        items.append(sqlalchemy.Index(_index_name("ix", name, columns), *columns))
    return sqlalchemy.Table(name, metadata, *items)


def _build_child_table(
    schema: TableSchema, spec: FieldSpec, child: ChildTableSpec, metadata: sqlalchemy.MetaData
) -> sqlalchemy.Table:
    existing = metadata.tables.get(child.table_name)
    if existing is not None:
        return existing
    parent_sid = _parent_sid_column(schema.table_name)
    items: list[Any] = [
        sqlalchemy.Column(
            parent_sid,
            sqlalchemy.Integer,
            nullable=False,
        ),
        sqlalchemy.Index(
            _index_name("ix", child.table_name, (parent_sid,)), parent_sid, info={_INDEX_ROLE: "parent_sid"}
        ),
        sqlalchemy.Column(_index_column(spec.field), sqlalchemy.Integer, nullable=False),
    ]
    for column_spec in child.element_columns:
        items.append(_column(column_spec))
        # Only Inline element columns can request one (from an Indexed element field). The "ixe"
        # prefix keeps it apart from a parent index: P.sites_symbol and P.sites[].symbol both read sites_symbol.
        if column_spec.indexed:
            items.append(sqlalchemy.Index(_index_name("ixe", child.table_name, (column_spec.name,)), column_spec.name))
    return sqlalchemy.Table(child.table_name, metadata, *items)
