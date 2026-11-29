"""Batched storage rows with lazy, exact field reconstruction."""

import dataclasses
import functools
import typing
import weakref
from array import array
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import sqlalchemy
from httk.core import FracVector

from httk.store.backend.codecs import _float_tensor, _large_value, codec_named, decode_fracvector_exact
from httk.store.backend.schema import (
    FieldSpec,
    SchemaError,
    TableSchema,
    _exact_column,
    _index_column,
    _is_float_tensor,
    _parent_sid_column,
    _present_column,
    resolve_schema,
)
from httk.store.backend.sql.mapping import LOGICAL_ID_COLUMN, SID_COLUMN
from httk.store.store_common import _LinksAccessor

if typing.TYPE_CHECKING:
    from httk.store.backend.sql.store import SqlStore

__all__ = ["ExpiredLazyRecordError", "RowHydrator", "StaleResultError", "decode_field", "row_class"]

_CHUNK = 500
_ROW_CHUNK = "_httk_row_chunk_6f4a"
_ROW_SID = "_httk_row_sid_6f4a"
_ROW_STORE = "_httk_row_store_6f4a"
_ROW_BASE = "_httk_row_base_6f4a"
_ROW_VALUE = "_httk_row_value_6f4a_"
_ROW_LINKS = "_httk_row_links_6f4a"


class StaleResultError(RuntimeError):
    """A search result sid disappeared before its lazy row was hydrated."""


class ExpiredLazyRecordError(RuntimeError):
    """A lazy row was accessed after its originating transaction rolled back."""


class _Context:
    def __init__(self) -> None:
        self.rows: weakref.WeakValueDictionary[tuple[type, int], Any] = weakref.WeakValueDictionary()
        self.hydrators: list[RowHydrator] = []
        self.in_progress: set[tuple[type, int]] = set()

    def find(self, cls: type, sid: int) -> "RowHydrator | None":
        return next(
            (hydrator for hydrator in self.hydrators if hydrator._cls is cls and sid in hydrator._positions), None
        )


class _Chunk:
    def __init__(self, hydrator: "RowHydrator", index: int, sids: tuple[int, ...]) -> None:
        self.hydrator = hydrator
        self.index = index
        self.sids = sids
        self.parent_rows: dict[int, tuple[Any, ...]] = {}
        self.columns: dict[str, int] = {}
        self.children: dict[str, dict[int, list[tuple[Any, ...]]]] = {}
        self.child_columns: dict[str, dict[str, int]] = {}
        self.references: dict[str, dict[int, RowHydrator]] = {}

        store = hydrator._store
        # The token of the transaction that produced this chunk's parent rows,
        # captured at chunk birth (None outside a transaction); rollback marks
        # it and every field read from these rows then raises.
        self.parent_token: Any = store._current_transaction_token()
        # Per-field tokens for deferred child reads, captured at read time so a
        # chunk born outside a transaction that later reads child rows inside a
        # (rolled-back) transaction expires only those fields.
        # Keyed by field for batch-wide child reads, by (sid, field) for per-row Large reads.
        self.child_tokens: dict[str | tuple[int, str], Any] = {}
        schema = hydrator._schema
        if store._missing_tables_for_read((hydrator._cls,)):
            raise StaleResultError(f"{schema.cls.__name__} table is not present")
        table = store._table(schema.table_name)
        result: Sequence[Any]
        with store._read_connection() as connection:
            result = connection.execute(sqlalchemy.select(table).where(table.c[SID_COLUMN].in_(sids))).fetchall()
        if connection.dialect.name == "clickhousedb":
            from httk.store.backend.clickhouse.support import normalize_clickhouse_value

            result = [
                tuple(normalize_clickhouse_value(value, column.type) for value, column in zip(row, table.columns))
                for row in result
            ]
        self.columns = {column.name: index for index, column in enumerate(table.columns)}
        for row in result:
            self.parent_rows[int(row[self.columns[SID_COLUMN]])] = tuple(row)
        for sid in sids:
            if sid not in self.parent_rows:
                raise StaleResultError(f"{schema.cls.__name__} sid {sid} is no longer present")

    def _child_rows(self, spec: FieldSpec) -> tuple[dict[int, list[tuple[Any, ...]]], dict[str, int]]:
        found = self.children.get(spec.field)
        if found is not None:
            return found, self.child_columns[spec.field]
        assert spec.child is not None
        table = self.hydrator._store._table(spec.child.table_name)
        parent_column = _parent_sid_column(self.hydrator._schema.table_name)
        index_column = _index_column(spec.field)
        result: Sequence[Any]
        with self.hydrator._store._read_connection() as connection:
            result = connection.execute(
                sqlalchemy.select(table)
                .where(table.c[parent_column].in_(self.sids))
                .order_by(table.c[parent_column], table.c[index_column])
            ).fetchall()
        if connection.dialect.name == "clickhousedb":
            from httk.store.backend.clickhouse.support import normalize_clickhouse_value

            result = [
                tuple(normalize_clickhouse_value(value, column.type) for value, column in zip(row, table.columns))
                for row in result
            ]
        columns = {column.name: index for index, column in enumerate(table.columns)}
        grouped: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        for row in result:
            grouped[int(row[columns[parent_column]])].append(tuple(row))
        self.children[spec.field] = grouped
        self.child_columns[spec.field] = columns
        # Record the token only inside a transaction; outside one the common
        # case leaves child_tokens empty for the fast-path liveness check.
        token = self.hydrator._store._current_transaction_token()
        if token is not None:
            self.child_tokens[spec.field] = token
        return grouped, columns

    def _large_field_value(self, sid: int, spec: FieldSpec) -> str | bytes:
        # Per parent sid, unlike the batch-wide _child_rows: a 500-row batch never holds more than one
        # record's chunks of a Large field, and nothing is cached beyond the row's own memo.
        assert spec.child is not None
        store = self.hydrator._store
        table = store._table(spec.child.table_name)
        with store._read_connection() as connection:
            chunks = (
                connection.execute(
                    sqlalchemy.select(table.c[spec.child.element_columns[0].name])
                    .where(table.c[_parent_sid_column(self.hydrator._schema.table_name)] == sid)
                    .order_by(table.c[_index_column(spec.field)])
                )
                .scalars()
                .all()
            )
        token = store._current_transaction_token()
        if token is not None:
            self.child_tokens[(sid, spec.field)] = token
        return _large_value(chunks, spec.python_type, f"{self.hydrator._cls.__name__}.{spec.field} (sid {sid})")

    def _check_live(self, sid: int, field: str) -> None:
        """Raise if this chunk's rows for ``field`` came from a rolled-back transaction."""
        token = self.parent_token
        if token is not None and token.rolled_back:
            self._raise_expired(sid)
        if self.child_tokens:
            for child_token in (self.child_tokens.get(field), self.child_tokens.get((sid, field))):
                if child_token is not None and child_token.rolled_back:
                    self._raise_expired(sid)

    def _raise_expired(self, sid: int) -> None:
        raise ExpiredLazyRecordError(
            f"{self.hydrator._cls.__name__} sid {sid} came from a transaction that rolled back; "
            f"re-fetch it, or use eager=True for records that must outlive a transaction"
        )

    def value(self, sid: int, spec: FieldSpec, *, eager: bool = False) -> Any:
        row = self.parent_rows[sid]
        if spec.role == "scalar":
            return row[self.columns[spec.columns[0].name]]
        if spec.role == "encoded":
            assert spec.codec_name is not None
            parts = tuple(row[self.columns[column.name]] for column in spec.columns)
            return None if all(part is None for part in parts) else codec_named(spec.codec_name).decode(parts)
        if spec.role == "fixed_array" and _is_float_tensor(spec):
            assert spec.shape is not None
            floats = [row[self.columns[column.name]] for column in spec.columns]
            return None if floats[0] is None else _float_tensor(floats, spec.shape.cols)
        if spec.role == "fixed_array":
            exact = row[self.columns[_exact_column(spec.field)]]
            if exact is None:
                return None
            assert spec.shape is not None
            # Exact text is the round-trip source; the floats only back its "" sentinel
            # (a lazy row's ``_httk_stored_floats`` reads them directly, without decoding).
            floats = [row[self.columns[column.name]] for column in spec.columns[:-1]]
            return decode_fracvector_exact(exact, spec.shape.rows, spec.shape.cols, floats)
        if spec.role == "reference":
            target_sid = row[self.columns[spec.columns[0].name]]
            if target_sid is None:
                return None
            assert spec.target is not None
            references = self.references.get(spec.field)
            if references is None:
                target_sids = [
                    int(parent[self.columns[spec.columns[0].name]])
                    for parent in self.parent_rows.values()
                    if parent[self.columns[spec.columns[0].name]] is not None
                ]
                references = self._target_map(spec.target, target_sids)
                self.references[spec.field] = references
            target = references[int(target_sid)]
            return target.materialize(int(target_sid)) if eager else target.row(int(target_sid))
        return self._child_value(sid, spec, eager=eager)

    def _target_map(self, cls: type, sids: Sequence[int]) -> dict[int, "RowHydrator"]:
        missing = [
            sid for sid in dict.fromkeys(int(sid) for sid in sids) if self.hydrator._context.find(cls, sid) is None
        ]
        if missing:
            RowHydrator(self.hydrator._store, cls, missing, context=self.hydrator._context)
        result = {int(sid): self.hydrator._context.find(cls, int(sid)) for sid in dict.fromkeys(sids)}
        assert all(hydrator is not None for hydrator in result.values())
        targets = typing.cast(dict[int, RowHydrator], result)
        # Eager materialization walks one referenced object at a time.  Pin
        # every target hydrator here so its shared 500-row chunk survives
        # across those calls, recursively covering both references and child
        # sequences of storable targets.
        for target in dict.fromkeys(targets.values()):
            target._pin_rows()
        return targets

    def _child_value(self, sid: int, spec: FieldSpec, *, eager: bool) -> Any:
        if spec.optional and not self.parent_rows[sid][self.columns[_present_column(spec.field)]]:
            return None
        assert spec.child is not None
        if spec.child.large:
            return self._large_field_value(sid, spec)
        grouped, columns = self._child_rows(spec)
        entries = grouped.get(sid, [])
        if _is_float_tensor(spec):
            indices = [columns[column.name] for column in spec.child.element_columns]
            return tuple(tuple(entry[i] for i in indices) for entry in entries)
        if spec.shape is not None:
            exact = columns[_exact_column(spec.field)]
            floats = [columns[column.name] for column in spec.child.element_columns[:-1]]
            rows = [
                decode_fracvector_exact(entry[exact], 1, spec.shape.cols, [entry[i] for i in floats]).to_fractions()[0]
                for entry in entries
            ]
            return FracVector(rows)
        if spec.child.inline is not None:
            element = spec.child.inline
            elements = [_decode_inline_element(element, dict(zip(columns, entry, strict=True))) for entry in entries]
        elif spec.target is not None:
            target_sids = [int(entry[columns[spec.child.element_columns[0].name]]) for entry in entries]
            all_target_sids = [
                int(entry[columns[spec.child.element_columns[0].name]])
                for child_entries in grouped.values()
                for entry in child_entries
            ]
            targets = self._target_map(spec.target, all_target_sids) if all_target_sids else {}
            elements = [
                targets[target_sid].materialize(target_sid) if eager else targets[target_sid].row(target_sid)
                for target_sid in target_sids
            ]
        elif spec.codec_name is not None:
            codec = codec_named(spec.codec_name)
            nullable = spec.child.element_columns[0].nullable
            elements = []
            for entry in entries:
                parts = tuple(entry[columns[column.name]] for column in spec.child.element_columns)
                elements.append(None if nullable and all(part is None for part in parts) else codec.decode(parts))
        else:
            elements = [entry[columns[spec.child.element_columns[0].name]] for entry in entries]
        return tuple(elements) if typing.get_origin(spec.python_type) is tuple else elements


class RowHydrator:
    """Hydrate a sid sequence in 500-row batches without touching field values yet.

    :param store: The store that owns the rows.
    :param schema_or_cls: The resolved schema or storable class to hydrate.
    :param sids: The row identifiers to hydrate.
    :param context: The shared recursive hydration context, if one exists.
    """

    def __init__(
        self,
        store: "SqlStore",
        schema_or_cls: TableSchema | type,
        sids: Sequence[int],
        *,
        context: _Context | None = None,
    ) -> None:
        self._store = store
        self._schema = schema_or_cls if isinstance(schema_or_cls, TableSchema) else resolve_schema(schema_or_cls)
        self._cls = self._schema.cls
        self._sids = array("q", (int(sid) for sid in sids))
        self._positions = {sid: index for index, sid in enumerate(self._sids)}
        self._chunks: weakref.WeakValueDictionary[int, _Chunk] = weakref.WeakValueDictionary()
        self._context = context or _Context()
        self._context.hydrators.append(self)
        self._pinned_rows: tuple[Any, ...] | None = None

    def _chunk_for(self, sid: int) -> tuple[int, _Chunk]:
        try:
            position = self._positions[int(sid)]
        except KeyError:
            raise KeyError((self._cls, sid)) from None
        index = position // _CHUNK
        chunk = self._chunks.get(index)
        if chunk is None:
            start = index * _CHUNK
            chunk = _Chunk(self, index, tuple(self._sids[start : start + _CHUNK]))
            self._chunks[index] = chunk
        return index, chunk

    def row(self, sid: int) -> Any:
        """Return the lazy row for ``sid``.

        :param sid: The row identifier.
        :return: The lazy row proxy.
        :raises KeyError: If ``sid`` is not in this hydrator's sequence.

        Backend presence is validated when the row's chunk is loaded or the
        row is materialized.
        """
        sid = int(sid)
        existing = self._context.rows.get((self._cls, sid))
        if existing is not None:
            return existing
        _index, chunk = self._chunk_for(sid)
        instance: Any = object.__new__(row_class(self._cls))
        object.__setattr__(instance, _ROW_STORE, self._store)
        object.__setattr__(instance, _ROW_SID, sid)
        object.__setattr__(instance, _ROW_CHUNK, chunk)
        self._context.rows[(self._cls, sid)] = instance
        return instance

    def _pin_rows(self) -> None:
        """Keep every lazy row (and therefore every weak chunk) alive for this batch."""

        if self._pinned_rows is None:
            self._pinned_rows = tuple(self.row(sid) for sid in self._sids)

    def materialize_many(self) -> tuple[Any, ...]:
        """Materialize every row in this batch while retaining recursive chunk batching.

        :return: The materialized rows in the input order.
        :raises httk.store.backend.sql.rows.StaleResultError: If a requested row no longer exists.
        """

        self._pin_rows()
        return tuple(self.materialize(sid) for sid in self._sids)

    def materialize(self, sid: int) -> Any:
        """Materialize and return one row.

        :param sid: The row identifier.
        :return: The materialized storable instance.
        :raises KeyError: If ``sid`` is not in this hydrator's sequence.
        :raises httk.store.backend.schema.SchemaError: If eager hydration encounters a reference cycle.
        :raises httk.store.backend.sql.rows.StaleResultError: If the row no longer exists.
        """
        sid = int(sid)
        key = (self._cls, sid)
        cached = self._store._instances.get(key)
        # A lazy proxy registered under this key is a fetch-default handout, not
        # a materialized instance; eager hydration must skip it (treating the
        # hit as a miss) and re-materialize the base dataclass.
        if cached is not None and type(cached) is self._cls:
            self._context.rows[key] = cached
            return cached
        existing = self._context.rows.get((self._cls, sid))
        if existing is not None and type(existing) is self._cls:
            return existing
        if key in self._context.in_progress:
            raise SchemaError(f"cyclic eager hydration of {self._cls.__name__} sid {sid}")
        row = self.row(sid)
        self._context.in_progress.add(key)
        try:
            values = {
                spec.field: row._httk_decode(spec, eager=True) for spec in self._schema.fields if not spec.derived
            }
            instance = self._cls(**values)
            self._context.rows[key] = instance
            self._store._remember(self._cls, sid, instance)
            return instance
        finally:
            self._context.in_progress.discard(key)


def decode_field(store: "SqlStore", schema: TableSchema, spec: FieldSpec, sid: int, row: Any) -> Any:
    """Decode one pinned parent-row value.

    :param store: The store supplying recursive row hydration.
    :param schema: The schema of the parent row.
    :param spec: The field specification to decode.
    :param sid: The parent row identifier.
    :param row: The pinned parent row.
    :return: The decoded field value.
    :raises TypeError: If the field needs its row chunk for child or reference hydration.
    """
    return _decode_columns(spec, row)


def _decode_inline_element(element: TableSchema, row: Mapping[str, Any]) -> Any:
    """Rebuild one ``Inline`` element from its child-table row.

    :param element: The inline element schema (``ChildTableSpec.inline``).
    :param row: The child row, keyed by column name.
    :return: The element dataclass instance.
    """
    return element.cls(**{spec.field: _decode_columns(spec, row) for spec in element.fields})


def _decode_columns(spec: FieldSpec, row: Mapping[str, Any]) -> Any:
    """Decode a scalar, encoded or fixed-array field from its columns in ``row``."""
    if spec.role == "scalar":
        return row[spec.columns[0].name]
    if spec.role == "encoded":
        assert spec.codec_name is not None
        parts = tuple(row[column.name] for column in spec.columns)
        return None if all(part is None for part in parts) else codec_named(spec.codec_name).decode(parts)
    if spec.role == "fixed_array" and _is_float_tensor(spec):
        assert spec.shape is not None
        floats = [row[column.name] for column in spec.columns]
        return None if floats[0] is None else _float_tensor(floats, spec.shape.cols)
    if spec.role == "fixed_array":
        exact = row[_exact_column(spec.field)]
        if exact is None:
            return None
        assert spec.shape is not None
        floats = [row[column.name] for column in spec.columns[:-1]]
        return decode_fracvector_exact(exact, spec.shape.rows, spec.shape.cols, floats)
    raise TypeError(f"{spec.role} fields need their RowHydrator chunk")


class _Field:
    # A lazy row memoizes decoded values under a private ``_ROW_VALUE`` key, not
    # the field name.  Were the field name used, the instance-dict value would
    # shadow this non-data descriptor and ``__get__`` would stop running after
    # the first read — but the expiry check lives here and must fire on EVERY
    # access, including fields already read before a rollback.  Keeping the field
    # name out of ``__dict__`` also leaves the inherited frozen ``__setattr__``
    # in charge of explicit assignment and lets ``replace()`` populate a plain
    # instance normally.
    def __init__(self, spec: FieldSpec) -> None:
        self.spec = spec
        self.memo = _ROW_VALUE + spec.field

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        chunk = instance.__dict__.get(_ROW_CHUNK)
        if chunk is None:
            # A replace()-created plain instance carries the field name in
            # __dict__ and no chunk; it is exempt from the lazy path and guard.
            return instance.__dict__[self.spec.field]
        # The expiry check runs BEFORE the memo lookup: a field already read
        # before a rollback is cached, so a check placed after the memo would
        # serve that phantom value.  Inline the no-transaction fast path so the
        # common memoized read pays only two attribute tests, not a call.
        if chunk.parent_token is not None or chunk.child_tokens:
            chunk._check_live(instance.__dict__[_ROW_SID], self.spec.field)
        cached = instance.__dict__.get(self.memo, _MISSING)
        if cached is not _MISSING:
            return cached
        value = instance._httk_decode(self.spec)
        # Frozen base dataclasses reject normal assignment; object.__setattr__ is
        # the required cache write and does not invoke the inherited frozen setter.
        object.__setattr__(instance, self.memo, value)
        return value


class _LinksDescriptor:
    # A non-data descriptor (``__get__`` only) exposing the weak-link namespace
    # of a fetched, store-bound row. Like ``_Field`` it memoizes under a private
    # key (``_ROW_LINKS``), never under ``links`` itself, so the same rollback
    # liveness check runs on every access. A plain replace()-created instance
    # carries no chunk and so simply has no ``links`` attribute (documented
    # limitation: ``store.linked()`` is the always-works path).
    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        chunk = instance.__dict__.get(_ROW_CHUNK)
        if chunk is None:
            raise AttributeError("links")
        sid = instance.__dict__[_ROW_SID]
        if chunk.parent_token is not None or chunk.child_tokens:
            chunk._check_live(sid, "links")
        cached = instance.__dict__.get(_ROW_LINKS, _MISSING)
        if cached is not _MISSING:
            return cached
        store = instance.__dict__[_ROW_STORE]
        schema = chunk.hydrator._schema
        lid = int(chunk.parent_rows[sid][chunk.columns[LOGICAL_ID_COLUMN]])
        accessor = _LinksAccessor(schema.links, lambda spec: store._linked_by_lid(spec, lid, eager=False))
        object.__setattr__(instance, _ROW_LINKS, accessor)
        return accessor


class _DefaultField:
    def __init__(self, field: dataclasses.Field[Any]) -> None:
        self.field = field

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        cached = instance.__dict__.get(self.field.name, _MISSING)
        if cached is not _MISSING:
            return cached
        if self.field.default_factory is not dataclasses.MISSING:
            value = self.field.default_factory()
        elif self.field.default is not dataclasses.MISSING:
            value = self.field.default
        else:
            raise AttributeError(f"{self.field.name!r} has no default")
        object.__setattr__(instance, self.field.name, value)
        return value


_MISSING = object()


def _row_decode(self: Any, spec: FieldSpec, *, eager: bool = False) -> Any:
    chunk = self.__dict__.get(_ROW_CHUNK)
    if chunk is None:
        return self.__dict__[spec.field]
    return chunk.value(self.__dict__[_ROW_SID], spec, eager=eager)


def _row_stored_floats(self: Any, field: str) -> list[list[float]] | None:
    """Return a lazy row's stored float companions for a child field, or ``None``.

    :param self: The lazy row.
    :param field: The child field's name.
    :return: One inner list per child row in index order, holding the row's float columns (every
        element column except the trailing ``{field}_exact``). ``None`` when the instance has no
        loaded chunk (a ``replace()``-created row), when ``field`` is not a child field with an
        exact column, or when an optional child field is absent. Nothing is decoded; the values
        are the documented approximate companions written beside the exact text.
    """
    chunk = self.__dict__.get(_ROW_CHUNK)
    if chunk is None:
        return None
    sid = self.__dict__[_ROW_SID]
    spec = next((candidate for candidate in chunk.hydrator._schema.fields if candidate.field == field), None)
    if spec is None or spec.role != "child" or spec.child is None:
        return None
    names = [column.name for column in spec.child.element_columns]
    if not names or names[-1] != _exact_column(field):
        return None
    float_names = names[:-1]
    if chunk.parent_token is not None or chunk.child_tokens:
        chunk._check_live(sid, field)
    if spec.optional and not chunk.parent_rows[sid][chunk.columns[_present_column(field)]]:
        return None
    grouped, columns = chunk._child_rows(spec)
    indices = [columns[name] for name in float_names]
    return [[row[i] for i in indices] for row in grouped.get(sid, [])]


@functools.cache
def row_class(cls: type) -> type:
    """Return the cached lazy subclass for a frozen storable dataclass.

    :param cls: The frozen storable dataclass to proxy.
    :return: The cached lazy row subclass.
    :raises httk.store.backend.schema.SchemaError: If the class uses unsupported slots or custom equality or hashing.

    A lazy row also carries ``_httk_stored_floats(field)``, discovered by other packages with
    ``getattr(record, "_httk_stored_floats", None)`` to read a child field's stored float columns
    without decoding its exact text.
    """
    if "__slots__" in cls.__dict__:
        raise SchemaError(f"{cls.__name__}: lazy storage rows do not support slots dataclasses")
    resolve_schema(cls)
    params: Any = cls.__dict__["__dataclass_params__"]
    for name in ("__eq__", "__hash__"):
        method = cls.__dict__.get(name)
        custom_eq = name == "__eq__" and not params.eq
        if method is not None and (custom_eq or not _is_generated_dataclass_method(method)):
            raise SchemaError(f"{cls.__name__}: lazy rows do not support custom {name}")

    row_type: type
    dataclass_fields = dataclasses.fields(cls)
    compare_fields = tuple(field for field in dataclass_fields if field.compare)
    hash_fields = tuple(
        field for field in dataclass_fields if field.hash is True or (field.hash is None and field.compare)
    )
    repr_fields = tuple(field for field in dataclass_fields if field.repr)
    schema_fields = {spec.field for spec in resolve_schema(cls).fields}

    def eq(self: Any, other: Any) -> bool:
        if type(other) is not cls and type(other) is not row_type:
            return NotImplemented
        return tuple(getattr(self, field.name) for field in compare_fields) == tuple(
            getattr(other, field.name) for field in compare_fields
        )

    def ne(self: Any, other: Any) -> bool:
        result = eq(self, other)
        return NotImplemented if result is NotImplemented else not result

    def row_hash(self: Any) -> int:
        return hash(tuple(getattr(self, field.name) for field in hash_fields))

    def row_repr(self: Any) -> str:
        values = ", ".join(f"{field.name}={getattr(self, field.name)!r}" for field in repr_fields)
        return f"{cls.__qualname__}({values})"

    def sid(self: Any) -> int | None:
        return self.__dict__.get(_ROW_SID)

    attrs: dict[str, Any] = {
        "__module__": cls.__module__,
        "__httk_storage_record__": cls,
        "__httk_row_base__": cls,
        _ROW_BASE: cls,
        "__eq__": eq,
        "__ne__": ne,
        "__hash__": row_hash,
        "__repr__": row_repr,
        "sid": property(sid),
        "links": _LinksDescriptor(),
        "_httk_decode": _row_decode,
        "_httk_stored_floats": _row_stored_floats,
        "__copy__": lambda self: _reject_copy("copy.copy"),
        "__deepcopy__": lambda self, memo: _reject_copy("copy.deepcopy"),
        "__reduce_ex__": lambda self, protocol: _reject_copy("pickle"),
    }
    for spec in resolve_schema(cls).fields:
        if not spec.derived:
            attrs[spec.field] = _Field(spec)
    for field in dataclass_fields:
        if field.name not in schema_fields:
            attrs[field.name] = _DefaultField(field)
    row_type = type(f"{cls.__name__}Row", (cls,), attrs)
    return row_type


def _is_generated_dataclass_method(method: Any) -> bool:
    code = getattr(method, "__code__", None)
    return code is not None and code.co_filename == "<string>"


def _reject_copy(operation: str) -> Any:
    raise TypeError(
        f"lazy storage rows do not support {operation}; materialize with store.fetch(..., eager=True) first"
    )


def lazy_row_identity(obj: Any) -> tuple[Any, int] | None:
    """Return a lazy row's owning store and sid, for reverse lookup.

    :param obj: The object to inspect.
    :return: The owning store and sid, or ``None`` for an ordinary object.
    """
    if _ROW_STORE not in getattr(obj, "__dict__", {}):
        return None
    return obj.__dict__[_ROW_STORE], int(obj.__dict__[_ROW_SID])


def is_lazy_row(obj: Any) -> bool:
    """Report whether an object is a lazy storage row.

    :param obj: The object to inspect.
    :return: Whether ``obj`` carries lazy-row storage identity.
    """
    return lazy_row_identity(obj) is not None
