"""Schema IR: resolve a storable dataclass into the relational schema that drives storage.

A *storable* class is a plain **frozen dataclass** declared with the stdlib-only
marker vocabulary from httk-core (:class:`~httk.core.storage.Indexed`,
:class:`~httk.core.storage.Unique`, :class:`~httk.core.storage.Skip`,
:class:`~httk.core.storage.markers.IdentitySkip`, :class:`~httk.core.storage.Shape`,
:class:`~httk.core.storage.StorageInfo`, :class:`~httk.core.storage.stored_property`).
:func:`resolve_schema` reads the class once — dataclass fields, ``Annotated``
markers, stored properties, and the optional class-level or externally
registered :class:`~httk.core.storage.StorageInfo` — and produces a
:class:`~httk.store.backend.schema.TableSchema`, the single source of truth from which the SQL layer
derives DDL, inserts, selects, and reconstruction alike.

Resolution rules (field annotation, then the resulting relational shape):

- ``int``/``str``/``bool``/``bytes`` — one scalar column named after the field
  (``bool`` is its own column kind, never folded into ``int``). ``float`` is
  one ``DOUBLE`` column with no ``*_exact`` companion; ``-0.0`` is stored as
  ``0.0``, and ``NaN`` round-trips everywhere except SQLite, which rejects it.
- ``X | None`` — the field is optional; all of its columns become nullable.
- a type with a registered :class:`~httk.store.backend.codecs.ValueCodec`
  (:class:`fractions.Fraction`, :class:`~httk.core.FracScalar`,
  :class:`~httk.core.SurdScalar`, :class:`datetime.datetime`, ...) — the
  codec's columns, named by appending each suffix to the field name.
- ``Annotated[FracVector, Shape(r, c)]`` with ``r >= 1`` — a fixed-shape tensor
  stored inline: ``r*c`` float columns ``name_0 .. name_{r*c-1}`` plus one
  ``name_exact`` text column holding the canonical exact tensor text.
- ``Annotated[FracVector, Shape(0, c)]`` — variable rows in a child table
  ``<parent>_<name>``, each row ``c`` float columns plus a ``name_exact`` text
  column with the same exact encoding per row.
- ``Annotated[tuple[tuple[float, ...], ...], Shape(r, c)]`` — a float tensor
  laid out like the ``FracVector`` forms above but with no ``name_exact``
  column: the ``DOUBLE`` columns are the value (``-0.0`` is stored as
  ``0.0``). The field value must be the canonical
  ``tuple[tuple[float, ...], ...]``; ``httk.core.storage.float_matrix``
  normalises nested sequences and arrays to it. ``Unique`` is rejected on a
  float tensor, and ``KeepStored`` on any tensor field.
- ``list[T]`` / homogeneous ``tuple[T, ...]`` — a child table: scalar or
  codec-typed elements store their columns per row; storable-dataclass elements
  store one ``name_sid`` foreign-key column per row.
- ``Annotated[tuple[D, ...], Inline()]`` / ``Annotated[list[D], Inline()]`` for a
  frozen dataclass ``D`` — one child table whose rows carry ``D``'s own columns
  (derived as on a record table) after ``<parent>_sid`` and ``<name>_index``; no
  table for ``D`` and no identity of its own. Every field of ``D`` must resolve
  to a scalar, codec, or fixed-shape tensor column set (``Skip`` omits one,
  ``Indexed`` indexes its child column); references, sequences, stored
  properties, ``Unique`` and ``KeepStored`` are rejected, and of ``D``'s own
  ``__httk_storage__`` only ``identity_name`` matters (to content identity,
  not to storage). Elements cannot be ``None``.
- ``list[T | None]`` / ``tuple[T | None, ...]`` for a scalar or codec ``T`` —
  the same child table with every element column nullable; a ``None`` element
  is a row whose element columns are all NULL. Storable-dataclass elements
  cannot be ``None``.
- another storable frozen dataclass (optionally ``| None``) — a reference:
  one ``name_sid`` foreign-key column.
- ``Annotated[str, Large()]`` / ``Annotated[bytes, Large()]`` (optionally
  ``| None``) — a child table ``<parent>_<name>`` of ``bytes`` rows: the value
  (UTF-8 for ``str``) is zlib-compressed and split into chunks of at most
  64 KiB, one row each; a non-``None`` value always has at least one chunk.
  It cannot be combined with ``Indexed``, ``Unique``, ``KeepStored``,
  ``Shape``, ``Inline``, ``IdentitySkip``, ``IdentitySkipWhenNone`` or a
  ``dedup="by_value"`` class, and it cannot be queried or projected.
- ``Annotated[..., Skip()]`` — omitted from storage (the field must have a
  default so instances can be reconstructed without it).
- ``Annotated[..., IdentitySkip()]`` — stored normally but omitted from
  representation identity.
- ``Annotated[..., Related(...)]`` — relationship metadata carried on the
  resolved :class:`FieldSpec`; valid only on reference fields and on
  lists/tuples of storable classes.
- a :class:`~httk.core.storage.stored_property` — resolved like a field from its return
  annotation, flagged derived: stored and queryable, recomputed (not passed to
  ``__init__``) on reconstruction.

Optional child fields also receive a store-managed Boolean ``<field>_present``
parent column, preserving the distinction between ``None`` and an empty child
sequence.

The store layer additionally manages a ``sid`` integer primary key and a
``content_id`` text column on every table (and ``<parent>_sid`` /
``<name>_index`` columns on child tables); those never appear in
:attr:`TableSchema.fields`, and declaring a field named ``sid`` or
``content_id`` is an error.

Every derived physical name (table, child table, column, sequence) longer
than 63 characters is hash-shortened, keeping any bookkeeping suffix such as
``_sid``; names of 63 characters or less are used verbatim. A stored field
name itself longer than 63 characters is rejected.
"""

import collections.abc
import dataclasses
import hashlib
import re
import types
import typing
from typing import Annotated, Any, Final, Literal

from httk.core import FracVector
from httk.core.curation import standard_links
from httk.core.storage import (
    STORAGE_INFO_ATTRIBUTE,
    DedupPolicy,
    IdentitySkip,
    IdentitySkipWhenNone,
    Indexed,
    Inline,
    KeepStored,
    Large,
    Related,
    Shape,
    Skip,
    StorageInfo,
    StrongLink,
    Unique,
    WeakLink,
    stored_property,
)

from httk.store.backend.codecs import ScalarKind, codec_for, codec_named

__all__ = [
    "ChildTableSpec",
    "ColumnSpec",
    "FieldRole",
    "FieldSpec",
    "LinkSpec",
    "ScalarKind",
    "SchemaError",
    "TableSchema",
    "register_schema_override",
    "resolve_schema",
]

_MAX_IDENTIFIER_LENGTH: Final = 63
"""The portable identifier length limit (PostgreSQL ``NAMEDATALEN - 1``; DuckDB via SQLAlchemy)."""


def _bounded_identifier(name: str, suffix: str = "") -> str:
    """Return ``name + suffix`` unchanged when it fits in 63 UTF-8 bytes, else a deterministic shortening.

    An over-long name is truncated and given an ``_`` plus the first 8 hex
    digits of the SHA-256 of the full name, before ``suffix``, so distinct long
    names sharing a prefix stay distinct and the suffix stays recognizable.
    Every derived physical identifier passes through here (directly or via the
    helpers below); never compose one with an f-string at a use site.

    :param name: The identifier body.
    :param suffix: A bookkeeping suffix kept verbatim at the end (e.g. ``"_sid"``).
    :return: An identifier of at most ``_MAX_IDENTIFIER_LENGTH`` UTF-8 bytes.
    """
    full = f"{name}{suffix}"
    encoded = full.encode("utf-8")
    if len(encoded) <= _MAX_IDENTIFIER_LENGTH:
        return full
    digest = hashlib.sha256(encoded).hexdigest()[:8]
    budget = _MAX_IDENTIFIER_LENGTH - 9 - len(suffix.encode("utf-8"))
    # Cut on a UTF-8 character boundary: a split trailing character is dropped.
    body = encoded[:budget].decode("utf-8", "ignore")
    return f"{body}_{digest}{suffix}"


def _child_table_name(table_name: str, field: str) -> str:
    """Return the child table name of ``field`` on ``table_name``."""
    return _bounded_identifier(f"{table_name}_{field}")


def _parent_sid_column(table_name: str) -> str:
    """Return a child table's foreign-key column to its parent table ``table_name``."""
    return _bounded_identifier(table_name, "_sid")


def _index_column(field: str) -> str:
    """Return a child table's element-position column for ``field``."""
    return _bounded_identifier(field, "_index")


def _large_refusal(cls: type, field: str) -> str:
    """Return the refusal message for querying the ``Large`` field ``field`` of ``cls``."""
    return (
        f"{cls.__name__}.{field} is stored Large() and can be read only by fetching the record; "
        f"it cannot be filtered, sorted or projected"
    )


def _present_column(field: str) -> str:
    """Return the parent's presence column of the optional child ``field``."""
    return _bounded_identifier(field, "_present")


def _exact_column(field: str) -> str:
    """Return the exact-text column of ``field``."""
    return _bounded_identifier(field, "_exact")


def _sid_sequence_name(table_name: str) -> str:
    """Return the ``sid`` sequence name of ``table_name``."""
    return _bounded_identifier(table_name, "_sid_seq")


def _is_float_tensor(spec: "FieldSpec") -> bool:
    """Return whether ``spec`` is a ``Shape``-annotated float tensor (no exact column).

    A 1-D ``tuple[float, ...]`` child also has ``codec_name == "float"`` but no shape.
    """
    return spec.shape is not None and spec.codec_name == "float"


type FieldRole = Literal["scalar", "encoded", "fixed_array", "child", "reference"]
"""How a stored field maps onto the relational model."""


class SchemaError(Exception):
    """A class or field cannot be resolved into a storage schema; the message names both."""


@dataclasses.dataclass(frozen=True)
class ColumnSpec:
    """Describe one scalar column of a table.

    :param name: The column name.
    :param kind: The scalar storage kind.
    :param nullable: Whether the column accepts NULL.
    :param indexed: Whether a single-column index is requested.
    :param unique: Whether a unique index is requested.
    """

    name: str
    """The column name."""

    kind: ScalarKind
    """The scalar kind of the column."""

    nullable: bool = False
    """Whether the column accepts NULL (all columns of an optional field do)."""

    indexed: bool = False
    """Whether a single-column index is requested (:class:`~httk.core.storage.Indexed`)."""

    unique: bool = False
    """Whether a unique index is requested (:class:`~httk.core.storage.Unique`)."""


@dataclasses.dataclass(frozen=True)
class ChildTableSpec:
    """Describe the out-of-line child table backing a variable-length field.

    Only the per-element value columns are listed; the store layer adds the
    ``<parent>_sid`` foreign key and ``<name>_index`` ordering columns.

    :param table_name: The child table name.
    :param element_columns: The value columns of one element row.
    :param target: The storable element class for foreign-key rows, if any.
    :param inline: The element schema of an ``Inline`` field, if any.
    :param large: Whether the table holds the compressed chunks of a ``Large`` ``str``/``bytes`` field.
    """

    table_name: str
    """The child table name, ``<parent table>_<field>``."""

    element_columns: tuple[ColumnSpec, ...]
    """The value column(s) of one element row."""

    target: type | None = None
    """The storable element class when rows are foreign keys, else None."""

    inline: "TableSchema | None" = None
    """For an ``Inline`` field, the element dataclass's schema, else None.

    Its ``table_name`` is this child table and its ``fields`` (scalar, encoded
    and fixed-array roles only) produce :attr:`element_columns`; it has no
    store-managed columns and is never a table of its own.
    """

    large: bool = False
    """True for a ``Large`` field: one ``bytes`` column of zlib-compressed chunks, joined in index order."""


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    """Describe the resolved storage shape of one stored field or property.

    :param field: The dataclass field or stored property name.
    :param python_type: The field value type after marker and optionality resolution.
    :param role: How the field maps onto the relational model.
    :param columns: The field columns in the parent table.
    :param codec_name: The codec name for the field or its child elements, if any.
    :param shape: The tensor shape marker, if any.
    :param child: The child table specification, if the field has a child role.
    :param target: The referenced storable class, if any.
    :param related: The relationship marker, if any.
    :param derived: Whether the value is a stored property recomputed on reconstruction.
    :param optional: Whether the annotation permits ``None``.
    """

    field: str
    """The dataclass field (or stored property) name."""

    python_type: Any
    """The field's value type with markers and optionality stripped."""

    role: FieldRole
    """How the field maps onto the relational model."""

    columns: tuple[ColumnSpec, ...] = ()
    """The field's columns in the parent table (empty for the child role)."""

    codec_name: str | None = None
    """The value codec encoding this field (or its child elements), if any."""

    shape: Shape | None = None
    """The :class:`~httk.core.storage.Shape` marker for tensor-valued fields, if any."""

    child: ChildTableSpec | None = None
    """The child table specification for the child role, else None."""

    target: type | None = None
    """The referenced storable class for reference (and child-of-storable) fields."""

    related: Related | None = None
    """The :class:`~httk.core.storage.Related` relationship marker of the field, if any.

    Only reference fields and child fields of storable elements can carry one;
    the marker's metadata flows into the relationships an entry provider emits
    for the field.
    """

    strong_link: StrongLink | None = None
    """The :class:`~httk.core.storage.StrongLink` edge-collection marker of the field, if any.

    Carried on a child field whose element class is an edge record with the
    string fields ``label``, ``entry_type``, and ``entry_id``. It is presentation
    metadata for the serving edge (which projects the field as forward and
    reverse OPTIMADE relationships); it is deliberately excluded from the schema
    fingerprint, exactly as :class:`~httk.core.storage.StrongLink` is excluded
    from content identity.
    """

    derived: bool = False
    """True for :class:`~httk.core.storage.stored_property` values: stored and queryable,
    recomputed rather than passed to ``__init__`` on reconstruction."""

    optional: bool = False
    """True when the annotation permits ``None``; child fields also use a managed presence column."""


@dataclasses.dataclass(frozen=True)
class LinkSpec:
    """Describe one resolved weak-link declaration of a storable class.

    A weak link is a store-managed, lineage-level association living in a
    dedicated append-only link table (never in a record field), declared as a
    ``WeakLink`` in :attr:`~httk.core.storage.StorageInfo.links`. Endpoints bind
    *lineages* and always resolve to the latest revision on either side.

    :param name: The link name; namespaces the link (e.g. ``record.links.<name>``).
    :param target: The storable class this link points at.
    :param exposed_relationship: Whether the link is served through the OPTIMADE relationship facility.
    :param role: The machine-readable relationship role, if any.
    :param description: The human-readable relationship description, if any.
    :param table_name: The dedicated link table name.
    """

    name: str
    """The link name, namespacing it under the source class's ``links``."""

    target: type
    """The storable class the link points at."""

    exposed_relationship: bool
    """Whether the link is served through the OPTIMADE relationship facility."""

    role: str | None
    """The machine-readable relationship role, if any."""

    description: str | None
    """The human-readable relationship description, if any."""

    table_name: str
    """The dedicated link table name, ``_httk_link_<source table>__<target table>__<name>``.

    Hash-shortened to the portable 63-character identifier limit when longer;
    never parse it back into its parts.
    """


@dataclasses.dataclass(frozen=True)
class TableSchema:
    """Describe the resolved relational schema of one storable class.

    :param cls: The storable dataclass resolved into this schema.
    :param table_name: The table name used for the class.
    :param fields: The stored fields and properties.
    :param composite_indexes: The resolved composite index declarations.
    :param dedup: The deduplication policy applied on save.
    :param links: The resolved weak-link declarations.
    """

    cls: type
    """The storable dataclass this schema was resolved from."""

    table_name: str
    """The table name (:attr:`~httk.core.storage.StorageInfo.storage_name` or the snake-cased class name)."""

    fields: tuple[FieldSpec, ...]
    """The stored fields, dataclass fields first (in declaration order), then stored properties.

    The store-managed ``sid`` and ``content_id`` columns are not fields and do
    not appear here.
    """

    composite_indexes: tuple[tuple[str, ...], ...]
    """The :attr:`~httk.core.storage.StorageInfo.indexes` declarations, resolved to column names."""

    dedup: DedupPolicy
    """The deduplication policy applied when instances are saved."""

    links: tuple[LinkSpec, ...] = ()
    """The class's resolved :attr:`~httk.core.storage.StorageInfo.links` weak-link declarations.

    Each declaration is resolved to a :class:`LinkSpec`: names are unique, valid
    identifiers that do not collide with field or reserved names, and each is
    assigned its dedicated link table name.
    """

    def field(self, name: str) -> FieldSpec:
        """Return the field specification named ``name``.

        :param name: The stored field or property name.
        :return: The matching field specification.
        :raises httk.store.backend.schema.SchemaError: If no stored field has that name.
        """
        for spec in self.fields:
            if spec.field == name:
                return spec
        raise SchemaError(f"{self.cls.__name__} has no stored field named {name!r}")

    def referenced_classes(self) -> tuple[type, ...]:
        """Return the distinct referenced storable classes in field order.

        :return: The referenced classes without duplicates.
        """
        seen: list[type] = []
        for spec in self.fields:
            if spec.target is not None and spec.target not in seen:
                seen.append(spec.target)
        return tuple(seen)


_RESERVED_FIELD_NAMES: Final = frozenset(
    {"sid", "content_id", "_httk_role", "store_timestamp", "logical_id", "alt_id", "alt_kind", "links"}
)

_SCALAR_KINDS: Final[dict[type, ScalarKind]] = {
    int: "int",
    str: "str",
    bool: "bool",
    bytes: "bytes",
}

_SNAKE_BOUNDARY_1: Final = re.compile(r"(.)([A-Z][a-z]+)")
_SNAKE_BOUNDARY_2: Final = re.compile(r"([a-z0-9])([A-Z])")

_schema_cache: dict[tuple[type, StorageInfo | None], TableSchema] = {}
_schema_overrides: dict[type, StorageInfo] = {}
_in_progress: set[type] = set()


def snake_case(name: str) -> str:
    """Convert a class name to its default acronym-aware table name.

    :param name: The class name to convert.
    :return: The lower-case snake-cased name.
    """
    return _SNAKE_BOUNDARY_2.sub(r"\1_\2", _SNAKE_BOUNDARY_1.sub(r"\1_\2", name)).lower()


def register_schema_override(cls: type, info: StorageInfo) -> None:
    """Register an external :class:`~httk.core.storage.StorageInfo` for a class that cannot declare one.

    The registered info is used by :func:`resolve_schema` whenever no explicit
    ``override`` argument is passed, and takes precedence over a
    ``__httk_storage__`` declaration on the class itself.

    :param cls: The storable class whose schema should be overridden.
    :param info: The external storage information to register.
    :return: None.
    """
    _schema_overrides[cls] = info


def resolve_schema(cls: type, *, override: StorageInfo | None = None) -> TableSchema:
    """Resolve (and cache) the :class:`~httk.store.backend.schema.TableSchema` of a storable dataclass.

    The effective :class:`~httk.core.storage.StorageInfo` is, in order of precedence:
    the explicit ``override`` argument, an info registered via
    :func:`register_schema_override`, the class's own ``__httk_storage__``
    attribute, or defaults. Results are cached per ``(class, effective
    override)``, so repeated calls return the same :class:`~httk.store.backend.schema.TableSchema` object.
    Reference cycles (a class referencing itself, or mutually referencing
    classes) are allowed and resolve without recursion loops.

    :param cls: The storable class to resolve.
    :param override: External storage information taking precedence over declarations.
    :return: The cached resolved table schema.
    :raises httk.store.backend.schema.SchemaError: If the class is not a frozen dataclass or one of its
        fields cannot be resolved; the diagnostic names the class and field.
    """
    row_base = getattr(cls, "__httk_row_base__", None)
    if row_base is not None:
        return resolve_schema(row_base, override=override)
    effective = override if override is not None else _schema_overrides.get(cls)
    key = (cls, effective)
    cached = _schema_cache.get(key)
    if cached is not None:
        return cached

    if not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
        raise SchemaError(f"{getattr(cls, '__name__', cls)!r} is not a dataclass; storable classes are dataclasses")
    if not typing.cast(Any, cls).__dataclass_params__.frozen:
        raise SchemaError(
            f"{cls.__name__} is not a frozen dataclass; storable classes are immutable records "
            f"(declare it with @dataclass(frozen=True))"
        )

    _in_progress.add(cls)
    try:
        schema = _build_schema(cls, effective)
    finally:
        _in_progress.discard(cls)
    _schema_cache[key] = schema
    return schema


def _build_schema(cls: type, override: StorageInfo | None) -> TableSchema:
    info = override if override is not None else getattr(cls, STORAGE_INFO_ATTRIBUTE, None)
    if info is None:
        info = StorageInfo()
    table_name = _bounded_identifier(info.storage_name if info.storage_name is not None else snake_case(cls.__name__))

    hints = typing.get_type_hints(cls, include_extras=True)
    specs: list[FieldSpec] = []
    for field in dataclasses.fields(cls):
        has_default = field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING
        spec = _resolve_field(cls, table_name, field.name, hints[field.name], derived=False, has_default=has_default)
        if spec is not None:
            specs.append(spec)

    field_names = {spec.field for spec in specs}
    for name, prop in _stored_properties(cls):
        if name in field_names:
            raise SchemaError(f"{cls.__name__}.{name} is both a dataclass field and a stored property")
        spec = _resolve_field(
            cls, table_name, name, _property_annotation(cls, name, prop), derived=True, has_default=True
        )
        if spec is not None:
            specs.append(spec)
            field_names.add(name)

    if info.dedup == "by_value":
        for spec in specs:
            if spec.child is not None and spec.child.large:
                raise SchemaError(
                    f"{cls.__name__}.{spec.field}: a Large field cannot be part of a dedup='by_value' class; "
                    f"by-value matching compares parent columns only"
                )
    composite_indexes = _resolve_composite_indexes(cls, info, specs)
    declared_names = {field.name for field in dataclasses.fields(cls)}
    declared_names.update(name for name, _prop in _stored_properties(cls))
    for spec in specs:
        if spec.role == "child" and spec.optional and _present_column(spec.field) in declared_names:
            raise SchemaError(
                f"{cls.__name__}.{spec.field}_present collides with the store-managed presence column "
                f"for optional child field {spec.field!r}"
            )
    declared_links = {link.name for link in info.links}
    implicit = tuple(
        link for link in standard_links(cls) if link.name not in declared_links and link.name not in declared_names
    )
    links = _resolve_links(cls, table_name, info.links + implicit, specs)
    return TableSchema(
        cls=cls,
        table_name=table_name,
        fields=tuple(specs),
        composite_indexes=composite_indexes,
        dedup=info.dedup,
        links=links,
    )


def _storage_name_of(cls: type) -> str:
    """The target's table/collection storage name, derived without resolving its schema.

    This mirrors the storage-name derivation :func:`resolve_schema` applies to a
    class itself (registered override, then a ``__httk_storage__`` declaration,
    then the snake-cased class name), reading only ``storage_name`` so that
    self-referential and mutually-linked declarations cannot recurse. Deep
    target storability is validated at store-declaration time, not here.
    """
    row_base = getattr(cls, "__httk_row_base__", None)
    if row_base is not None:
        cls = row_base
    info = _schema_overrides.get(cls)
    if info is None:
        info = getattr(cls, STORAGE_INFO_ATTRIBUTE, None)
    if info is not None and info.storage_name is not None:
        return _bounded_identifier(info.storage_name)
    return _bounded_identifier(snake_case(cls.__name__))


def _resolve_links(
    cls: type, table_name: str, links: tuple[WeakLink, ...], specs: list[FieldSpec]
) -> tuple[LinkSpec, ...]:
    """Resolve declared weak links: unique names not colliding with fields/reserved names, table names assigned."""
    field_names = {spec.field for spec in specs}
    seen: set[str] = set()
    resolved: list[LinkSpec] = []
    for link in links:
        name = link.name
        if name in seen:
            raise SchemaError(f"{cls.__name__}: weak-link name {name!r} is declared more than once")
        if name in field_names:
            raise SchemaError(f"{cls.__name__}: weak-link name {name!r} collides with a stored field name")
        if name in _RESERVED_FIELD_NAMES:
            raise SchemaError(f"{cls.__name__}: weak-link name {name!r} is reserved for store-managed use")
        if not isinstance(link.target, type) or not dataclasses.is_dataclass(link.target):
            raise SchemaError(f"{cls.__name__}: weak-link {name!r} target {link.target!r} is not a storable dataclass")
        seen.add(name)
        target_table = _storage_name_of(link.target)
        resolved.append(
            LinkSpec(
                name=name,
                target=link.target,
                exposed_relationship=link.exposed_relationship,
                role=link.role,
                description=link.description,
                table_name=_bounded_identifier(f"_httk_link_{table_name}__{target_table}__{name}"),
            )
        )
    return tuple(resolved)


def _stored_properties(cls: type) -> list[tuple[str, stored_property]]:
    """The class's stored properties in definition order, nearest override first per name."""
    found: dict[str, stored_property] = {}
    for klass in cls.__mro__:
        for name, attribute in vars(klass).items():
            if isinstance(attribute, stored_property) and name not in found:
                found[name] = attribute
    return list(found.items())


def _property_annotation(cls: type, name: str, prop: stored_property) -> Any:
    if prop.fget is None:
        raise SchemaError(f"{cls.__name__}.{name}: stored_property has no getter")
    hints = typing.get_type_hints(prop.fget, include_extras=True)
    if "return" not in hints:
        raise SchemaError(f"{cls.__name__}.{name}: stored_property getter needs a return annotation")
    return hints["return"]


def _resolve_field(
    cls: type,
    table_name: str,
    name: str,
    annotation: Any,
    *,
    derived: bool,
    has_default: bool,
    inline_element: bool = False,
) -> FieldSpec | None:
    if name in _RESERVED_FIELD_NAMES:
        raise SchemaError(
            f"{cls.__name__}.{name}: the field names {sorted(_RESERVED_FIELD_NAMES)} are reserved for "
            f"store-managed columns"
        )

    base = annotation
    optional = False
    indexed = False
    unique = False
    shape: Shape | None = None
    skipped = False
    related: Related | None = None
    strong_link: StrongLink | None = None
    keep_stored = False
    inline = False
    large = False
    identity_skipped = False
    while True:
        origin = typing.get_origin(base)
        if origin is Annotated:
            arguments = typing.get_args(base)
            for marker in arguments[1:]:
                if isinstance(marker, Indexed):
                    indexed = True
                elif isinstance(marker, Unique):
                    unique = True
                elif isinstance(marker, Skip):
                    skipped = True
                elif isinstance(marker, Shape):
                    shape = marker
                elif isinstance(marker, Related):
                    related = marker
                elif isinstance(marker, KeepStored):
                    keep_stored = True
                elif isinstance(marker, StrongLink):
                    strong_link = marker
                elif isinstance(marker, Inline):
                    inline = True
                elif isinstance(marker, Large):
                    large = True
                elif isinstance(marker, IdentitySkip | IdentitySkipWhenNone):
                    identity_skipped = True
            base = arguments[0]
            continue
        if origin is typing.Union or origin is types.UnionType:
            arguments = typing.get_args(base)
            others = tuple(argument for argument in arguments if argument is not types.NoneType)
            if len(others) == len(arguments):
                raise SchemaError(f"{cls.__name__}.{name}: union types are not storable (only 'X | None')")
            if len(others) != 1:
                raise SchemaError(f"{cls.__name__}.{name}: only unions of one type with None are storable")
            optional = True
            base = others[0]
            continue
        break

    if skipped:
        if related is not None:
            raise SchemaError(f"{cls.__name__}.{name}: a Skip'd field is not stored and cannot carry a Related marker")
        if strong_link is not None:
            raise SchemaError(
                f"{cls.__name__}.{name}: a Skip'd field is not stored and cannot carry a StrongLink marker"
            )
        if not derived and not has_default:
            raise SchemaError(
                f"{cls.__name__}.{name}: a Skip'd field must have a default so instances can be "
                f"reconstructed without it"
            )
        return None
    if inline_element and (unique or keep_stored):
        raise SchemaError(
            f"{cls.__name__}.{name}: Unique and KeepStored do not apply to a field of an Inline element; "
            f"inline rows have no identity of their own"
        )
    if inline_element and inline:
        # Refused before resolving, so recursive (Node -> Node) and mutual element classes cannot loop.
        raise SchemaError(f"{cls.__name__}.{name}: an Inline element cannot itself hold an Inline field")
    if inline and (indexed or unique or keep_stored):
        raise SchemaError(
            f"{cls.__name__}.{name}: Indexed, Unique and KeepStored do not apply to an Inline field; "
            f"mark the element class's fields instead"
        )

    if large and (indexed or unique or keep_stored or identity_skipped or shape is not None or inline):
        raise SchemaError(
            f"{cls.__name__}.{name}: Large does not combine with Indexed, Unique, KeepStored, Shape, Inline, "
            f"IdentitySkip or IdentitySkipWhenNone; a Large value is stored only as compressed chunks"
        )

    spec = _resolve_unwrapped_field(
        cls, table_name, name, base, shape, optional, indexed, unique, derived, inline, large
    )
    if keep_stored and spec.shape is not None:
        raise SchemaError(f"{cls.__name__}.{name}: KeepStored does not apply to a Shape-annotated tensor field")
    if related is not None:
        if spec.role != "reference" and not (spec.role == "child" and spec.target is not None):
            raise SchemaError(
                f"{cls.__name__}.{name}: a Related marker applies only to a storable-class reference "
                f"field or a list/tuple of storable classes, not to a {spec.role!r} field"
            )
        spec = dataclasses.replace(spec, related=related)
    if strong_link is not None:
        _validate_strong_link(cls, name, spec)
        spec = dataclasses.replace(spec, strong_link=strong_link)
    return spec


_STRONG_LINK_EDGE_FIELDS: Final = ("label", "entry_type", "entry_id")


def _validate_strong_link(cls: type, name: str, spec: FieldSpec) -> None:
    """Validate that a StrongLink-annotated field is a tuple of edge records.

    :param cls: The declaring storable class (named in error messages).
    :param name: The field name (named in error messages).
    :param spec: The resolved field spec of the annotated field.
    :raises SchemaError: If the field is not a child field of a storable (or
        ``Inline``) element class exposing the string edge fields ``label``,
        ``entry_type``, and ``entry_id``.
    """
    inline = spec.child.inline if spec.child is not None else None
    element = spec.target if inline is None else inline.cls
    if spec.role != "child" or element is None:
        raise SchemaError(
            f"{cls.__name__}.{name}: a StrongLink marker applies only to a list/tuple of edge records "
            f"(a storable element class), not to a {spec.role!r} field"
        )
    element_schema = resolve_schema(element) if inline is None else inline
    for edge_field in _STRONG_LINK_EDGE_FIELDS:
        try:
            edge_spec = element_schema.field(edge_field)
        except SchemaError:
            edge_spec = None
        if edge_spec is None or edge_spec.role != "scalar" or edge_spec.python_type is not str:
            raise SchemaError(
                f"{cls.__name__}.{name}: a StrongLink edge element class ({element.__name__}) must declare "
                f"string fields {list(_STRONG_LINK_EDGE_FIELDS)}; {edge_field!r} is missing or not a string"
            )


def _resolve_unwrapped_field(
    cls: type,
    table_name: str,
    name: str,
    base: Any,
    shape: Shape | None,
    optional: bool,
    indexed: bool,
    unique: bool,
    derived: bool,
    inline: bool = False,
    large: bool = False,
) -> FieldSpec:
    if len(name.encode("utf-8")) > _MAX_IDENTIFIER_LENGTH:
        raise SchemaError(
            f"{cls.__name__}.{name}: a stored field name longer than {_MAX_IDENTIFIER_LENGTH} UTF-8 bytes is not "
            f"a portable column name; shorten it"
        )
    if large:
        if base is not str and base is not bytes:
            raise SchemaError(f"{cls.__name__}.{name}: Large applies only to str, bytes, or 'X | None' of those")
        child = ChildTableSpec(
            table_name=_child_table_name(table_name, name), element_columns=(ColumnSpec(name, "bytes"),), large=True
        )
        return FieldSpec(field=name, python_type=base, role="child", child=child, derived=derived, optional=optional)
    origin = typing.get_origin(base)
    if inline:
        if shape is not None or origin not in (list, tuple):
            raise SchemaError(
                f"{cls.__name__}.{name}: Inline applies only to tuple[D, ...] or list[D] of a frozen dataclass D, "
                f"not to {base!r}" + (" with a Shape marker" if shape is not None else "")
            )
        return _resolve_sequence_field(cls, table_name, name, base, origin, optional, derived, inline=True)
    if shape is not None:
        return _resolve_shape_field(cls, table_name, name, base, shape, optional, indexed, unique, derived)

    kind = _SCALAR_KINDS.get(base)
    if kind is not None:
        column = ColumnSpec(name, kind, nullable=optional, indexed=indexed, unique=unique)
        return FieldSpec(
            field=name, python_type=base, role="scalar", columns=(column,), derived=derived, optional=optional
        )

    codec = codec_for(base)
    if codec is not None:
        columns = tuple(
            ColumnSpec(
                _bounded_identifier(name, suffix),
                column_kind,
                nullable=optional,
                indexed=indexed and suffix == codec.query_suffix,
                unique=unique and suffix == codec.query_suffix,
            )
            for suffix, column_kind in codec.columns
        )
        return FieldSpec(
            field=name,
            python_type=base,
            role="encoded",
            columns=columns,
            codec_name=codec.name,
            derived=derived,
            optional=optional,
        )

    if origin is list or origin is tuple:
        return _resolve_sequence_field(cls, table_name, name, base, origin, optional, derived)

    if isinstance(base, type) and issubclass(base, FracVector):
        raise SchemaError(
            f"{cls.__name__}.{name}: a FracVector field needs a Shape marker, e.g. Annotated[FracVector, Shape(3, 3)]"
        )

    if isinstance(base, type) and dataclasses.is_dataclass(base):
        _validate_target(cls, base)
        column = ColumnSpec(_bounded_identifier(name, "_sid"), "int", nullable=optional, indexed=indexed, unique=unique)
        return FieldSpec(
            field=name,
            python_type=base,
            role="reference",
            columns=(column,),
            target=base,
            derived=derived,
            optional=optional,
        )

    # A source-model dataclass may also expose a Mapping interface (for
    # example OptimadeResource).  Its concrete frozen-dataclass storage shape
    # is still the authoritative one; only non-dataclass mappings remain
    # unsupported values.
    if _is_mapping_type(base, origin):
        raise SchemaError(f"{cls.__name__}.{name}: mapping-typed fields are not storable (yet)")

    raise SchemaError(
        f"{cls.__name__}.{name}: type {base!r} is not storable; expected a scalar "
        f"(int/float/str/bool/bytes), a codec type, a Shape-annotated FracVector or float tensor, a list/tuple, "
        f"or a storable frozen dataclass"
    )


def _resolve_shape_field(
    cls: type,
    table_name: str,
    name: str,
    base: Any,
    shape: Shape,
    optional: bool,
    indexed: bool,
    unique: bool,
    derived: bool,
) -> FieldSpec:
    if base == tuple[tuple[float, ...], ...]:
        if unique:
            # ponytail: no single column carries a float tensor's identity; add a digest column if Unique is needed.
            raise SchemaError(f"{cls.__name__}.{name}: Unique does not apply to a float tensor")
        if shape.rows >= 1:
            columns = tuple(
                ColumnSpec(_bounded_identifier(name, f"_{i}"), "float", nullable=optional, indexed=indexed)
                for i in range(shape.rows * shape.cols)
            )
            return FieldSpec(
                field=name,
                python_type=base,
                role="fixed_array",
                columns=columns,
                codec_name="float",
                shape=shape,
                derived=derived,
                optional=optional,
            )
        floats = tuple(ColumnSpec(_bounded_identifier(name, f"_{i}"), "float") for i in range(shape.cols))
        child = ChildTableSpec(table_name=_child_table_name(table_name, name), element_columns=floats)
        return FieldSpec(
            field=name,
            python_type=base,
            role="child",
            codec_name="float",
            shape=shape,
            child=child,
            derived=derived,
            optional=optional,
        )
    if base is not FracVector:
        raise SchemaError(
            f"{cls.__name__}.{name}: Shape markers apply to FracVector and tuple[tuple[float, ...], ...] "
            f"fields only, got {base!r}"
        )
    if shape.rows >= 1:
        size = shape.rows * shape.cols
        # A Unique tensor is unique as a whole: only the exact column (always full text then) carries it.
        columns = tuple(
            ColumnSpec(_bounded_identifier(name, f"_{i}"), "float", nullable=optional, indexed=indexed)
            for i in range(size)
        ) + (ColumnSpec(_exact_column(name), "str", nullable=optional, indexed=indexed, unique=unique),)
        return FieldSpec(
            field=name,
            python_type=base,
            role="fixed_array",
            columns=columns,
            shape=shape,
            derived=derived,
            optional=optional,
        )
    element_columns = tuple(ColumnSpec(_bounded_identifier(name, f"_{i}"), "float") for i in range(shape.cols)) + (
        ColumnSpec(_exact_column(name), "str"),
    )
    child = ChildTableSpec(table_name=_child_table_name(table_name, name), element_columns=element_columns)
    return FieldSpec(
        field=name, python_type=base, role="child", shape=shape, child=child, derived=derived, optional=optional
    )


def _resolve_sequence_field(
    cls: type,
    table_name: str,
    name: str,
    base: Any,
    origin: type,
    optional: bool,
    derived: bool,
    *,
    inline: bool = False,
) -> FieldSpec:
    arguments = typing.get_args(base)
    if origin is tuple:
        if len(arguments) != 2 or arguments[1] is not Ellipsis:
            raise SchemaError(f"{cls.__name__}.{name}: only homogeneous variable tuples (tuple[T, ...]) are storable")
        element_type = arguments[0]
    else:
        if len(arguments) != 1:
            raise SchemaError(f"{cls.__name__}.{name}: a storable list needs exactly one element type")
        element_type = arguments[0]

    nullable = False
    if typing.get_origin(element_type) in (typing.Union, types.UnionType):
        members = typing.get_args(element_type)
        others = tuple(member for member in members if member is not types.NoneType)
        if len(others) != 1 or len(others) == len(members):
            raise SchemaError(
                f"{cls.__name__}.{name}: element type {element_type!r} is not storable; the only storable "
                f"element union is 'T | None' for a scalar or codec type T"
            )
        element_type = others[0]
        nullable = True

    if inline:
        if nullable:
            raise SchemaError(f"{cls.__name__}.{name}: Inline elements cannot be None")
        child_table = _child_table_name(table_name, name)
        element_schema = _resolve_inline_element(
            cls, name, element_type, child_table, (_parent_sid_column(table_name), _index_column(name))
        )
        child = ChildTableSpec(
            table_name=child_table,
            element_columns=tuple(column for spec in element_schema.fields for column in spec.columns),
            inline=element_schema,
        )
        return FieldSpec(field=name, python_type=base, role="child", child=child, derived=derived, optional=optional)

    codec_name: str | None = None
    target: type | None = None
    kind = _SCALAR_KINDS.get(element_type)
    if kind is not None:
        element_columns: tuple[ColumnSpec, ...] = (ColumnSpec(name, kind, nullable=nullable),)
    else:
        codec = codec_for(element_type)
        if codec is not None:
            codec_name = codec.name
            element_columns = tuple(
                ColumnSpec(_bounded_identifier(name, suffix), column_kind, nullable=nullable)
                for suffix, column_kind in codec.columns
            )
        elif isinstance(element_type, type) and dataclasses.is_dataclass(element_type):
            if nullable:
                raise SchemaError(
                    f"{cls.__name__}.{name}: storable-class elements cannot be None; 'T | None' elements "
                    f"are storable only for a scalar or codec type T"
                )
            _validate_target(cls, element_type)
            target = element_type
            element_columns = (ColumnSpec(_bounded_identifier(name, "_sid"), "int"),)
        else:
            raise SchemaError(
                f"{cls.__name__}.{name}: element type {element_type!r} is not storable; expected a "
                f"scalar, a codec type, or a storable frozen dataclass"
            )
    child = ChildTableSpec(
        table_name=_child_table_name(table_name, name), element_columns=element_columns, target=target
    )
    return FieldSpec(
        field=name,
        python_type=base,
        role="child",
        codec_name=codec_name,
        child=child,
        target=target,
        derived=derived,
        optional=optional,
    )


def _resolve_inline_element(
    cls: type, name: str, element: Any, child_table: str, bookkeeping: tuple[str, str]
) -> TableSchema:
    """Resolve the element dataclass of an Inline field into its child-row schema.

    Element fields are resolved exactly as record-table fields are; only the
    scalar, encoded and fixed-array roles are accepted. ``element``'s own
    ``__httk_storage__`` is not consulted.
    """
    where = f"{cls.__name__}.{name}"
    if not (
        isinstance(element, type)
        and dataclasses.is_dataclass(element)
        and typing.cast(Any, element).__dataclass_params__.frozen
    ):
        raise SchemaError(
            f"{where}: Inline applies only to tuple[D, ...] or list[D] of a frozen dataclass D, "
            f"got element type {element!r}"
        )
    properties = _stored_properties(element)
    if properties:
        raise SchemaError(
            f"{where}: Inline element {element.__name__} declares stored properties "
            f"{[prop for prop, _ in properties]}; inline rows store declared fields only"
        )
    hints = typing.get_type_hints(element, include_extras=True)
    specs: list[FieldSpec] = []
    for field in dataclasses.fields(element):
        has_default = field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING
        spec = _resolve_field(
            element,
            child_table,
            field.name,
            hints[field.name],
            derived=False,
            has_default=has_default,
            inline_element=True,
        )
        if spec is None:
            continue
        if spec.role not in ("scalar", "encoded", "fixed_array"):
            raise SchemaError(
                f"{where}: Inline element field {element.__name__}.{field.name} has role {spec.role!r}; inline rows "
                f"hold only scalar, codec and fixed-shape tensor fields"
            )
        for column in spec.columns:
            if column.name in bookkeeping:
                raise SchemaError(
                    f"{where}: Inline element field {element.__name__}.{field.name} column {column.name!r} collides "
                    f"with a store-managed column of child table {child_table!r}"
                )
        specs.append(spec)
    return TableSchema(cls=element, table_name=child_table, fields=tuple(specs), composite_indexes=(), dedup="none")


def _is_mapping_type(base: Any, origin: Any) -> bool:
    candidate = origin if origin is not None else base
    return isinstance(candidate, type) and issubclass(candidate, collections.abc.Mapping)


def _validate_target(cls: type, target: type) -> None:
    """Resolve a referenced storable class, tolerating reference cycles."""
    if target is cls or target in _in_progress:
        return
    resolve_schema(target)


def _resolve_composite_indexes(cls: type, info: StorageInfo, specs: list[FieldSpec]) -> tuple[tuple[str, ...], ...]:
    by_name = {spec.field: spec for spec in specs}
    resolved: list[tuple[str, ...]] = []
    for index in info.indexes:
        columns: list[str] = []
        for field_name in index:
            spec = by_name.get(field_name)
            if spec is None:
                raise SchemaError(f"{cls.__name__}: composite index names unknown field {field_name!r}")
            if spec.role == "scalar" or spec.role == "reference":
                columns.append(spec.columns[0].name)
            elif spec.role == "encoded":
                assert spec.codec_name is not None
                columns.append(_bounded_identifier(spec.field, codec_named(spec.codec_name).query_suffix))
            else:
                raise SchemaError(
                    f"{cls.__name__}: composite index field {field_name!r} has role {spec.role!r}; only "
                    f"scalar, encoded, and reference fields can be composite-indexed"
                )
        resolved.append(tuple(columns))
    return tuple(resolved)
