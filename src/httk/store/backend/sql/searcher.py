"""The query DSL: build and run searches over stored dataclasses through SQLAlchemy Core.

:class:`SqlSearcher` (obtained from :meth:`~httk.store.backend.sql.store.SqlStore.searcher`)
implements the backend-agnostic search protocols of :mod:`httk.store.query` —
:class:`~httk.store.query.Searcher`, :class:`~httk.store.query.SearchVariable`,
:class:`~httk.store.query.SearchField`, :class:`~httk.store.query.SearchExpression`
— porting the query semantics of the v1 ``httk.db`` ``FilteredCollection``
searchers onto SQLAlchemy Core:

- :meth:`SqlSearcher.variable` binds a storable class to a **fresh alias** of
  its table; two variables of the same class therefore make a self-join.
- Attribute access on a :class:`SqlVariable` follows the class's resolved
  :class:`~httk.store.backend.schema.TableSchema`: scalar and encoded fields yield a
  :class:`SqlColumn` over the field's query column; reference fields yield a
  chainable :class:`SqlReference` that compares by foreign key
  (``v.ref == other_variable`` / ``== stored_object`` / ``== None``) and, on
  further attribute access, lazily LEFT OUTER JOINs a fresh alias of the target
  table (``v.ref.doi`` chains arbitrarily deep; one join alias per reference
  path per variable); variable-length (child-table) fields LEFT OUTER JOIN the
  child table (a fresh alias per attribute access, so independent set
  predicates on one field — e.g. ``v.symbols.has_any('O') &
  v.symbols.has_any('Ca')`` — constrain independent joined rows, as in httk
  v1) and switch the searcher into grouped mode (GROUP BY the root rows); a
  child field of storable records (:class:`SqlChildRecords`) further chains
  into the element table's scalar and encoded fields (``v.sites.symbol``).
- Comparisons and set operations on columns produce :class:`SqlExpression`
  objects carrying **two** renderings — a WHERE-position clause and a
  HAVING-position clause — exactly as the v1 searcher rendered one expression
  per position. Each expression also carries **its own placement**, so
  :meth:`SqlSearcher.add` is the only way to apply one: the WHERE rendering
  always applies, and the HAVING rendering additionally applies when the
  expression is flagged :attr:`SqlExpression.post` (the for-all forms
  ``has_only`` and child-field ``is_in``, and any ``~`` over a set-derived
  subtree — see :class:`SqlExpression`'s ``__invert__``, which lets ``~``
  express "no joined row matches").
  Alongside the two renderings each expression carries the **non-aggregated
  columns its HAVING rendering references** (:attr:`SqlExpression.group_columns`), unioned
  by ``&``/``|`` and preserved by ``~``. A grouped query GROUP BYs those
  columns in addition to the root ``sid``\\ s (``SqlSearcher._grouping``, which
  both ``count()`` and iteration go through): a plain comparison reaching HAVING
  position mentions a root-table column directly, and strict dialects (DuckDB)
  reject such a column unless it is grouped, while permissive ones (SQLite)
  accept it via functional dependency on the grouped primary key. Grouping by
  it is sound for exactly that reason — one distinct value per group — and the
  same applies to the sort keys, which the same helper adds.

The neutral protocol's string matching is ``contains``/``startswith``/
``endswith`` over **literal** text; this backend renders them as SQL LIKE with
backslash as the escape character, escaping ``%`` and ``_`` in the given text
first. The LIKE rendering itself is private (``SqlColumn._like``) precisely
because pattern syntax is a dialect detail that must not leak into the
contract.

Encoded (codec) fields compare against their query column: for rationals that
is the float companion column, so SQL comparisons on them are documented
float-approximate (stored values themselves round-trip exactly). Comparison
values are encoded through the field's codec, e.g. comparing a
:class:`fractions.Fraction` field against ``Fraction(1, 3)`` compares the
float column against ``float(Fraction(1, 3))``.

Set-operation semantics (ported from the v1 ``BinaryBooleanOp._sql``,
translated to portable SQLAlchemy aggregates): in WHERE position ``has_any``
renders as ``column IN values`` while ``has_only`` renders as constant true; in
HAVING position the aggregate forms
``SUM(CASE WHEN column [NOT] IN values THEN 1 ELSE 0 END)``
compare per-group match counts. A NULL child value — the LEFT OUTER JOIN row
of a parent with no children — never satisfies ``IN`` (nor ``NOT IN``), so a
record with an empty child list matches ``has_only`` and fails ``has_any``,
the exact set semantics of the reference in-memory store.
"""

import dataclasses
from array import array
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Final, Literal, NoReturn, cast

import sqlalchemy
from httk.core.storage import resolve_storage_record
from sqlalchemy.sql import visitors

from httk.store.backend.codecs import ValueCodec, codec_named, decode_fracvector_exact
from httk.store.backend.schema import (
    FieldSpec,
    LinkSpec,
    SchemaError,
    TableSchema,
    _bounded_identifier,
    _exact_column,
    _index_column,
    _is_float_tensor,
    _large_refusal,
    _parent_sid_column,
    _present_column,
    resolve_schema,
)
from httk.store.backend.sql.mapping import (
    ALT_ID_COLUMN,
    ALT_KIND_COLUMN,
    LOGICAL_ID_COLUMN,
    RETRACTED_COLUMN,
    SID_COLUMN,
    SOURCE_LID_COLUMN,
    STORE_TIMESTAMP_COLUMN,
    TARGET_LID_COLUMN,
)
from httk.store.query import UnsupportedQueryError
from httk.store.query.protocols import SearchResult
from httk.store.store_timestamp import ns_operand_to_store_units

if TYPE_CHECKING:
    from httk.store.backend.sql.store import SqlStore
    from httk.store.query.slicer import Slicer

__all__ = [
    "SqlChildRecords",
    "SqlColumn",
    "SqlExpression",
    "SqlLinkSet",
    "SqlLinks",
    "SqlReference",
    "SqlSearcher",
    "SqlStrongLinkSet",
    "SqlVariable",
]


def _bool_clause(clause: Any) -> sqlalchemy.ColumnElement[bool]:
    """Contain the SQLAlchemy operator-return typing at one place."""
    return cast("sqlalchemy.ColumnElement[bool]", clause)


def _escape_like(text: str) -> str:
    """Escape LIKE wildcards in a literal string (backslash escape, as v1 used)."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclasses.dataclass(frozen=True, slots=True)
class _Shape:
    """How an expression uses collection-valued search objects, classified as MongoDB's ``_correlate`` does.

    A collection-valued search object is a plain list field (``v.tags``), a
    child-record traversal (``v.sites``), or a weak- or strong-link set
    (``v.links.projects``). A ``"use"`` leaf names the object one condition
    reads (``key``), and whether it *selects* elements (a positive existential
    condition) or reads the whole set (a for-all form). The selecting
    conditions of one object that can hold on one element share a merge key
    (``merge``), and ``&``/``|`` count them together, so they hold on the same
    element. A child-record traversal's element-sid conditions have a merge key
    of their own: they cannot share an element with its field conditions on
    MongoDB. ``"&"``, ``"|"`` and ``"~"`` mirror the combinators.
    """

    op: Literal["use", "&", "|", "~"]
    parts: tuple["_Shape", ...] = ()
    key: Any = None
    selects: bool = False
    merge: Any = None


_NO_USE = _Shape("use")


def _combine(op: Literal["&", "|"], left: _Shape | None, right: _Shape | None) -> _Shape | None:
    if left is None and right is None:
        return None
    return _Shape(op, (left or _NO_USE, right or _NO_USE))


def _shape_of(expression: object) -> _Shape | None:
    # Duck-typed expressions (the stored-property _SqlPredicate) read no collection-valued object.
    return getattr(expression, "_shape", None)


def _shaped(
    expression: "SqlExpression", shape: _Shape | None, and_parts: "tuple[SqlExpression, ...]" = ()
) -> "SqlExpression":
    """Attach the private collection classification to a freshly built expression."""
    expression._shape = shape
    expression._and_parts = and_parts
    return expression


def _uses(shape: _Shape, positive: bool = True) -> dict[Any, bool]:
    """Map each collection-valued object ``shape`` reads to whether it selects that object's elements."""
    if shape.op == "use":
        return {} if shape.key is None else {shape.key: positive and shape.selects}
    if shape.op == "~":
        return _uses(shape.parts[0], False)
    uses: dict[Any, bool] = {}
    for part in shape.parts:
        for key, selects in _uses(part, positive).items():
            uses[key] = uses.get(key, False) or selects
    return uses


def _merge_key(shape: _Shape | None) -> Any:
    """The merge key shared by all of ``shape``'s per-element conditions, if it consists of nothing else."""
    if shape is None:
        return None
    if shape.op == "use":
        return shape.merge
    if shape.op == "~":
        return None
    found = {_merge_key(part) for part in shape.parts}
    return found.pop() if len(found) == 1 else None


def _exists(clause: Any) -> sqlalchemy.ColumnElement[bool]:
    """``SUM(CASE WHEN clause THEN 1 ELSE 0 END) > 0``: some joined row satisfies ``clause`` (definite)."""
    return _bool_clause(sqlalchemy.func.sum(sqlalchemy.case((_bool_clause(clause), 1), else_=0)) > 0)


def _conjuncts(shape: _Shape) -> list[_Shape]:
    return [item for part in shape.parts for item in _conjuncts(part)] if shape.op == "&" else [shape]


def _reuse_error(key: Any) -> UnsupportedQueryError:
    """The refusal for one collection-valued search object used in an uncorrelatable combination."""
    if isinstance(key, SqlColumn):
        access = f"v.{cast(FieldSpec, key._spec).field}"
    else:
        access = f"v.links.{key._name if isinstance(key, SqlStrongLinkSet) else key._spec.name}"
    return UnsupportedQueryError(
        f"{cast(SqlVariable, key._variable)._cls.__name__}.{access[2:]} is used through one search object in several conditions that "
        f"SQL cannot evaluate on one element; combine its conditions with & and | only, or write {access} afresh "
        f"in each condition, as in {access}.has_any(a) & ~{access}.has_any(b)"
    )


def _check_correlation(shape: _Shape) -> None:
    """Refuse a collection-valued object used by several conjuncts when one of them selects its elements.

    Conditions taken from one collection-valued object constrain the same
    element: its per-element conditions combined with ``&``/``|`` are counted
    together (see :meth:`SqlExpression.__and__`). Mixing such a selecting
    condition with another use of the same object (a negation, a for-all form,
    an ``|`` with a root condition, or a condition that cannot share its
    element) would let the WHERE selection narrow the rows the other condition
    reads, which matches neither reading; MongoDB refuses the same
    combinations. A fresh access per condition stays supported.

    :param shape: The classified predicate tree.
    :return: None.
    :raises httk.store.query.UnsupportedQueryError: If an object is used in such a combination.
    """
    if shape.op != "&":
        for part in shape.parts:
            _check_correlation(part)
        return
    groups: list[dict[Any, bool]] = []
    merged: set[Any] = set()
    for conjunct in _conjuncts(shape):
        _check_correlation(conjunct)
        merge = _merge_key(conjunct)
        if merge is not None:
            if merge in merged:
                continue
            merged.add(merge)
        groups.append(_uses(conjunct))
    for key in {key for uses in groups for key in uses}:
        selects = [uses[key] for uses in groups if key in uses]
        if len(selects) > 1 and any(selects):
            raise _reuse_error(key)


class SqlExpression:
    """A search condition carrying both its WHERE-position and HAVING-position renderings.

    Plain comparisons render identically in both positions; the set operations
    differ (constant true/false in WHERE, aggregate match counts in HAVING).
    The combinators ``&``, ``|`` and ``~`` combine the two renderings pairwise.
    :attr:`group_columns` travels along so a grouped query can GROUP BY every
    non-aggregated column its HAVING clauses mention.

    :param where_clause: The SQL condition used in WHERE position.
    :param having_clause: The SQL condition used in HAVING position.
    :param post: Whether the HAVING condition is also applied.
    :param set_derived: Whether the condition depends on a set of joined rows.
    :param group_columns: The non-aggregated columns required by the HAVING condition.
    :param correlation_depth: The maximum outer-query correlation depth used by this condition.
    """

    __slots__ = (
        "_and_parts",
        "_shape",
        "correlation_depth",
        "group_columns",
        "having_clause",
        "post",
        "set_derived",
        "where_clause",
    )

    def __init__(
        self,
        where_clause: sqlalchemy.ColumnElement[bool],
        having_clause: sqlalchemy.ColumnElement[bool],
        *,
        post: bool = False,
        set_derived: bool = False,
        group_columns: tuple[sqlalchemy.ColumnElement[Any], ...] = (),
        correlation_depth: int = 0,
    ) -> None:
        self.where_clause = where_clause
        """The rendering applied in WHERE position (always applied)."""
        self.having_clause = having_clause
        """The rendering applied in HAVING position when :attr:`post` is set."""
        self.post = post
        """Whether :meth:`SqlSearcher.add` must *also* apply :attr:`having_clause`.

        Set when the WHERE rendering alone is incomplete, i.e. by the for-all
        forms (``has_only``, ``is_in`` on a child field) and by ``~`` over a
        set-derived subtree. Those all render WHERE as constant true, so the
        pair "WHERE plus HAVING" is never a double restriction. ``has_any``
        deliberately does **not** set it: its WHERE rendering is exact, and
        forcing it into HAVING measurably slows DuckDB down.
        """
        self.set_derived = set_derived
        """Whether this expression's truth is a property of a *set* of joined rows.

        Negating such an expression cannot be done row-by-row in WHERE
        position (no single joined row can witness "no row matches"), so
        ``__invert__`` negates the aggregate instead — see there.
        """
        self.group_columns = group_columns
        """Non-aggregated columns of :attr:`having_clause` that must be grouped by.

        Empty for the set operations (their HAVING rendering is fully
        aggregated) and for child-table comparisons (those columns *are* the
        aggregated rows); a root-table comparison contributes its own column.
        """
        self.correlation_depth = correlation_depth
        # How the condition uses child-record traversals (set by _shaped), and the flattened
        # conjuncts of a traversal-reading & chain, kept to merge its element groups.
        self._shape: _Shape | None = None
        self._and_parts: tuple[SqlExpression, ...] = ()

    def __and__(self, other: "SqlExpression") -> "SqlExpression":
        """Conjoin, merging the element conditions of one child-record traversal into one aggregate.

        The HAVING rendering of an element condition is an existential count
        over the joined element rows. Conjuncts that are element conditions of
        one traversal (see :class:`SqlChildRecords`) must hold on one element,
        so their WHERE renderings are counted together, ``SUM(CASE WHEN a AND
        b ...) > 0``, wherever they sit in the ``&`` chain (as MongoDB merges
        them into one ``$elemMatch``). Every other conjunct keeps its own,
        three-valued, HAVING rendering.
        """
        shape = _combine("&", self._shape, _shape_of(other))
        having = sqlalchemy.and_(self.having_clause, other.having_clause)
        parts: tuple[SqlExpression, ...] = ()
        if shape is not None:
            parts = (self._and_parts or (self,)) + (getattr(other, "_and_parts", ()) or (other,))
            groups: dict[Any, list[sqlalchemy.ColumnElement[bool]]] = {}
            rest: list[sqlalchemy.ColumnElement[bool]] = []
            for part in parts:
                merge = _merge_key(_shape_of(part))
                if merge is None:
                    rest.append(part.having_clause)
                else:
                    groups.setdefault(merge, []).append(part.where_clause)
            if any(len(wheres) > 1 for wheres in groups.values()):
                having = sqlalchemy.and_(*rest, *(_exists(sqlalchemy.and_(*wheres)) for wheres in groups.values()))
        return _shaped(
            SqlExpression(
                sqlalchemy.and_(self.where_clause, other.where_clause),
                having,
                post=self.post or other.post,
                set_derived=self.set_derived or other.set_derived,
                group_columns=self.group_columns + other.group_columns,
                correlation_depth=max(self.correlation_depth, other.correlation_depth),
            ),
            shape,
            parts,
        )

    def __or__(self, other: "SqlExpression") -> "SqlExpression":
        """Disjoin; two element-condition groups of one traversal count as one, as in :meth:`__and__`."""
        where = sqlalchemy.or_(self.where_clause, other.where_clause)
        merge = _merge_key(self._shape)
        return _shaped(
            SqlExpression(
                where,
                _exists(where)
                if merge is not None and merge is _merge_key(_shape_of(other))
                else sqlalchemy.or_(self.having_clause, other.having_clause),
                post=self.post or other.post,
                set_derived=self.set_derived or other.set_derived,
                group_columns=self.group_columns + other.group_columns,
                correlation_depth=max(self.correlation_depth, other.correlation_depth),
            ),
            _combine("|", self._shape, _shape_of(other)),
        )

    def __invert__(self) -> "SqlExpression":
        """Negate, aggregating first when the subtree's truth depends on a set of rows.

        For a set-derived subtree the WHERE rendering is dropped to constant
        true and only the (fully aggregated) HAVING rendering is negated: "no
        joined row matches" is not expressible per row. This deliberately gives
        up a potentially index-assisted WHERE prefilter; narrowing in WHERE
        would drop exactly the rows the aggregate must count. Conditions on one
        child-record element stay correlated under ``~`` because ``&``/``|``
        already count them as one aggregate.
        """
        shape = None if self._shape is None else _Shape("~", (self._shape,))
        if self.set_derived:
            return _shaped(
                SqlExpression(
                    sqlalchemy.true(),
                    sqlalchemy.not_(self.having_clause),
                    post=True,
                    set_derived=True,
                    group_columns=self.group_columns,
                    correlation_depth=self.correlation_depth,
                ),
                shape,
            )
        return _shaped(
            SqlExpression(
                sqlalchemy.not_(self.where_clause),
                sqlalchemy.not_(self.having_clause),
                post=self.post,
                group_columns=self.group_columns,
                correlation_depth=self.correlation_depth,
            ),
            shape,
        )


def _same(clause: Any, group_columns: tuple[sqlalchemy.ColumnElement[Any], ...] = ()) -> SqlExpression:
    """One clause serving as both renderings (every plain comparison)."""
    rendered = _bool_clause(clause)
    return SqlExpression(rendered, rendered, group_columns=group_columns)


class SqlColumn:
    """A queryable column of a search variable.

    Rich comparisons (``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``),
    ``contains``/``startswith``/``endswith``/``is_in`` and the set operations
    return :class:`SqlExpression`. Comparison values are encoded through the
    field's value codec when the field is codec-encoded, so e.g. rational
    comparisons run on the float companion column (documented approximate).
    Comparing against another :class:`SqlColumn` compares the two columns.

    :param searcher: The searcher that owns this column.
    :param element: The SQL expression represented by the column.
    :param variable: The variable containing the column, when applicable.
    :param spec: The stored field specification, when applicable.
    :param codec: The value codec, when the field is encoded.
    :param query_index: The codec-column index used for query comparisons.
    :param from_child: Whether the column comes from a child-table join.
    :param link_path: Whether the column comes from a weak-link traversal (never projectable).
    :param operand_converter: Optional conversion applied to public comparison operands.
    :param presentation_converter: Optional conversion applied to scalar output values.
    """

    _traversal: "SqlChildRecords | None" = None
    """The child-record traversal this column reads, when it is one or one of its element fields."""
    _collection: Any = None
    """The collection-valued search object this column reads one element of, if any (see ``_Shape``)."""
    _merge: Any = None
    """The merge key of this column's selecting conditions (see ``_Shape``)."""

    def __init__(
        self,
        searcher: "SqlSearcher",
        element: sqlalchemy.ColumnElement[Any],
        *,
        variable: "SqlVariable | None" = None,
        spec: FieldSpec | None = None,
        codec: ValueCodec | None = None,
        query_index: int = 0,
        from_child: bool = False,
        link_path: bool = False,
        operand_converter: Callable[[object], object] | None = None,
        presentation_converter: Callable[[object], object] | None = None,
    ) -> None:
        self._searcher = searcher
        self._element = element
        self._variable = variable
        self._spec = spec
        self._codec = codec
        self._query_index = query_index
        self._from_child = from_child
        self._link_path = link_path
        self._operand_converter = operand_converter
        self._presentation_converter = presentation_converter

    def _use(self, selects: bool) -> _Shape | None:
        if self._collection is None:
            return None
        return _Shape("use", key=self._collection, selects=selects, merge=self._merge if selects else None)

    def _of(self, collection: Any, merge: Any = None) -> "SqlColumn":
        """Mark this column as reading one element of ``collection``; return it."""
        self._collection = collection
        self._merge = collection if merge is None else merge
        return self

    def _encode(self, value: Any) -> Any:
        if _is_child_record_field(self) and (value is None or isinstance(value, SqlColumn)):
            # The outer join's NULL row of a record without elements would match `== None`, and a column operand
            # has no per-element reading; MongoDB refuses both as well.
            raise UnsupportedQueryError(
                f"a child-record element field ({cast(FieldSpec, self._spec).field}) compares only with literal values"
            )
        if isinstance(value, SqlColumn):
            if _is_child_record_field(value):
                raise UnsupportedQueryError(
                    f"a child-record element field ({cast(FieldSpec, value._spec).field}) compares only with "
                    f"literal values"
                )
            return value._element
        if self._operand_converter is not None:
            return self._operand_converter(value)
        if value is None or self._codec is None:
            return value
        if isinstance(value, self._codec.python_type):
            return self._codec.encode(value)[self._query_index]
        return value

    def _encode_set_values(self, values: tuple[Any, ...]) -> list[Any]:
        """Encode set-operation values and reject NULL members on child fields."""
        if self._from_child and any(value is None for value in values):
            raise ValueError("None is not a valid member of a child-field set operation")
        return [self._encode(value) for value in values]

    def _plain(self, clause: Any) -> SqlExpression:
        """A comparison on this column, rendered for both clause positions.

        On a **root-table** column the same clause serves both positions, and it
        must appear in GROUP BY to reach HAVING position (DuckDB rejects an
        unaggregated column there; SQLite tolerates it via functional dependency
        on the grouped primary key).

        On a **child-table** column the two positions genuinely differ, exactly
        as they do for the set operations. Row-wise, ``child.value = x`` means
        "some joined row matches" — the right reading, and what WHERE keeps. But
        that reading cannot be negated row-wise (no single joined row witnesses
        "no row matches"), and it cannot stand in HAVING position unaggregated.
        So the HAVING rendering is the aggregate existential
        ``SUM(CASE WHEN clause THEN 1 ELSE 0 END) > 0`` and the expression is
        marked :attr:`~SqlExpression.set_derived`, which makes ``~`` negate the
        aggregate: ``~(v.symbols == 'O')`` then means "no symbol is O" rather
        than "some symbol is not O", agreeing with ``~v.symbols.has_any('O')``.
        ``post`` stays unset, so an un-negated comparison still filters in WHERE
        alone and does not force grouped mode.
        """
        if not self._from_child:
            return _same(clause, (self._element,))
        return _shaped(
            SqlExpression(
                _bool_clause(clause),
                _bool_clause(self._match_count(clause) > 0),
                set_derived=True,
            ),
            self._use(True),
        )

    def _match_count(self, condition: Any) -> Any:
        """``SUM(CASE WHEN condition THEN 1 ELSE 0 END)`` — NULL rows count as 0."""
        return sqlalchemy.func.sum(sqlalchemy.case((_bool_clause(condition), 1), else_=0))

    # ------------------------------------------------------------------ comparisons

    def __eq__(self, other: object) -> SqlExpression:  # type: ignore[override]
        encoded = self._encode(other)
        if encoded is None:
            return self._plain(self._element.is_(None))
        return self._plain(self._element == encoded)

    def __ne__(self, other: object) -> SqlExpression:  # type: ignore[override]
        encoded = self._encode(other)
        if encoded is None:
            return self._plain(self._element.is_not(None))
        return self._plain(self._element != encoded)

    def __hash__(self) -> int:
        return id(self)

    def __lt__(self, other: Any) -> SqlExpression:
        return self._plain(self._element < self._encode(other))

    def __le__(self, other: Any) -> SqlExpression:
        return self._plain(self._element <= self._encode(other))

    def __gt__(self, other: Any) -> SqlExpression:
        return self._plain(self._element > self._encode(other))

    def __ge__(self, other: Any) -> SqlExpression:
        return self._plain(self._element >= self._encode(other))

    # ------------------------------------------------------------------ string matching

    def _like(self, pattern: str) -> SqlExpression:
        """SQL LIKE with backslash as the escape character (as the v1 searcher used).

        Private: LIKE syntax is this backend's own business. The neutral
        protocol only ever passes literal text, which the three public methods
        below escape before assembling their pattern.
        """
        return self._plain(self._element.like(pattern, escape="\\"))

    def contains(self, text: str) -> SqlExpression:
        """Match values containing the literal ``text`` (LIKE wildcards escaped).

        :param text: The literal text to find.
        :return: The matching SQL condition.
        """
        return self._like("%" + _escape_like(text) + "%")

    def startswith(self, prefix: str) -> SqlExpression:
        """Match values beginning with the literal ``prefix`` (LIKE wildcards escaped).

        :param prefix: The literal prefix to find.
        :return: The matching SQL condition.
        """
        return self._like(_escape_like(prefix) + "%")

    def endswith(self, suffix: str) -> SqlExpression:
        """Match values ending with the literal ``suffix`` (LIKE wildcards escaped).

        :param suffix: The literal suffix to find.
        :return: The matching SQL condition.
        """
        return self._like("%" + _escape_like(suffix))

    # ------------------------------------------------------------------ set operations

    def is_in(self, *values: Any) -> SqlExpression:
        """Membership in ``values``.

        On a root column this is plain ``column IN values``. On a *child* field
        it is the for-all reading — every child value is in ``values`` — which,
        exactly as :meth:`has_only`, is an aggregate over the group and so
        renders as constant true in WHERE position and forces the HAVING
        rendering (:attr:`SqlExpression.post`).

        Only the child form is :attr:`~SqlExpression.set_derived`: on a root
        column ``~column.is_in(...)`` is exactly ``column NOT IN values``
        row-wise, so negating it aggregate-style would switch the query into
        grouped mode for no gain.

        :param \\*values: The values to test for membership.
        :return: The membership condition.
        """
        encoded = self._encode_set_values(values)
        non_null = [value for value in encoded if value is not None]
        includes_null = len(non_null) != len(encoded)
        if self._from_child:
            # The outer join's synthetic NULL represents no child row and must
            # remain SQL-unknown: the universal HAVING form then correctly
            # treats the empty child set as a subset of every value set.
            member: sqlalchemy.ColumnElement[bool] = self._element.in_(non_null)
            if includes_null:
                member = sqlalchemy.or_(self._element.is_(None), member)
        elif non_null:
            member = self._element.in_(non_null)
            if includes_null:
                member = sqlalchemy.or_(self._element.is_(None), member)
            else:
                member = sqlalchemy.and_(self._element.is_not(None), member)
        elif includes_null:
            member = self._element.is_(None)
        else:
            member = sqlalchemy.false()
        where: sqlalchemy.ColumnElement[bool] = sqlalchemy.true() if self._from_child else _bool_clause(member)
        return _shaped(
            SqlExpression(
                where,
                _bool_clause(self._match_count(sqlalchemy.not_(member)) == 0),
                post=self._from_child,
                set_derived=self._from_child,
            ),
            self._use(False),
        )

    def has(self, value: Any) -> SqlExpression:
        """Match a child collection containing ``value``.

        :param value: The child value to find.
        :return: The matching SQL condition.
        """
        return self.has_any(value)

    def has_any(self, *values: Any) -> SqlExpression:
        """Some child value is in ``values``: WHERE ``IN``; HAVING a positive match count.

        The WHERE rendering is exact, so this does not set
        :attr:`SqlExpression.post` — pushing it into HAVING as well is a
        measured DuckDB slowdown for no semantic gain. It is nonetheless
        set-derived, so ``~`` negates the aggregate.

        :param \\*values: The values of which at least one child must match.
        :return: The matching SQL condition.
        """
        members: Any = (
            values[0]
            if len(values) == 1 and isinstance(values[0], sqlalchemy.SelectBase)
            else self._encode_set_values(values)
        )
        member = self._element.in_(members)
        return _shaped(
            SqlExpression(
                _bool_clause(member),
                _bool_clause(self._match_count(member) > 0),
                set_derived=True,
            ),
            self._use(True),
        )

    def has_only(self, *values: Any) -> SqlExpression:
        """Every child value is in ``values``: constant true in WHERE, zero outsiders in HAVING.

        A record with no child rows at all satisfies this (its single LEFT
        OUTER JOIN row is NULL, which never matches ``NOT IN``) — the empty
        set is a subset of any value set.

        :param \\*values: The complete set of allowed child values.
        :return: The condition requiring every child value to match.
        """
        if not values:
            # An empty allowed set: only the empty collection is a subset of it.
            # ``notin_([])`` renders constant true, which would wrongly count the
            # LEFT-JOIN NULL row of a no-children/no-links source as an outsider;
            # ``IS NOT NULL`` instead counts only real values, so a source with
            # no rows matches (vacuous truth) and any populated one fails.
            outside: sqlalchemy.ColumnElement[bool] = self._element.is_not(None)
        else:
            members: Any = (
                values[0]
                if len(values) == 1 and isinstance(values[0], sqlalchemy.SelectBase)
                else self._encode_set_values(values)
            )
            outside = self._element.notin_(members)
        return _shaped(
            SqlExpression(
                sqlalchemy.true(),
                _bool_clause(self._match_count(outside) == 0),
                post=True,
                set_derived=True,
            ),
            self._use(False),
        )

    def __getattr__(self, name: str) -> NoReturn:
        """Refuse to chain: this column holds a value, not a reference.

        The :class:`~httk.store.query.SearchField` contract allows attribute
        access because a field *may* refer to another record (see
        :class:`SqlReference`); a plain value column cannot, and says so rather
        than letting the default lookup failure suggest a typo in the method
        name.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(
            f"{self._element.name!r} holds a value, not a reference to another record, "
            f"so {name!r} cannot be looked up through it"
        )


class SqlChildRecords(SqlColumn):
    """A child field holding storable records (``v.sites``), chainable into the element fields.

    As a column it is the link table's element-sid column, so comparisons and
    the set operations match stored element records exactly as on any child
    field. Attribute access (``v.sites.symbol``) LEFT OUTER JOINs the element
    table once per traversal object and yields a child column of that table.
    Columns taken from one traversal object therefore share the element row:
    ``site = v.sites`` then ``(site.symbol == 'Cl') & (site.x > 0.4)`` needs
    one site satisfying both. A fresh ``v.sites`` access is independent.
    Scalar and encoded element fields chain; reference, child and tensor
    element fields raise :class:`~httk.store.query.UnsupportedQueryError`.

    An ``Inline`` field's rows are the elements: its
    element fields are columns of the one child-table alias, and the field
    itself, having no element identity, refuses comparisons and set operations.

    :param searcher: The searcher that owns this column.
    :param element: The link table's element-sid column (an inline field's index column).
    :param variable: The variable owning the child field.
    :param spec: The stored child field specification.
    :param inline_alias: The joined child-table alias of an Inline field, else None.
    """

    def __init__(
        self,
        searcher: "SqlSearcher",
        element: sqlalchemy.ColumnElement[Any],
        *,
        variable: "SqlVariable",
        spec: FieldSpec,
        inline_alias: sqlalchemy.FromClause | None = None,
    ) -> None:
        super().__init__(searcher, element, variable=variable, spec=spec, from_child=True)
        self._target_alias: sqlalchemy.FromClause | None = inline_alias
        self._inline = inline_alias is not None
        self._traversal = self
        # Element-sid conditions share an element with each other, not with field conditions (MongoDB reads
        # them from different arrays), so they get a merge key of their own.
        self._of(self, object())

    def _use(self, selects: bool) -> _Shape | None:
        if self._inline:
            spec = cast(FieldSpec, self._spec)
            raise UnsupportedQueryError(
                f"{cast('SqlVariable', self._variable)._cls.__name__}.{spec.field} is an Inline field whose "
                f"elements have no identity; query an element field instead, as in v.{spec.field}.<field> == value"
            )
        return super()._use(selects)

    def __getattr__(self, name: str) -> SqlColumn:  # type: ignore[override]
        if name.startswith("_"):
            raise AttributeError(name)
        variable, spec = cast("SqlVariable", self._variable), cast(FieldSpec, self._spec)
        assert spec.child is not None
        if spec.child.inline is not None:
            schema = spec.child.inline
        else:
            assert spec.target is not None
            schema = resolve_schema(spec.target)
        try:
            element_spec = schema.field(name)
        except SchemaError:
            raise AttributeError(
                f"{schema.cls.__name__} has no stored field {name!r} to query through "
                f"{variable._cls.__name__}.{spec.field}"
            ) from None
        if element_spec.role not in ("scalar", "encoded"):
            raise UnsupportedQueryError(
                f"child-record chaining reaches only scalar and encoded fields; {schema.cls.__name__}.{name} "
                f"is a {element_spec.role} field"
            )
        if self._target_alias is None:
            # No as_of (store_timestamp) filter: element rows are stored with or before their parent row.
            self._target_alias = self._searcher._store._table(schema.table_name).alias()
            variable._joins.append(
                (self._target_alias, _bool_clause(self._target_alias.c[SID_COLUMN] == self._element), None)
            )
        if element_spec.role == "scalar":
            column = SqlColumn(
                self._searcher,
                self._target_alias.c[element_spec.columns[0].name],
                variable=variable,
                spec=element_spec,
                from_child=True,
            )
        else:
            assert element_spec.codec_name is not None
            codec = codec_named(element_spec.codec_name)
            column = SqlColumn(
                self._searcher,
                self._target_alias.c[_bounded_identifier(element_spec.field, codec.query_suffix)],
                variable=variable,
                spec=element_spec,
                codec=codec,
                query_index=_query_index(codec),
                from_child=True,
            )
        column._traversal = self
        return column._of(self)


_INLINE_OUTPUT_REFUSAL: Final = (
    "a field of child records is variable-length and cannot be a scalar output or sort key; child-record "
    "traversals are usable only as search predicates, so project the variable and read its records instead"
)
"""The refusal of projecting or sorting by an ``Inline`` field itself (MongoDB's wording)."""


def _is_inline_traversal(value: object) -> bool:
    """Whether ``value`` is an ``Inline`` field itself (``v.sites``), not one of its element fields."""
    return isinstance(value, SqlChildRecords) and value._inline


def _is_child_record_field(column: SqlColumn) -> bool:
    """Whether ``column`` is a chained element field (``v.sites.symbol``): one value per element row."""
    return column._traversal is not None and column._traversal is not column


class SqlReference:
    """A reference (foreign key) field of a search variable, chainable into the target.

    Supports ``== other_variable`` (join condition), ``== stored_object``
    (the object must be known to the store), and ``== None`` (no referent);
    ``!=`` gives the negated forms. The set operations (``has_any``/``has_only``)
    treat the reference as the (at most one-element) set of its referent,
    rendering directly over the foreign-key column (WHERE-position ``IN``);
    their values are stored instances or raw sids (:class:`int`, as returned
    by :meth:`~httk.store.backend.sql.store.SqlStore.save`). Attribute access LEFT OUTER
    JOINs the target class's table (once per reference path per variable) and
    delegates to the joined sub-variable, so chains like ``v.ref.doi`` — or
    deeper — work and repeated access hits the same join alias.

    :param variable: The query variable containing the reference.
    :param spec: The stored field specification for the reference.
    """

    def __init__(self, variable: "SqlVariable", spec: FieldSpec) -> None:
        self._variable = variable
        self._spec = spec

    @property
    def _fk(self) -> sqlalchemy.ColumnElement[Any]:
        return self._variable._alias.c[self._spec.columns[0].name]

    def _target_sid(self, other: Any) -> int:
        assert self._spec.target is not None
        sid = self._variable._searcher._store.sid_of(other, as_record=self._spec.target)
        if sid is None:
            raise ValueError(
                f"the {type(other).__name__} instance compared against "
                f"{self._variable._cls.__name__}.{self._spec.field} has not been stored or fetched "
                f"through this store"
            )
        return sid

    def __eq__(self, other: object) -> SqlExpression:  # type: ignore[override]
        # The foreign key lives on the (root or reference-joined) parent row, so
        # it is one value per group and safe — and, on DuckDB, necessary — to
        # GROUP BY when this comparison reaches HAVING position.
        if isinstance(other, SqlVariable):
            return _same(self._fk == other._alias.c[SID_COLUMN], (self._fk,))
        if other is None:
            return _same(self._fk.is_(None), (self._fk,))
        return _same(self._fk == self._target_sid(other), (self._fk,))

    def __ne__(self, other: object) -> SqlExpression:  # type: ignore[override]
        if isinstance(other, SqlVariable):
            return _same(self._fk != other._alias.c[SID_COLUMN], (self._fk,))
        if other is None:
            return _same(self._fk.is_not(None), (self._fk,))
        return _same(self._fk != self._target_sid(other), (self._fk,))

    def __hash__(self) -> int:
        return id(self)

    # ------------------------------------------------------------------ set operations

    def _fk_column(self) -> SqlColumn:
        return SqlColumn(self._variable._searcher, self._fk)

    def _sid_value(self, value: Any) -> Any:
        """Accept a stored sid, a correlated sid subquery, or a target record."""
        if isinstance(value, (int, sqlalchemy.ClauseElement)):
            return value
        return self._target_sid(value)

    def has(self, value: Any) -> SqlExpression:
        """Match a referent equal to ``value``.

        :param value: The stored instance or store id to match.
        :return: The matching SQL condition.
        """
        return self._fk_column().has(self._sid_value(value))

    def has_any(self, *values: Any) -> SqlExpression:
        """Match a referent among ``values`` through the foreign key.

        :param \\*values: The stored instances or store ids to match.
        :return: The matching SQL condition.
        """
        return self._fk_column().has_any(*[self._sid_value(value) for value in values])

    def has_only(self, *values: Any) -> SqlExpression:
        """Require the referent, when set, to be among ``values``.

        :param \\*values: The complete set of allowed stored instances or store ids.
        :return: The matching SQL condition.
        """
        return self._fk_column().has_only(*[self._sid_value(value) for value in values])

    def __getattr__(self, name: str) -> "SqlColumn | SqlReference":
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._variable._reference_variable(self._spec), name)


class SqlLinks:
    """The ``links`` namespace of a search variable: one weak link per attribute.

    Each attribute access resolves the declared :class:`~httk.store.backend.schema.LinkSpec`
    of that name and returns a **fresh** :class:`SqlLinkSet` — a new link-table
    alias every time, never memoized on ``(variable, name)``. That freshness is
    what lets AND-composed predicates on the same link constrain independent
    joined rows (so ``(v.links.p.name == 'A') & (v.links.p.name == 'B')`` is a
    HAS-ALL over two distinct linked targets, exactly as child-field predicates
    behave).

    :param variable: The query variable whose weak links this namespace exposes.
    """

    def __init__(self, variable: "SqlVariable") -> None:
        self._variable = variable

    def __getattr__(self, name: str) -> "SqlLinkSet | SqlStrongLinkSet":
        if name.startswith("_"):
            raise AttributeError(name)
        for spec in self._variable._schema.links:
            if spec.name == name:
                return SqlLinkSet(self._variable, spec)
        strong = _resolve_strong_link(self._variable, name)
        if strong is not None:
            return strong
        declared = _declared_link_names(self._variable) or "none"
        raise SchemaError(
            f"{self._variable._cls.__name__} declares no link named {name!r} (declared links: {declared})"
        )


def _strong_markers(cls: type) -> dict[str, Any]:
    from httk.store.entry_providers import strong_link_markers  # lazy: entry_providers imports the store package

    try:
        return strong_link_markers(cls)
    except TypeError:
        return {}


def _strong_owners(variable: "SqlVariable") -> list[type]:
    """The record classes whose StrongLink edges may point at ``variable``: every configured backing."""
    store = variable._searcher._store
    owners: list[type] = []
    for family in store.layout.families:
        for backing in family.records:
            if backing not in owners:
                owners.append(backing)
    if variable._cls not in owners:
        owners.append(variable._cls)
    return owners


def _declared_link_names(variable: "SqlVariable") -> str:
    names = [link.name for link in variable._schema.links]
    names += [marker.relationship for marker in _strong_markers(variable._cls).values()]
    for owner in _strong_owners(variable):
        names += [marker.reverse for marker in _strong_markers(owner).values() if marker.reverse is not None]
    return ", ".join(dict.fromkeys(names))


def _resolve_strong_link(variable: "SqlVariable", name: str) -> "SqlStrongLinkSet | None":
    """Resolve ``name`` as a forward StrongLink of the variable's class, else a reverse one pointing at it."""
    for field_name, marker in _strong_markers(variable._cls).items():
        if marker.relationship == name:
            return SqlStrongLinkSet(variable, variable._cls, field_name, marker, reverse=False)
    owners = [
        (owner, field_name, marker)
        for owner in _strong_owners(variable)
        for field_name, marker in _strong_markers(owner).items()
        if marker.reverse == name
    ]
    if len(owners) > 1:
        names = ", ".join(f"{owner.__name__}.{field}" for owner, field, _ in owners)
        raise UnsupportedQueryError(
            f"reverse strong link {name!r} is declared by several configured record classes ({names}); "
            f"searching one reverse name across several owners is not supported"
        )
    if owners:
        owner, field_name, marker = owners[0]
        return SqlStrongLinkSet(variable, owner, field_name, marker, reverse=True)
    return None


def _entry_type_name(variable: "SqlVariable", cls: type) -> str:
    """The internal entry-type name a StrongLink edge stores for records of ``cls``."""
    for family in variable._searcher._store.layout.families:
        if cls in family.records:
            internal = getattr(family.family, "type", None)
            if isinstance(internal, str):
                return internal
    declared = getattr(cls, "type", None)
    if isinstance(declared, str):
        return declared
    raise UnsupportedQueryError(
        f"{cls.__name__} is not a configured entry family record in this store, so its entry-type name for "
        f"strong-link edges is unknown"
    )


class SqlStrongLinkSet:
    """One :class:`~httk.core.storage.StrongLink` traversal from a search variable, forward or reverse.

    Strong links are record content: an edge field holding ``(label, entry_type, entry_id)``
    triples, pinned to the owning record's revision and pointing at a target entry by its
    public ``id``. Under the same ``links`` namespace as weak links, ``v.links.<relationship>``
    traverses the edges the variable's own class declares (forward), and ``v.links.<reverse>``
    traverses the edges of the configured owner class that point *at* the variable (reverse).

    Forward: the owner's child table LEFT OUTER JOINs the variable, then the edge table. Reverse:
    the edge table LEFT OUTER JOINs the variable on ``(entry_type, entry_id)``, then the child
    table and the owner table (an ``Inline`` edge field's child rows are the edge rows, so there
    the edge-table join is dropped), the owner restricted to its latest main revision (as the
    served reverse relationships are). Edge rows carry no lineage of their own, so no latest filter
    applies to them; ``as_of`` reaches a reverse owner through its ``store_timestamp``.

    Identity comparisons (``== stored_object`` / ``== target_variable``, :meth:`has_any`,
    :meth:`has_only`) compare the typed endpoint ``entry_type:entry_id`` (forward) or the
    owner's public ``id`` (reverse) through the child-style set-derived path, so ``~`` negates
    set-wise and a record with no edges satisfies ``has_only`` vacuously. Chaining into a target
    field is not available: edge targets are typed per edge, so compare against a target search
    variable instead. Edge fields themselves (``label``, ``entry_type``, ``entry_id``) chain on a
    forward traversal only, e.g. ``record.links.product_of.label == "structure"``; edge tables
    are shared between owners, so a reverse traversal rejects chaining.

    Edges name a target by its public ``id``, which every revision of the target shares: a
    target variable therefore matches all its revisions unless the searcher was opened with
    ``only_latest=True`` (or filters revisions itself). A reverse traversal restricts the owner
    to its latest main revision, while the root variable follows the searcher's own setting.

    :param variable: The query variable the traversal starts from.
    :param owner: The record class declaring the edge field.
    :param field_name: The edge field on ``owner``.
    :param marker: The StrongLink marker of that field.
    :param reverse: Whether the traversal runs from a target back to the owner.
    """

    def __init__(self, variable: "SqlVariable", owner: type, field_name: str, marker: Any, *, reverse: bool) -> None:
        self._variable = variable
        self._searcher = variable._searcher
        self._owner = owner
        self._owner_schema = resolve_schema(owner)
        self._spec = self._owner_schema.field(field_name)
        self._marker = marker
        self._reverse = reverse
        self._edge_alias: sqlalchemy.FromClause | None = None
        self._owner_alias: sqlalchemy.FromClause | None = None
        self._name = marker.reverse if reverse else marker.relationship

    def _join(self) -> sqlalchemy.FromClause:
        """Register the traversal's LEFT OUTER JOINs and grouped mode, once; return the edge alias."""
        if self._edge_alias is not None:
            return self._edge_alias
        variable = self._variable
        searcher = self._searcher
        store = searcher._store
        spec = self._spec
        assert spec.child is not None
        child = store._table(spec.child.table_name).alias()
        parent_column = child.c[_parent_sid_column(self._owner_schema.table_name)]
        # An Inline edge field's child rows are the edges; a link-layout field's reach the shared edge table.
        inline = spec.child.inline is not None
        if inline:
            edge = child
        else:
            assert spec.target is not None
            edge = store._table(resolve_schema(spec.target).table_name).alias()
        fk_column = None if inline else child.c[spec.child.element_columns[0].name]
        if not self._reverse:
            variable._joins.append((child, _bool_clause(parent_column == variable._alias.c[SID_COLUMN]), None))
            if fk_column is not None:
                variable._joins.append((edge, _bool_clause(edge.c[SID_COLUMN] == fk_column), None))
        else:
            entry_type = _entry_type_name(variable, variable._cls)
            on_edge = sqlalchemy.and_(
                _bool_clause(edge.c["entry_type"] == entry_type),
                _bool_clause(edge.c["entry_id"] == variable._alias.c["id"]),
            )
            variable._joins.append((edge, _bool_clause(on_edge), None))
            if fk_column is not None:
                variable._joins.append((child, _bool_clause(fk_column == edge.c[SID_COLUMN]), None))
            owner_table = store._table(self._owner_schema.table_name)
            owner = owner_table.alias()
            conds: list[sqlalchemy.ColumnElement[bool]] = [
                _bool_clause(owner.c[SID_COLUMN] == parent_column),
                _bool_clause(owner.c[ALT_KIND_COLUMN].is_(None)),
                searcher._latest_of_lineage_in(owner_table, owner).where_clause,
            ]
            if searcher._as_of is not None:
                as_of_units = ns_operand_to_store_units(searcher._as_of, cast(int, store.store_timestamp_resolution))
                conds.append(_bool_clause(owner.c[STORE_TIMESTAMP_COLUMN] <= as_of_units))
            variable._joins.append((owner, _bool_clause(sqlalchemy.and_(*conds)), None))
            self._owner_alias = owner
        searcher._grouped = True
        self._edge_alias = edge
        return edge

    @property
    def _target_column(self) -> "SqlColumn":
        edge = self._join()
        if self._reverse:
            assert self._owner_alias is not None
            element: sqlalchemy.ColumnElement[Any] = self._owner_alias.c["id"]
        else:
            element = _typed_endpoint(edge.c["entry_type"], edge.c["entry_id"])
        return SqlColumn(self._searcher, element, from_child=True, link_path=True)._of(self)

    def _operand(self, value: Any) -> Any:
        """Resolve an identity operand: a target/owner search variable or a stored object."""
        if isinstance(value, SqlVariable):
            if self._reverse:
                if resolve_schema(value._cls).table_name != self._owner_schema.table_name:
                    raise TypeError(
                        f"reverse strong link {self._name!r} on {self._variable._cls.__name__} expects a "
                        f"{self._owner.__name__} variable, got {value._cls.__name__}"
                    )
                return value._alias.c["id"]
            return _typed_endpoint(sqlalchemy.literal(_entry_type_name(value, value._cls)), value._alias.c["id"])
        try:
            record_type = resolve_storage_record(value)
        except TypeError:
            raise TypeError(
                f"cannot compare strong link {self._name!r} against {value!r}; compare against a stored entry "
                f"with a public id or a search variable"
            ) from None
        entry_id = getattr(value, "id", None)
        if not isinstance(entry_id, str):
            raise TypeError(f"cannot compare strong link {self._name!r} against {value!r}: it carries no public id")
        if self._reverse:
            return entry_id
        return f"{_entry_type_name(self._variable, record_type)}:{entry_id}"

    def __eq__(self, other: object) -> SqlExpression:  # type: ignore[override]
        """Match rows with an edge whose endpoint is ``other``."""
        target_column = self._target_column
        return target_column._plain(target_column._element == self._operand(other))

    def __ne__(self, other: object) -> SqlExpression:  # type: ignore[override]
        """Match rows with no edge whose endpoint is ``other`` (set-wise)."""
        return ~self.__eq__(other)

    def __hash__(self) -> int:
        return id(self)

    def has(self, value: Any) -> SqlExpression:
        """Match an edge endpoint equal to ``value``.

        :param value: The stored entry or search variable to match.
        :return: The matching SQL condition.
        """
        return self.has_any(value)

    def has_any(self, *values: Any) -> SqlExpression:
        """Match at least one edge endpoint among ``values``.

        :param \\*values: The stored entries, search variables, or a lone subquery to match.
        :return: The matching SQL condition.
        """
        return self._target_column.has_any(*[self._operand(value) for value in values])

    def has_only(self, *values: Any) -> SqlExpression:
        """Require every edge endpoint to be among ``values`` (a row with no edges matches).

        :param \\*values: The complete set of allowed stored entries, search variables, or a lone subquery.
        :return: The condition requiring every endpoint to match.
        """
        return self._target_column.has_only(*[self._operand(value) for value in values])

    def __getattr__(self, name: str) -> SqlColumn:
        if name.startswith("_"):
            raise AttributeError(name)
        if self._reverse:
            # Edge classes are shared between owners and fields (every Run side and
            # DataRecord.product_of store RunEdge rows in one table), and the reverse
            # join reaches the edge alias before the owner/field restriction, so a
            # chained edge column would match edges of any owner. Forward chaining is
            # restricted by the owner's child table and stays available.
            raise UnsupportedQueryError(
                f"edge fields chain only on a forward strong link; {self._name!r} is the reverse direction, "
                f"so compare it against an owner search variable or stored owner instead"
            )
        assert self._spec.child is not None
        edge_schema = self._spec.child.inline or resolve_schema(cast(type, self._spec.target))
        try:
            spec = edge_schema.field(name)
        except SchemaError:
            raise UnsupportedQueryError(
                f"strong link {self._name!r} edges are typed per edge, so target fields cannot be chained; "
                f"compare against a target search variable instead, or chain an edge field "
                f"({', '.join(field.field for field in edge_schema.fields)})"
            ) from None
        if spec.role != "scalar":
            raise UnsupportedQueryError(f"strong-link edge field {name!r} is not a scalar column")
        edge = self._join()
        column = SqlColumn(self._searcher, edge.c[spec.columns[0].name], from_child=True, link_path=True, spec=spec)
        return column._of(self)


def _typed_endpoint(entry_type: Any, entry_id: Any) -> sqlalchemy.ColumnElement[Any]:
    """``entry_type:entry_id`` as one comparable string, so typed endpoints join and set-compare as a unit."""
    return (
        sqlalchemy.cast(entry_type, sqlalchemy.String)
        + sqlalchemy.literal(":")
        + sqlalchemy.cast(entry_id, sqlalchemy.String)
    )


class SqlLinkSet:
    """One weak-link traversal from a search variable to the latest live-linked targets.

    Construction registers nothing: the alias, its LEFT OUTER JOIN onto the
    parent variable, and the searcher's grouped mode are created lazily by
    ``_join()``, on first use as a predicate operand — so a link set used
    only as a set-valued ``results()`` output (resolved after the query, from
    the parent's own ``logical_id``) never joins or groups the query. Once
    joined, the onclause selects the source's live, latest-of-lineage link
    rows (``source_lid == parent.logical_id AND retracted == 0 AND
    latest-of-lineage`` — plus the candidate-row ``as_of`` cutoff in the
    onclause, never in WHERE, so no-link LEFT JOIN rows survive for vacuous-truth
    forms). All link and target aliases are *always* latest-filtered: that is
    what "weak" means, and it is orthogonal to the root-variable ``only_latest``
    concern.

    Identity comparisons (``== stored_object`` / ``== target_variable``,
    :meth:`has_any`, :meth:`has_only`) run over the link row's ``target_lid``
    through the child-style set-derived path, so ``~has_any(...)`` and
    ``~(v.links.x == obj)`` negate set-wise. Attribute access chains into a
    scalar or encoded field of the *latest* target revision.

    :param variable: The query variable the link traverses from.
    :param spec: The resolved weak-link declaration.
    """

    def __init__(self, variable: "SqlVariable", spec: LinkSpec) -> None:
        self._variable = variable
        self._spec = spec
        self._searcher = variable._searcher
        self._alias: sqlalchemy.FromClause | None = None

    def _join(self) -> sqlalchemy.FromClause:
        """Register this link's LEFT OUTER JOIN and grouped mode, once.

        Idempotent, and called from every predicate entry point before the
        alias is used — so a link set that is only ever declared as a
        ``results()`` output (never predicated) registers no join at all.

        :return: The (possibly freshly created) link table alias.
        """
        if self._alias is not None:
            return self._alias
        variable = self._variable
        searcher = self._searcher
        link_table = searcher._store._table(self._spec.table_name)
        alias = link_table.alias()
        conds: list[sqlalchemy.ColumnElement[bool]] = [
            _bool_clause(alias.c[SOURCE_LID_COLUMN] == variable._alias.c[LOGICAL_ID_COLUMN]),
            _bool_clause(alias.c[RETRACTED_COLUMN] == 0),
            searcher._latest_of_lineage_in(link_table, alias).where_clause,
        ]
        self._append_as_of(conds, alias)
        variable._joins.append((alias, _bool_clause(sqlalchemy.and_(*conds)), None))
        searcher._grouped = True
        self._alias = alias
        return alias

    @property
    def _target_column(self) -> "SqlColumn":
        alias = self._join()
        return SqlColumn(self._searcher, alias.c[TARGET_LID_COLUMN], from_child=True, link_path=True)._of(self)

    def _append_as_of(self, conds: list[sqlalchemy.ColumnElement[bool]], alias: sqlalchemy.FromClause) -> None:
        """Add the candidate-row ``store_timestamp <= as_of`` cutoff to a join onclause, if set."""
        if self._searcher._as_of is not None:
            as_of_units = ns_operand_to_store_units(
                self._searcher._as_of, cast(int, self._searcher._store.store_timestamp_resolution)
            )
            conds.append(_bool_clause(alias.c[STORE_TIMESTAMP_COLUMN] <= as_of_units))

    def _operand(self, value: Any) -> Any:
        """Resolve one identity operand to a target lineage id, a lid column, or a subquery.

        A stored target resolves to its ``logical_id`` through the store; a
        target search variable to its ``logical_id`` column; a raw SQLAlchemy
        subquery passes through (for handler-supplied ``SELECT`` bodies). Any
        other value — a bare string, an unstored object — is a usage error.
        """
        if isinstance(value, SqlVariable):
            if resolve_schema(value._cls).table_name != resolve_schema(self._spec.target).table_name:
                raise TypeError(
                    f"weak link {self._spec.name!r} on {self._variable._cls.__name__} expects a "
                    f"{self._spec.target.__name__} target variable, got {value._cls.__name__}"
                )
            return value._alias.c[LOGICAL_ID_COLUMN]
        if isinstance(value, sqlalchemy.SelectBase):
            return value
        try:
            resolve_storage_record(value)
        except TypeError:
            raise TypeError(
                f"cannot compare weak link {self._spec.name!r} against {value!r}; compare against a stored "
                f"{self._spec.target.__name__}, a {self._spec.target.__name__} search variable, or chain a "
                f"target field (for example v.links.{self._spec.name}.<field> == ...)"
            ) from None
        store = self._searcher._store
        with store._read_connection() as connection:
            return store._link_target_lid(connection, self._spec, value, self._variable._cls, self._spec.name)

    def __eq__(self, other: object) -> SqlExpression:  # type: ignore[override]
        """Match sources with a live linked target whose lineage equals ``other``."""
        target_column = self._target_column
        return target_column._plain(target_column._element == self._operand(other))

    def __ne__(self, other: object) -> SqlExpression:  # type: ignore[override]
        """Match sources with no live linked target whose lineage equals ``other`` (set-wise)."""
        return ~self.__eq__(other)

    def __hash__(self) -> int:
        return id(self)

    def has(self, value: Any) -> SqlExpression:
        """Match a live linked target among ``value``.

        :param value: The stored target or target variable to match.
        :return: The matching SQL condition.
        """
        return self.has_any(value)

    def has_any(self, *values: Any) -> SqlExpression:
        """Match at least one live linked target among ``values``.

        :param \\*values: The stored targets, target variables, or a lone subquery to match.
        :return: The matching SQL condition.
        """
        return self._target_column.has_any(*[self._operand(value) for value in values])

    def has_only(self, *values: Any) -> SqlExpression:
        """Require every live linked target to be among ``values`` (a no-links source matches).

        :param \\*values: The complete set of allowed stored targets, target variables, or a lone subquery.
        :return: The condition requiring every linked target to match.
        """
        return self._target_column.has_only(*[self._operand(value) for value in values])

    def __getattr__(self, name: str) -> SqlColumn:
        if name.startswith("_"):
            raise AttributeError(name)
        target_schema = resolve_schema(self._spec.target)
        try:
            spec = target_schema.field(name)
        except SchemaError:
            if name == "links":
                raise UnsupportedQueryError(
                    f"chaining into the weak links of a weak-link target ({self._spec.target.__name__}.links) "
                    f"is not supported"
                ) from None
            raise AttributeError(
                f"{self._spec.target.__name__} has no stored field {name!r} to query through weak link "
                f"{self._spec.name!r}"
            ) from None
        if spec.role not in ("scalar", "encoded"):
            raise UnsupportedQueryError(
                f"weak-link field chaining reaches only scalar and encoded fields of the target; "
                f"{self._spec.target.__name__}.{name} is a {spec.role} field (chaining through references, "
                f"children, tensors, or nested links of a weak-link target is not supported)"
            )
        searcher = self._searcher
        link_alias = self._join()  # the link join must precede the target join in the flat list
        target_table = searcher._store._table(target_schema.table_name)
        target_alias = target_table.alias()
        conds: list[sqlalchemy.ColumnElement[bool]] = [
            _bool_clause(target_alias.c[LOGICAL_ID_COLUMN] == link_alias.c[TARGET_LID_COLUMN]),
            searcher._latest_of_lineage_in(target_table, target_alias).where_clause,
        ]
        self._append_as_of(conds, target_alias)
        # Fresh target alias per attribute access, LEFT OUTER JOINed after the
        # link alias it references (join order preserved by the flat join list).
        self._variable._joins.append((target_alias, _bool_clause(sqlalchemy.and_(*conds)), None))
        # Rebuilt child-style (from_child, empty group_columns): a multi-row link
        # join must negate set-wise and must not push target columns into GROUP BY.
        if spec.role == "scalar":
            column = SqlColumn(
                searcher, target_alias.c[spec.columns[0].name], from_child=True, link_path=True, spec=spec
            )
            return column._of(self)
        assert spec.codec_name is not None
        codec = codec_named(spec.codec_name)
        return SqlColumn(
            searcher,
            target_alias.c[_bounded_identifier(spec.field, codec.query_suffix)],
            from_child=True,
            link_path=True,
            spec=spec,
            codec=codec,
            query_index=_query_index(codec),
        )._of(self)


class SqlVariable:
    """A query variable bound to a fresh alias of a storable class's table.

    Attribute access resolves stored fields (including stored properties) into
    :class:`SqlColumn` / :class:`SqlReference` objects per the class's
    :class:`~httk.store.backend.schema.TableSchema`; ``sid`` (a reserved field name)
    yields the store-managed integer primary key column; accessing a
    variable-length (child-table) field registers a LEFT OUTER JOIN and
    switches the searcher into grouped mode. Unknown names raise
    :class:`AttributeError`;
    fixed-shape tensor fields raise :class:`~httk.store.backend.schema.SchemaError`
    (they are not queryable as a whole).

    :meth:`always_true` and :meth:`always_false` are — like ``sid`` — reserved
    names that never resolve to a stored field: they are real methods declared
    before ``__getattr__``, so no query column is involved at all.

    :param searcher: The searcher that owns this variable.
    :param cls: The storable class represented by the variable.
    :param schema: The resolved table schema for ``cls``.
    :param alias: The fresh SQL table alias bound to the variable.
    """

    def __init__(self, searcher: "SqlSearcher", cls: type, schema: TableSchema, alias: sqlalchemy.FromClause) -> None:
        self._searcher = searcher
        self._cls = cls
        self._schema = schema
        self._alias = alias
        self._joins: list[tuple[sqlalchemy.FromClause, sqlalchemy.ColumnElement[bool], SqlVariable | None]] = []
        self._reference_variables: dict[str, SqlVariable] = {}

    def always_true(self) -> SqlExpression:
        """Return a condition matching every row.

        :return: A condition that is true in both SQL positions.
        """
        return SqlExpression(sqlalchemy.true(), sqlalchemy.true())

    def always_false(self) -> SqlExpression:
        """Return a condition matching no row.

        :return: A condition that is false in both SQL positions.
        """
        return SqlExpression(sqlalchemy.false(), sqlalchemy.false())

    def __getattr__(self, name: str) -> "SqlColumn | SqlReference | SqlLinks":
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "links":
            # The weak-link namespace ('links' is a reserved field name, so it
            # never shadows a stored field); attribute access on it resolves a
            # declared link into a fresh-alias SqlLinkSet.
            return SqlLinks(self)
        if name == "sid":
            # The store-managed integer primary key ('sid' is a reserved field
            # name, so this never shadows a stored field).
            return SqlColumn(self._searcher, self._alias.c[SID_COLUMN])
        if name == LOGICAL_ID_COLUMN:
            # The store-managed lineage id ('logical_id' is a reserved field
            # name). Unlike store_timestamp it carries no unit conversion and no
            # store_timestamps=True requirement (the column is unconditional).
            return SqlColumn(self._searcher, self._alias.c[LOGICAL_ID_COLUMN], variable=self)
        if name == ALT_ID_COLUMN:
            # The store-managed alternative-group id ('alt_id' is a reserved
            # field name); like logical_id it is unconditional and unit-free.
            return SqlColumn(self._searcher, self._alias.c[ALT_ID_COLUMN], variable=self)
        if name == ALT_KIND_COLUMN:
            # The store-managed alternative kind ('alt_kind' is a reserved field
            # name); NULL on mains, a kind name on alternatives.
            return SqlColumn(self._searcher, self._alias.c[ALT_KIND_COLUMN], variable=self)
        if name == STORE_TIMESTAMP_COLUMN:
            if not self._searcher._store.store_timestamps:
                raise AttributeError("store_timestamp queries require SqlStore(store_timestamps=True)")
            return SqlColumn(
                self._searcher,
                self._alias.c[STORE_TIMESTAMP_COLUMN],
                variable=self,
                operand_converter=lambda value: ns_operand_to_store_units(
                    value, cast(int, self._searcher._store.store_timestamp_resolution)
                ),
                presentation_converter=lambda value: (
                    None
                    if value is None
                    else cast(int, value) * cast(int, self._searcher._store.store_timestamp_resolution)
                ),
            )
        for spec in self._schema.fields:
            if spec.role == "child" and spec.optional and name == f"{spec.field}_present":
                return SqlColumn(self._searcher, self._alias.c[_present_column(spec.field)])
        try:
            spec = self._schema.field(name)
        except SchemaError:
            raise AttributeError(f"{self._cls.__name__} has no stored field {name!r} to query") from None
        if spec.role == "scalar":
            return SqlColumn(self._searcher, self._alias.c[spec.columns[0].name], variable=self, spec=spec)
        if spec.role == "encoded":
            assert spec.codec_name is not None
            codec = codec_named(spec.codec_name)
            return SqlColumn(
                self._searcher,
                self._alias.c[_bounded_identifier(spec.field, codec.query_suffix)],
                variable=self,
                spec=spec,
                codec=codec,
                query_index=_query_index(codec),
            )
        if spec.role == "reference":
            return SqlReference(self, spec)
        if spec.role == "child":
            if spec.child is not None and spec.child.large:
                raise UnsupportedQueryError(_large_refusal(self._cls, spec.field))
            return self._child_column(spec)
        raise SchemaError(
            f"{self._cls.__name__}.{spec.field} is a fixed-shape tensor field and cannot be queried "
            f"as a whole (querying individual components is not implemented yet)"
        )

    def _child_column(self, spec: FieldSpec) -> SqlColumn:
        # A fresh alias per attribute access, as in httk v1: AND-composing
        # independent set predicates on one child field (the translation
        # layer's HAS ALL pattern) must constrain independent joined rows.
        assert spec.child is not None
        table = self._searcher._store._table(spec.child.table_name)
        alias = table.alias()
        onclause = _bool_clause(alias.c[_parent_sid_column(self._schema.table_name)] == self._alias.c[SID_COLUMN])
        self._joins.append((alias, onclause, None))
        self._searcher._grouped = True
        codec: ValueCodec | None = None
        if spec.child.inline is not None:
            return SqlChildRecords(
                self._searcher, alias.c[_index_column(spec.field)], variable=self, spec=spec, inline_alias=alias
            )
        if spec.target is not None:
            column_name = _bounded_identifier(spec.field, "_sid")
        elif spec.codec_name is not None and not _is_float_tensor(spec):
            codec = codec_named(spec.codec_name)
            column_name = _bounded_identifier(spec.field, codec.query_suffix)
        else:
            # Plain elements, and a tensor's first element column (FracVector or float).
            column_name = spec.child.element_columns[0].name
        if spec.target is not None:
            return SqlChildRecords(self._searcher, alias.c[column_name], variable=self, spec=spec)
        column = SqlColumn(
            self._searcher,
            alias.c[column_name],
            variable=self,
            spec=spec,
            codec=codec,
            query_index=_query_index(codec) if codec is not None else 0,
            from_child=True,
        )
        return column._of(column)

    def _reference_variable(self, spec: FieldSpec) -> "SqlVariable":
        sub = self._reference_variables.get(spec.field)
        if sub is None:
            assert spec.target is not None
            target_schema = resolve_schema(spec.target)
            alias = self._searcher._store._table(target_schema.table_name).alias()
            onclause = _bool_clause(self._alias.c[spec.columns[0].name] == alias.c[SID_COLUMN])
            sub = SqlVariable(self._searcher, spec.target, target_schema, alias)
            self._reference_variables[spec.field] = sub
            self._joins.append((alias, onclause, sub))
            if self._searcher._as_of is not None:
                self._searcher.add(cast(SqlColumn, sub.store_timestamp) <= self._searcher._as_of)
        return sub

    def _flat_joins(self) -> Iterator[tuple[sqlalchemy.FromClause, sqlalchemy.ColumnElement[bool]]]:
        for alias, onclause, sub in self._joins:
            yield alias, onclause
            if sub is not None:
                yield from sub._flat_joins()


@dataclasses.dataclass(frozen=True)
class _Output:
    """One declared output and its exact reconstruction projection.

    ``link`` is set only for a weak-link-set output: ``element`` then projects
    the source variable's own ``logical_id`` (never a joined column), and
    ``target`` stays ``None`` — resolution happens after the query, through
    :meth:`~httk.store.backend.sql.store.SqlStore._linked_by_lid`.
    """

    name: str
    element: sqlalchemy.ColumnElement[Any]
    target: type | None
    from_child: bool
    variable: SqlVariable | None = None
    spec: FieldSpec | None = None
    exact_element: sqlalchemy.ColumnElement[Any] | None = None
    codec: ValueCodec | None = None
    decoder: Any = None
    presentation_converter: Callable[[object], object] | None = None
    link: LinkSpec | None = None


class SqlSearcher:
    """One query under construction against a :class:`~httk.store.backend.sql.store.SqlStore`.

    Build the query with :meth:`variable`, :meth:`add` (AND-joined conditions,
    each placed by the expression itself), the backend-internal ``_output()``
    declaration, :meth:`add_sort`, :meth:`set_limit` (``-1`` clears the limit)
    and :meth:`add_offset` (the public :attr:`offset` attribute is readable and
    writable) and consume it through :meth:`SqlSearcher.results`. The
    backend-internal ``_output()``/``_matches()`` path (see
    :class:`~httk.store.query.protocols.BackendSearcher`) yields one
    ``SearchResult`` per match, whose
    ``values`` holds one entry per declared output — a lazy row for variable
    outputs (bypassing the identity cache), the raw column value for column outputs. :meth:`count`
    returns the number of matches, disregarding any limit and offset.

    :param store: The SQL store whose tables and connection serve the query.
    :param as_of: Optional historic cutoff in canonical timestamp form.
    :param only_latest: Whether root variables are restricted to the latest row of each lineage.
    :param only_main_alt: Whether root variables are restricted to mains (``alt_kind IS NULL``), hiding alternatives.

    An historic cutoff is injected for every root and reference variable;
    visible rows' dependencies are always visible because references only point
    at earlier-or-equal rows from the same transaction. When ``only_latest`` is
    set, every root variable is additionally restricted to rows that are the
    latest of their ``logical_id`` lineage by sid (bounded by ``as_of`` when
    given); reference/child variables stay unfiltered so pinned references may
    still resolve replaced rows.
    """

    def __init__(
        self,
        store: "SqlStore",
        *,
        as_of: object = None,
        only_latest: bool = False,
        only_main_alt: bool = True,
    ) -> None:
        self._store = store
        self._as_of = as_of
        self._only_latest = only_latest
        self._only_main_alt = only_main_alt
        self._variables: list[SqlVariable] = []
        self._where: list[SqlExpression] = []
        self._having: list[SqlExpression] = []
        self._outputs: list[_Output] = []
        self._sorts: list[tuple[SqlColumn, bool]] = []
        self._grouped = False
        self._limit: int | None = None
        self.offset: int = 0
        self._vacuous = False
        """Row offset applied when iterating; mutable (:meth:`add_offset` adds to it)."""

    def variable(self, target: type) -> SqlVariable:
        """A new query variable over ``target``'s table (a fresh alias; self-joins allowed).

        A missing table makes this variable a vacuous search; reads never
        create tables.

        :param target: The storable class whose table the variable represents.
        :return: A fresh query variable.
        """
        self._vacuous |= self._store._missing_tables_for_read((target,))
        schema = resolve_schema(target)
        alias = self._store._table(schema.table_name).alias()
        variable = SqlVariable(self, target, schema, alias)
        self._variables.append(variable)
        if self._as_of is not None:
            self.add(cast(SqlColumn, variable.store_timestamp) <= self._as_of)
        if self._only_latest:
            self.add(self._latest_of_lineage(schema, alias))
        if self._only_main_alt:
            # Root variables default to mains only; alternatives (alt_kind set)
            # are hidden unless the caller asks for them.
            self.add(_same(alias.c[ALT_KIND_COLUMN].is_(None)))
        return variable

    def _latest_of_lineage(self, schema: TableSchema, alias: sqlalchemy.FromClause) -> SqlExpression:
        """A condition restricting ``alias`` to the latest row of its lineage by sid.

        Latest is decided by ``sid`` alone (monotone), never by timestamp. When
        the searcher carries an ``as_of`` cutoff the "newer" subquery is bounded
        by that cutoff in store units, giving "latest as of T".

        :param schema: The table schema of the restricted root variable.
        :param alias: The table alias the restriction correlates against.
        :return: A WHERE-position condition true only for latest-of-lineage rows.
        """
        return self._latest_of_lineage_in(self._store._table(schema.table_name), alias)

    def _latest_of_lineage_in(self, table: sqlalchemy.Table, alias: sqlalchemy.FromClause) -> SqlExpression:
        """A condition restricting ``alias`` to the latest row of its ``logical_id`` lineage by sid.

        A correlated ``NOT EXISTS`` over a newer sibling, or, where the backend facts say the
        dialect rejects correlated subqueries in JOIN conditions (ClickHouse), the equivalent
        uncorrelated ``sid IN (SELECT max(sid) ... GROUP BY logical_id)``. That form costs a
        whole-table ``GROUP BY logical_id`` per restricted alias per query, however selective
        the rest of the query is.

        The ``newer`` sibling subquery draws from the same ``table`` — used both
        for root/reference parent tables (via :meth:`_latest_of_lineage`) and for
        weak-link and weak-link-target aliases, whose tables carry the same
        ``logical_id``/``sid`` lineage columns. When an ``as_of`` cutoff is set,
        the sibling subquery is bounded by it, giving "latest as of T".

        :param table: The table whose lineage siblings the subquery scans.
        :param alias: The table alias the restriction correlates against.
        :return: A WHERE-position condition true only for latest-of-lineage rows.
        """
        newer = table.alias()
        cutoff: list[sqlalchemy.ColumnElement[bool]] = []
        if self._as_of is not None:
            as_of_units = ns_operand_to_store_units(self._as_of, cast(int, self._store.store_timestamp_resolution))
            cutoff.append(_bool_clause(newer.c[STORE_TIMESTAMP_COLUMN] <= as_of_units))
        if self._store.backend_facts.latest_of_lineage == "max-sid-in":
            latest = (
                sqlalchemy.select(sqlalchemy.func.max(newer.c[SID_COLUMN]))
                .where(*cutoff)
                .group_by(newer.c[LOGICAL_ID_COLUMN])
            )
            return _same(_bool_clause(alias.c[SID_COLUMN].in_(latest)))
        conds: list[sqlalchemy.ColumnElement[bool]] = [
            _bool_clause(newer.c[LOGICAL_ID_COLUMN] == alias.c[LOGICAL_ID_COLUMN]),
            _bool_clause(newer.c[SID_COLUMN] > alias.c[SID_COLUMN]),
            *cutoff,
        ]
        subquery = sqlalchemy.select(sqlalchemy.literal(1)).select_from(newer).where(*conds).correlate(alias)
        return _same(~subquery.exists())

    def _output(self, variable: "SqlVariable | SqlColumn | SqlLinkSet | SqlStrongLinkSet", name: str) -> None:
        """Append an output for a reconstructed instance, a raw column value, or a link set.

        A weak-link-set output (a bare ``v.links.<name>``) yields a tuple of
        the latest live-linked targets per row, resolved after the query from
        the source row's own logical id; it registers no join, unlike
        predicate use of the same link set. Chaining into a target field
        (``v.links.<name>.<field>``) is a variable-length set predicate, not a
        projectable value, and stays rejected.

        :param variable: The query variable, column, or link set to project.
        :param name: The name exposed for the projected value.
        :return: None.
        :raises TypeError: If ``variable`` is none of a query variable, a query column, or a link set.
        :raises httk.store.query.protocols.UnsupportedQueryError: If ``variable`` chains into a link target field
            or into a field of child records.
        """
        if isinstance(variable, SqlStrongLinkSet):
            raise UnsupportedQueryError(
                f"output {name!r} projects a strong-link traversal; the edges themselves are the record's own "
                f"field, so project the variable and read that field instead"
            )
        if isinstance(variable, SqlLinkSet):
            self._outputs.append(
                _Output(
                    name,
                    variable._variable._alias.c[LOGICAL_ID_COLUMN],
                    None,
                    False,
                    variable=variable._variable,
                    link=variable._spec,
                )
            )
        elif isinstance(variable, SqlVariable):
            self._outputs.append(_Output(name, variable._alias.c[SID_COLUMN], variable._cls, False))
        elif isinstance(variable, SqlColumn):
            if _is_inline_traversal(variable):
                raise UnsupportedQueryError(_INLINE_OUTPUT_REFUSAL)
            if variable._link_path:
                # Weak-link traversals are variable-length set predicates, not
                # single-valued projections — the same rule that rejects
                # child-field projections in results().
                raise UnsupportedQueryError(
                    f"output {name!r} projects a weak-link path; weak-link traversals are usable only as "
                    f"search predicates, not as projected outputs"
                )
            if _is_child_record_field(variable):
                raise UnsupportedQueryError(
                    f"output {name!r} projects a field of child records; child-record traversals are usable "
                    f"only as search predicates, so project the variable and read its records instead"
                )
            exact_element = None
            decoder: Any = None
            if variable._spec is not None:
                spec = variable._spec
                if spec.role == "fixed_array" and _is_float_tensor(spec):
                    pass  # no exact column: results regroup the float columns themselves
                elif spec.role == "fixed_array":
                    exact_element = (
                        variable._variable._alias.c[_exact_column(spec.field)] if variable._variable else None
                    )
                    decoder = decode_fracvector_exact
                elif spec.role == "encoded":
                    exact_element = (
                        next(
                            (
                                variable._variable._alias.c[column.name]
                                for column in spec.columns
                                if column.kind == "str"
                            ),
                            None,
                        )
                        if variable._variable
                        else None
                    )
                    decoder = variable._codec.decode if variable._codec is not None else None
            self._outputs.append(
                _Output(
                    name,
                    variable._element,
                    None,
                    variable._from_child,
                    variable._variable,
                    variable._spec,
                    exact_element,
                    variable._codec,
                    decoder,
                    variable._presentation_converter,
                )
            )
        else:
            raise TypeError(
                f"_output() takes a search variable, a search column, or a link set, got {type(variable).__name__}"
            )

    def add(self, expression: SqlExpression) -> None:
        """Add a condition; all added conditions must hold.

        The expression decides its own placement: it always applies in WHERE
        position, and an expression flagged :attr:`SqlExpression.post` — a
        for-all form, or a negated set-derived subtree — additionally applies
        in HAVING position, which switches the searcher into grouped mode.

        :param expression: The condition to add to the query.
        :return: None.
        """
        self._where.append(expression)
        if expression.post:
            self._having.append(expression)
            self._grouped = True

    def add_sort(self, field: SqlColumn, descending: bool = False) -> None:
        """Append a sort key; the first-declared key is the most significant.

        NULLs sort last in both directions, on every dialect.

        :param field: The column used as the next sort key.
        :param descending: Whether the key is ordered from highest to lowest.
        :return: None.
        :raises httk.store.query.protocols.UnsupportedQueryError: If ``field`` is a weak-link path or a field of
            child records.
        """
        if _is_inline_traversal(field):
            raise UnsupportedQueryError(_INLINE_OUTPUT_REFUSAL)
        if field._link_path:
            # A weak-link traversal is a variable-length joined column; ordering
            # by it would ORDER BY an unaggregated joined column under grouped
            # mode (a dialect error or an arbitrary pick). Same rule as the
            # projection rejection in _output().
            raise UnsupportedQueryError(
                "cannot sort by a weak-link path; weak-link traversals are usable only as search predicates"
            )
        if _is_child_record_field(field):
            raise UnsupportedQueryError(
                "cannot sort by a field of child records; child-record traversals are usable only as search predicates"
            )
        self._sorts.append((field, descending))

    def _order_by(self, statement: sqlalchemy.Select[Any]) -> sqlalchemy.Select[Any]:
        """Apply the declared sort keys, each preceded by a NULLS LAST rank."""
        clickhouse = self._store._database.engine.dialect.name == "clickhousedb"
        for column, descending in self._sorts:
            element = column._element
            if clickhouse:
                from httk.store.backend.clickhouse.support import null_order_rank

                rank = null_order_rank(element, "last", dialect_name="clickhousedb")
            else:
                # A portable CASE rank, not .nulls_last(): ClickHouse and older SQLite lack it.
                rank = sqlalchemy.case((element.is_(None), 1), else_=0)
            statement = statement.order_by(rank.asc(), element.desc() if descending else element.asc())
        return statement

    def set_limit(self, limit: int) -> None:
        """Limit the number of iterated matches; a negative value clears the limit.

        :param limit: The maximum number of matches, or a negative value to clear it.
        :return: None.
        """
        self._limit = None if limit < 0 else limit

    def add_offset(self, offset: int) -> None:
        """Add to the row :attr:`offset` applied when iterating.

        :param offset: The amount to add to the current row offset.
        :return: None.
        """
        self.offset += offset

    def results(self, **outputs: Any) -> Any:
        """Freeze this search into a lazy :class:`~httk.store.backend.sql.results.SqlResultSet`.

        :param \\*\\*outputs: Optional output names mapped to query variables or columns.
        :return: The frozen lazy result plan.
        """
        from httk.store.backend.sql.results import SqlResultSet

        return SqlResultSet(self, outputs or None)

    def slicer(self, target: type) -> "Slicer":
        """A pandas-style ``[]`` indexing view over ``target`` records.

        Each terminal indexing operation runs against a fresh searcher minted
        with this searcher's ``as_of``/``only_latest``/``only_main_alt`` scope,
        so slicer operations never share filter state.

        :param target: The stored record class to index.
        :return: A slicer over ``target``.
        """
        from httk.store.query.slicer import Slicer

        def _make() -> "SqlSearcher":
            return self._store.searcher(
                as_of=self._as_of, only_latest=self._only_latest, only_main_alt=self._only_main_alt
            )

        return Slicer(_make, target)

    # ------------------------------------------------------------------ execution

    def _joined(self, variable: SqlVariable) -> sqlalchemy.FromClause:
        clause: sqlalchemy.FromClause = variable._alias
        for alias, onclause in variable._flat_joins():
            clause = clause.outerjoin(alias, onclause)
        return clause

    def _grouping(self, base: list[sqlalchemy.ColumnElement[Any]]) -> list[sqlalchemy.ColumnElement[Any]]:
        """``base`` plus every column a grouped query must additionally GROUP BY.

        Those are (a) the :attr:`SqlExpression.group_columns` of the conditions
        applied in HAVING position — a plain comparison reaching HAVING names a
        root-table column, which strict dialects (DuckDB) reject unless it is
        grouped — together with every root-variable column their HAVING
        renderings mention at all, so a condition built outside this module
        (the stored-property predicates, whose correlated subqueries also name
        root columns) never depends on declaring them; and (b) the non-child
        sort keys, which ORDER BY names for the same reason. All of these hold
        one distinct value per group (they are functionally dependent on the
        grouped root ``sid``), so grouping by them cannot split a group.

        Columns are de-duplicated by :func:`id`, never by ``==``/``in``:
        :class:`sqlalchemy.ColumnElement` overloads ``==`` to build a SQL clause
        whose ``__bool__`` raises, so a containment test would blow up here.
        """
        columns = list(base)
        seen = {id(column) for column in columns}

        def append(column: sqlalchemy.ColumnElement[Any]) -> None:
            if id(column) not in seen:
                seen.add(id(column))
                columns.append(column)

        roots = [variable._alias for variable in self._variables]
        for expression in self._having:
            for column in expression.group_columns:
                append(column)
            for node in visitors.iterate(expression.having_clause):
                if isinstance(node, sqlalchemy.ColumnClause) and any(node.table is root for root in roots):
                    append(cast("sqlalchemy.ColumnElement[Any]", node))
        for sort_column, _descending in self._sorts:
            if not sort_column._from_child:
                append(sort_column._element)
        return columns

    def _base_select(
        self,
        columns: list[sqlalchemy.ColumnElement[Any]],
        group_columns: list[sqlalchemy.ColumnElement[Any]],
    ) -> sqlalchemy.Select[Any]:
        if not self._variables:
            raise ValueError("this searcher has no query variables; call variable() first")
        shapes = [shape for shape in map(_shape_of, self._where) if shape is not None]
        if shapes:
            _check_correlation(shapes[0] if len(shapes) == 1 else _Shape("&", tuple(shapes)))
        statement = sqlalchemy.select(*columns).select_from(*[self._joined(v) for v in self._variables])
        if self._where:
            statement = statement.where(*[expression.where_clause for expression in self._where])
        if self._grouped:
            # _grouping() applies to count() and __iter__ alike, so the two can
            # never disagree about which rows form a group.
            statement = statement.group_by(*self._grouping(group_columns))
            if self._having:
                statement = statement.having(*[expression.having_clause for expression in self._having])
        return statement

    def count(self) -> int:
        """Return the number of matches, disregarding any limit and offset.

        :return: The number of matching rows, or groups for a grouped query.
        """
        if self._vacuous:
            return 0
        sids = [cast("sqlalchemy.ColumnElement[Any]", v._alias.c[SID_COLUMN]) for v in self._variables]
        statement = self._base_select(sids, sids)
        count_statement = sqlalchemy.select(sqlalchemy.func.count()).select_from(statement.subquery())
        with self._store._read_connection() as connection:
            return int(connection.execute(count_statement).scalar_one())

    def _matches(self) -> Iterator[SearchResult]:
        """Run the query; yield a ``SearchResult`` per match.

        ``values`` holds one entry per declared output (reconstructed instance
        or raw column value), ``names`` the names they were declared under.

        :return: An iterator yielding one search result per match.
        """
        if not self._outputs:
            raise ValueError("no outputs are declared; use results(name=variable)")
        if self._vacuous:
            return iter(())
        columns = [output.element for output in self._outputs]
        group_columns = [cast("sqlalchemy.ColumnElement[Any]", v._alias.c[SID_COLUMN]) for v in self._variables]
        group_columns += [output.element for output in self._outputs if output.target is None and not output.from_child]
        statement = self._base_select(columns, group_columns)
        statement = self._order_by(statement)
        if self._limit is not None:
            statement = statement.limit(self._limit)
        if self.offset > 0:
            statement = statement.offset(self.offset)
        names = tuple(output.name for output in self._outputs)
        with self._store._read_connection() as connection:
            # Materialize the match rows before reconstructing any object output:
            # reconstruction issues nested queries on this same connection, and a
            # DuckDB connection carries only one active result set, so streaming
            # the outer cursor across a nested fetch silently truncates it after
            # the first row. (Under SQLite it merely worked by accident.)
            rows: Any = connection.execute(statement).fetchall()
        if self._store._database.engine.dialect.name == "clickhousedb":
            from httk.store.backend.clickhouse.support import normalize_clickhouse_value

            rows = [
                tuple(
                    normalize_clickhouse_value(value, output.element.type) for value, output in zip(row, self._outputs)
                )
                for row in rows
            ]
        from httk.store.backend.sql.rows import RowHydrator

        object_indices = [index for index, output in enumerate(self._outputs) if output.target is not None]
        if len(object_indices) == 1:
            object_index = object_indices[0]
            match_index: array | list[tuple[Any, ...]] = array(
                "q", (int(row[object_index]) for row in rows if row[object_index] is not None)
            )
            sid_inputs: dict[int, Any] = {object_index: match_index}
        else:
            match_index = [tuple(row[index] for index in object_indices) for row in rows]
            sid_inputs = {
                index: [row[position] for row in match_index if row[position] is not None]
                for position, index in enumerate(object_indices)
            }
        hydrators = {
            index: RowHydrator(self._store, cast(type, self._outputs[index].target), sid_inputs[index])
            for index in object_indices
            if self._outputs[index].target is not None
        }

        def results() -> Iterator[SearchResult]:
            for row in rows:
                values: list[Any] = []
                for index, (output, value) in enumerate(zip(self._outputs, row, strict=True)):
                    if output.link is not None:
                        values.append(
                            ()
                            if value is None
                            else self._store._linked_by_lid(output.link, int(value), as_of=self._as_of)
                        )
                    elif output.target is None:
                        values.append(
                            output.presentation_converter(value) if output.presentation_converter is not None else value
                        )
                    elif value is None:
                        values.append(None)
                    else:
                        values.append(hydrators[index].row(int(value)))
                yield SearchResult(tuple(values), names)

        return results()


def _query_index(codec: ValueCodec) -> int:
    """The index of the codec's query column among its columns."""
    for i, (suffix, _kind) in enumerate(codec.columns):
        if suffix == codec.query_suffix:
            return i
    return 0
