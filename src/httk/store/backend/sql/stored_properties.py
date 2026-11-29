"""SQL plans for property-mapped durable entry backings.

This module translates the backend-neutral
:class:`httk.core.storage.StoredPropertyProjection` callbacks declared by one concrete
record backing into SQLAlchemy predicates.  A logical entry family supplies its
entry type and OPTIMADE definition; every backing configured for that family in
the :class:`~httk.store.backend.sql.store.SqlStore` supplies only the properties it can
actually represent.

The plan is deliberately independent of serving.  It exposes concrete-record
responses and one SQL searcher per backing, leaving a later protocol adapter to
apply public ids, merge backing result streams, and construct envelopes.
"""

import dataclasses
import datetime
import decimal
import fractions
import functools
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, cast

import sqlalchemy
from httk.core import (
    EntryTypeDefinition,
    FracVector,
    PropertyDefinition,
    apply_definition_prefix,
    known_definition_prefixes,
)
from httk.core.optimade import FilterAst, parse_optimade_filter
from httk.core.provenance import RUNS_DEFINITION_ID
from httk.core.storage import (
    QueryLiteralError,
    StoredPropertyProjection,
    ZipLiteral,
    stored_property_projections,
)
from sqlalchemy.sql.elements import Null
from sqlalchemy.sql.selectable import Exists, ScalarSelect
from sqlalchemy.sql.visitors import replacement_traverse

from httk.store.backend.codecs import ValueCodec, codec_named
from httk.store.backend.schema import (
    FieldSpec,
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
    ALT_KIND_COLUMN,
    LOGICAL_ID_COLUMN,
    SID_COLUMN,
    STORE_TIMESTAMP_COLUMN,
)
from httk.store.backend.sql.optimade import (
    _related_id_has_handlers,
    _weak_link_id_has_handlers,
)
from httk.store.backend.sql.provenance_edges import (
    StrongLinkFamily,
    edge_public_id_in,
    edge_rows,
    latest_main_condition,
    strong_link_families,
)
from httk.store.backend.sql.rows import RowHydrator
from httk.store.backend.sql.searcher import SqlColumn, SqlExpression, SqlSearcher, SqlVariable, _bool_clause
from httk.store.backend.sql.store import SqlStore, _served_definition
from httk.store.entry_providers import wire_relationship_key
from httk.store.query.optimade_filters import (
    FilterTranslationError,
    HandlerTable,
    RelatedPropertyResolver,
    constant_comparison_handler,
    constant_stringmatching_handler,
    translate_filter_ast,
)
from httk.store.storage_layout import family_entry_type_definition
from httk.store.store_timestamp import ns_operand_to_store_units

__all__ = [
    "RelationshipSourceMap",
    "StoredPropertySqlCandidateStream",
    "StoredPropertySqlConfigurationError",
    "StoredPropertySqlPlan",
    "stored_property_sql_plan",
]


_REL_ROOT: Final[str] = apply_definition_prefix("relationships", RUNS_DEFINITION_ID)
"""The ``_httk_relationships`` filter-extension root (derived, never a literal)."""

_CORE_PROPERTIES: Final[frozenset[str]] = frozenset(("id", "type"))
_INTRINSIC_PROPERTIES: Final[frozenset[str]] = frozenset(("id", "type", "immutable_id", "_httk_id", "_httk_kind"))
_EXACT_CODEC_NAMES: Final = frozenset(("fraction", "fracscalar", "surdscalar"))
_NO_LITERAL: Final = object()
_RFC3339_TIMESTAMP: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})\Z",
    re.IGNORECASE,
)


class StoredPropertySqlConfigurationError(ValueError):
    """A configured family/backing cannot realize its declared entry definition."""


@dataclass(frozen=True)
class RelationshipSourceMap:
    """Carry resolved mount prefixes and wire names for one source's relationships.

    Federations derive this mapping from their source inventory.

    :param prefixes: Loose-edge forward target prefixes keyed by internal family type.
    :param reverse_prefixes: Prefixes of reverse source mounts keyed by their concrete backing class.
    :param wire_types: Served relationship target names keyed by internal family type.
    :param backing_prefixes: Typed target prefixes keyed by their concrete backing class.
    :param target_backings: Mounted loose-edge target record classes keyed by internal family type.
    """

    prefixes: Mapping[str, str]
    reverse_prefixes: Mapping[type, tuple[str, ...]]
    wire_types: Mapping[str, str]
    backing_prefixes: Mapping[type, str]
    target_backings: Mapping[str, tuple[type, ...]]


@dataclass(frozen=True)
class _SqlValue:
    """A SQL scalar together with its optional canonical exact representation."""

    element: sqlalchemy.ColumnElement[Any]
    exact_element: sqlalchemy.ColumnElement[Any] | None = None
    codec: ValueCodec | None = None
    scope: "_SqlScope | None" = None
    literal: object = _NO_LITERAL
    correlation_depth: int = 0
    operand_converter: Callable[[object], object] | None = None
    presentation_converter: Callable[[object], object] | None = None

    @property
    def exact(self) -> sqlalchemy.ColumnElement[Any]:
        return self.exact_element if self.exact_element is not None else self.element


@dataclass(frozen=True)
class _SqlPredicate:
    """A correlated SQL predicate implementing core's ``QueryExpression`` protocol."""

    clause: sqlalchemy.ColumnElement[bool]

    # ``SqlSearcher`` deliberately owns execution, but its expression shape
    # is simple enough for this correlated-query implementation to satisfy.
    # Stored-property predicates never need its child-join/HAVING machinery:
    # scopes are represented by correlated subqueries instead.
    where_clause: sqlalchemy.ColumnElement[bool] = dataclasses.field(init=False)
    having_clause: sqlalchemy.ColumnElement[bool] = dataclasses.field(init=False)
    post: bool = dataclasses.field(init=False, default=False)
    set_derived: bool = dataclasses.field(init=False, default=False)
    group_columns: tuple[sqlalchemy.ColumnElement[Any], ...] = dataclasses.field(init=False, default=())
    correlation_depth: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "where_clause", self.clause)
        object.__setattr__(self, "having_clause", self.clause)

    def _expression(self) -> SqlExpression:
        """This predicate as a searcher expression (the same clause in both positions)."""
        return SqlExpression(self.clause, self.clause, correlation_depth=self.correlation_depth)

    # Combining with a searcher expression (a relationship ``HAS`` built on the search
    # variable) defers to its combinators: a negated set-derived or for-all operand lives
    # in its HAVING rendering, which ``_predicate`` would drop for its WHERE rendering.
    def __and__(self, other: object) -> "_SqlPredicate | SqlExpression":
        if isinstance(other, SqlExpression):
            return self._expression() & other
        other_predicate = _predicate(other)
        return _SqlPredicate(
            _bool_clause(sqlalchemy.and_(self.clause, other_predicate.clause)),
            correlation_depth=max(self.correlation_depth, other_predicate.correlation_depth),
        )

    def __or__(self, other: object) -> "_SqlPredicate | SqlExpression":
        if isinstance(other, SqlExpression):
            return self._expression() | other
        other_predicate = _predicate(other)
        return _SqlPredicate(
            _bool_clause(sqlalchemy.or_(self.clause, other_predicate.clause)),
            correlation_depth=max(self.correlation_depth, other_predicate.correlation_depth),
        )

    def __invert__(self) -> "_SqlPredicate":
        return _SqlPredicate(_bool_clause(sqlalchemy.not_(self.clause)), correlation_depth=self.correlation_depth)


@dataclass(frozen=True)
class _SqlScope:
    """One root, reference, or child relation plus its correlation conditions."""

    context: "_SqlQueryContext"
    schema: TableSchema
    alias: sqlalchemy.FromClause
    froms: tuple[sqlalchemy.FromClause, ...]
    ancestors: tuple[sqlalchemy.FromClause, ...]
    conditions: tuple[sqlalchemy.ColumnElement[bool], ...]
    scalar_child: FieldSpec | None = None
    singleton: bool = True
    correlation_depth: int = 0
    condition_depth: int = 0
    # The (parent scope, child field) an unfiltered child scope was created
    # from, so ``aligned`` can rebuild it with fresh aliases; ``None`` otherwise.
    origin: "tuple[_SqlScope, FieldSpec] | None" = dataclasses.field(default=None, compare=False, repr=False)

    def field(self, name: str) -> _SqlValue:
        if name == STORE_TIMESTAMP_COLUMN:
            if not self.context._searcher._store.store_timestamps:
                raise StoredPropertySqlConfigurationError(
                    "store_timestamp queries require SqlStore(store_timestamps=True)"
                )
            if self.scalar_child is not None or STORE_TIMESTAMP_COLUMN not in self.alias.c:
                raise StoredPropertySqlConfigurationError("store_timestamp is only available on parent scopes")
            return self.context._scoped_scalar(
                self,
                _SqlValue(
                    self.alias.c[STORE_TIMESTAMP_COLUMN],
                    scope=self,
                    operand_converter=lambda value: ns_operand_to_store_units(
                        value, cast(int, self.context._searcher._store.store_timestamp_resolution)
                    ),
                    presentation_converter=lambda value: (
                        None
                        if value is None
                        else cast(int, value) * cast(int, self.context._searcher._store.store_timestamp_resolution)
                    ),
                ),
            )
        if name == LOGICAL_ID_COLUMN:
            # The store-managed lineage id, unconditional and unscaled (a plain
            # integer). Like store_timestamp it lives only on parent scopes.
            if self.scalar_child is not None or LOGICAL_ID_COLUMN not in self.alias.c:
                raise StoredPropertySqlConfigurationError("logical_id is only available on parent scopes")
            return self.context._scoped_scalar(self, _SqlValue(self.alias.c[LOGICAL_ID_COLUMN], scope=self))
        if self.scalar_child is not None:
            if name not in {"value", self.scalar_child.field}:
                raise StoredPropertySqlConfigurationError(
                    f"{self.scalar_child.field!r} is a scalar child scope; use field('value')"
                )
            return self.context._child_scalar_value(self, self.scalar_child)
        for spec in self.schema.fields:
            if spec.role == "child" and spec.optional and name == f"{spec.field}_present":
                column = self.alias.c[_present_column(spec.field)]
                return self.context._scoped_scalar(self, _SqlValue(column, scope=self))
        try:
            spec = self.schema.field(name)
        except SchemaError as error:
            raise StoredPropertySqlConfigurationError(str(error)) from error
        if spec.role == "scalar":
            return self.context._scoped_scalar(
                self,
                _SqlValue(self.alias.c[spec.columns[0].name], scope=self),
            )
        if spec.role == "encoded":
            assert spec.codec_name is not None
            codec = codec_named(spec.codec_name)
            exact = self.alias.c.get(_exact_column(spec.field)) if spec.codec_name in _EXACT_CODEC_NAMES else None
            return self.context._scoped_scalar(
                self,
                _SqlValue(
                    self.alias.c[_bounded_identifier(spec.field, codec.query_suffix)],
                    exact_element=exact,
                    codec=codec,
                    scope=self,
                ),
            )
        if spec.child is not None and spec.child.large:
            raise StoredPropertySqlConfigurationError(_large_refusal(self.schema.cls, name))
        raise StoredPropertySqlConfigurationError(
            f"{self.schema.cls.__name__}.{name} is {spec.role!r}; query a scalar through a compatible scope"
        )

    def scope(self, name: str) -> "_SqlScope":
        try:
            spec = self.schema.field(name)
        except SchemaError as error:
            raise StoredPropertySqlConfigurationError(str(error)) from error
        return self.context._related_scope(self, spec)


class _SqlQueryContext:
    """SQLAlchemy implementation of httk-core's property ``QueryContext`` protocol."""

    def __init__(self, searcher: SqlSearcher, variable: SqlVariable) -> None:
        self._searcher = searcher
        # The root alias belongs to the outer SqlSearcher SELECT, never to a
        # correlated child query's local FROM clause.
        self._root = _SqlScope(self, variable._schema, variable._alias, (), (), ())

    def field(self, name: str) -> _SqlValue:
        return self._root.field(name)

    def scope(self, name: str) -> _SqlScope:
        return self._root.scope(name)

    def constant(self, value: object) -> _SqlValue:
        if isinstance(value, fractions.Fraction):
            return _SqlValue(
                sqlalchemy.literal(value),
                sqlalchemy.literal(f"{value.numerator}/{value.denominator}"),
                literal=value,
            )
        return _SqlValue(sqlalchemy.literal(value), literal=value)

    def null(self) -> _SqlValue:
        return _SqlValue(sqlalchemy.null())

    def always_true(self) -> _SqlPredicate:
        return _SqlPredicate(sqlalchemy.true())

    def always_false(self) -> _SqlPredicate:
        return _SqlPredicate(sqlalchemy.false())

    def compare(self, left: _SqlValue, operator: str, right: _SqlValue) -> _SqlPredicate:
        if operator not in {"=", "!=", "<", "<=", ">", ">=", "CONTAINS", "STARTS", "ENDS"}:
            raise FilterTranslationError(
                f"stored-property comparison operator {operator!r} is not implemented; the property's"
                " StoredPropertyProjection query callback must handle it rather than forward it to compare()",
                "not-implemented",
            )
        left, right = _timestamp_literals(left, right)
        left_value, right_value = _codec_literals(_value(left), _value(right))
        if operator == "=":
            return self.equal(left_value, right_value)
        if operator == "!=":
            equal = self.equal(left_value, right_value)
            return _SqlPredicate(sqlalchemy.not_(equal.clause), correlation_depth=equal.correlation_depth)
        if left_value.exact_element is not None or right_value.exact_element is not None:
            raise QueryLiteralError("ordering an exact stored value is not implemented")
        if operator == "<":
            clause = _SqlPredicate(_bool_clause(left_value.element < right_value.element))
            return dataclasses.replace(
                clause, correlation_depth=max(left_value.correlation_depth, right_value.correlation_depth)
            )
        if operator == "<=":
            clause = _SqlPredicate(_bool_clause(left_value.element <= right_value.element))
            return dataclasses.replace(
                clause, correlation_depth=max(left_value.correlation_depth, right_value.correlation_depth)
            )
        if operator == ">":
            clause = _SqlPredicate(_bool_clause(left_value.element > right_value.element))
            return dataclasses.replace(
                clause, correlation_depth=max(left_value.correlation_depth, right_value.correlation_depth)
            )
        if operator == ">=":
            clause = _SqlPredicate(_bool_clause(left_value.element >= right_value.element))
            return dataclasses.replace(
                clause, correlation_depth=max(left_value.correlation_depth, right_value.correlation_depth)
            )
        if operator in {"CONTAINS", "STARTS", "ENDS"}:
            literal = getattr(right_value.element, "value", None)
            if not isinstance(literal, str):
                raise QueryLiteralError(f"{operator} needs a string literal")
            escaped = _escape_like(literal)
            pattern = {
                "CONTAINS": f"%{escaped}%",
                "STARTS": f"{escaped}%",
                "ENDS": f"%{escaped}",
            }[operator]
            clause = _SqlPredicate(_bool_clause(left_value.element.like(pattern, escape="\\")))
            return dataclasses.replace(
                clause, correlation_depth=max(left_value.correlation_depth, right_value.correlation_depth)
            )
        raise StoredPropertySqlConfigurationError(f"unsupported stored-property comparison operator {operator!r}")

    def equal(self, left: _SqlValue, right: _SqlValue) -> _SqlPredicate:
        left_value, right_value = _codec_literals(_value(left), _value(right))
        depth = max(left_value.correlation_depth, right_value.correlation_depth)
        if _is_null(left_value.element) or _is_null(right_value.element):
            value = right_value.element if _is_null(left_value.element) else left_value.element
            return _SqlPredicate(_bool_clause(value.is_(None)), correlation_depth=depth)
        if left_value.exact_element is not None or right_value.exact_element is not None:
            return self.exact_equal(left_value, right_value)
        return _SqlPredicate(_bool_clause(left_value.element == right_value.element), correlation_depth=depth)

    def exact_equal(self, left: _SqlValue, right: _SqlValue) -> _SqlPredicate:
        left_value, right_value = _codec_literals(_value(left), _value(right))
        depth = max(left_value.correlation_depth, right_value.correlation_depth)
        if _is_null(left_value.element) or _is_null(right_value.element):
            value = right_value.element if _is_null(left_value.element) else left_value.element
            return _SqlPredicate(_bool_clause(value.is_(None)), correlation_depth=depth)
        return _SqlPredicate(_bool_clause(left_value.exact == right_value.exact), correlation_depth=depth)

    def is_null(self, value: _SqlValue) -> _SqlPredicate:
        value = _value(value)
        return _SqlPredicate(_bool_clause(value.element.is_(None)), correlation_depth=value.correlation_depth)

    def exists(self, scope: _SqlScope, predicate: _SqlPredicate) -> _SqlPredicate:
        target = _scope(scope)
        condition = _predicate(predicate)
        nested_condition = _correlate_nested(condition.clause, _scope_from(target))
        conditions = tuple(_correlate_nested(item, _scope_from(target)) for item in target.conditions)
        statement = (
            sqlalchemy.select(sqlalchemy.literal(1))
            .select_from(*_scope_from(target))
            .where(*conditions, nested_condition)
            .correlate(*target.ancestors)
        )
        return _SqlPredicate(
            _bool_clause(sqlalchemy.exists(statement)),
            correlation_depth=max(1, target.correlation_depth, condition.correlation_depth + 1),
        )

    def filtered(self, scope: _SqlScope, predicate: _SqlPredicate) -> _SqlScope:
        target = _scope(scope)
        predicate = _predicate(predicate)
        return dataclasses.replace(
            target,
            origin=None,
            conditions=(*target.conditions, predicate.clause),
            correlation_depth=max(target.correlation_depth, predicate.correlation_depth),
            condition_depth=max(target.condition_depth, predicate.correlation_depth),
        )

    def count(self, scope: _SqlScope) -> _SqlValue:
        target = _scope(scope)
        conditions = tuple(_correlate_nested(item, _scope_from(target)) for item in target.conditions)
        statement = (
            sqlalchemy.select(sqlalchemy.func.count())
            .select_from(*_scope_from(target))
            .where(*conditions)
            .correlate(*target.ancestors)
        )
        return _SqlValue(
            _correlated_count(statement),
            correlation_depth=max(1, target.correlation_depth, target.condition_depth),
        )

    def aligned(self, *scopes: _SqlScope) -> tuple[_SqlScope, ...]:
        """Join sibling child scopes on their ``<field>_index`` element positions.

        Every scope must be an unfiltered child scope that ``scope()`` created
        from one and the same parent scope object.  Each call rebuilds the
        scopes with fresh aliases; every returned view shares all of their
        aliases and conditions plus the index equalities, so a predicate or
        count over any view ranges over the aligned positions only.
        """
        if len(scopes) < 2:
            raise StoredPropertySqlConfigurationError("aligned needs at least two sibling child scopes")
        origins: list[tuple[_SqlScope, FieldSpec]] = []
        for scope in scopes:
            origin = _scope(scope).origin
            if origin is None:
                raise StoredPropertySqlConfigurationError("aligned needs unfiltered child scopes created by scope()")
            origins.append(origin)
        parent = origins[0][0]
        if any(origin_parent is not parent for origin_parent, _spec in origins):
            raise StoredPropertySqlConfigurationError("aligned needs child scopes of one and the same parent scope")
        fresh = [self._related_scope(parent, spec) for _parent, spec in origins]
        # The element link alias (holding the index) follows the parent's aliases in both child forms.
        positions = [
            item.froms[len(parent.froms)].c[_index_column(spec.field)]
            for item, (_parent, spec) in zip(fresh, origins, strict=True)
        ]
        froms: list[sqlalchemy.FromClause] = []
        conditions: list[sqlalchemy.ColumnElement[bool]] = []
        for item in fresh:
            froms.extend(alias for alias in item.froms if not any(alias is seen for seen in froms))
            conditions.extend(clause for clause in item.conditions if not any(clause is seen for seen in conditions))
        conditions.extend(_bool_clause(position == positions[0]) for position in positions[1:])
        depth = max(item.correlation_depth for item in fresh)
        return tuple(
            dataclasses.replace(
                item, froms=tuple(froms), conditions=tuple(conditions), correlation_depth=depth, origin=None
            )
            for item in fresh
        )

    def distinct_count(self, scope: _SqlScope, value: _SqlValue) -> _SqlValue:
        target = _scope(scope)
        selected = _value(value)
        if selected.scope is None or selected.scope.alias is not target.alias:
            raise StoredPropertySqlConfigurationError("distinct_count value must belong to its scope")
        conditions = tuple(_correlate_nested(item, _scope_from(target)) for item in target.conditions)
        statement = (
            sqlalchemy.select(sqlalchemy.func.count(sqlalchemy.distinct(selected.exact)))
            .select_from(*_scope_from(target))
            .where(*conditions)
            .correlate(*target.ancestors)
        )
        return _SqlValue(
            _correlated_count(statement),
            correlation_depth=max(1, target.correlation_depth, selected.correlation_depth, target.condition_depth),
        )

    def scaled_exact_equal(
        self,
        left: _SqlValue,
        left_factor: _SqlValue,
        right: _SqlValue,
        right_factor: _SqlValue,
    ) -> _SqlPredicate:
        depth = max(
            _value(left).correlation_depth,
            _value(left_factor).correlation_depth,
            _value(right).correlation_depth,
            _value(right_factor).correlation_depth,
        )
        return _SqlPredicate(
            _bool_clause(
                sqlalchemy.func.httk_fraction_scaled_equal(
                    _value(left).exact,
                    _value(left_factor).exact,
                    _value(right).exact,
                    _value(right_factor).exact,
                )
            ),
            correlation_depth=depth,
        )

    def and_(self, *predicates: _SqlPredicate) -> _SqlPredicate:
        if not predicates:
            return self.always_true()
        predicates = tuple(_predicate(item) for item in predicates)
        return _SqlPredicate(
            _bool_clause(sqlalchemy.and_(*(item.clause for item in predicates))),
            correlation_depth=max(item.correlation_depth for item in predicates),
        )

    def or_(self, *predicates: _SqlPredicate) -> _SqlPredicate:
        if not predicates:
            return self.always_false()
        predicates = tuple(_predicate(item) for item in predicates)
        return _SqlPredicate(
            _bool_clause(sqlalchemy.or_(*(item.clause for item in predicates))),
            correlation_depth=max(item.correlation_depth for item in predicates),
        )

    def not_(self, predicate: _SqlPredicate) -> _SqlPredicate:
        return ~_predicate(predicate)

    def when_known(self, known: _SqlPredicate, predicate: _SqlPredicate) -> _SqlPredicate:
        """Preserve SQL's unknown value when a conditional backing fact is absent."""
        known = _predicate(known)
        predicate = _predicate(predicate)
        return _SqlPredicate(
            _bool_clause(
                sqlalchemy.case(
                    (known.clause, predicate.clause),
                    else_=sqlalchemy.null(),
                )
            ),
            correlation_depth=max(known.correlation_depth, predicate.correlation_depth),
        )

    def _scoped_scalar(self, scope: _SqlScope, value: _SqlValue) -> _SqlValue:
        """Read a scalar reference path through a correlated one-row subquery.

        Adding a related alias directly to an outer ``SqlSearcher`` predicate
        lets SQLAlchemy add it as an uncorrelated FROM term.  A reference path
        has at most one target row, so selecting its field through a correlated
        scalar subquery both avoids that cartesian product and retains SQL NULL
        when the optional reference is absent.  Child scopes are deliberately
        not scalarized: they are collections and must remain inside
        ``exists``/aggregate operations that own their local FROM tree.
        """
        if scope is self._root or not scope.singleton:
            return value
        froms = _scope_from(scope)
        conditions = tuple(_correlate_nested(item, froms) for item in scope.conditions)

        def select_scalar(element: sqlalchemy.ColumnElement[Any]) -> sqlalchemy.ColumnElement[Any]:
            statement = sqlalchemy.select(element).select_from(*froms).where(*conditions).correlate(*scope.ancestors)
            return statement.scalar_subquery()

        return _SqlValue(
            select_scalar(value.element),
            exact_element=None if value.exact_element is None else select_scalar(value.exact_element),
            codec=value.codec,
            literal=value.literal,
            operand_converter=value.operand_converter,
            presentation_converter=value.presentation_converter,
            correlation_depth=scope.correlation_depth,
        )

    def _related_scope(self, parent: _SqlScope, spec: FieldSpec) -> _SqlScope:
        depth = parent.correlation_depth + 1
        if spec.role == "reference":
            assert spec.target is not None
            schema = resolve_schema(spec.target)
            alias = self._searcher._store._table(schema.table_name).alias()
            condition = _bool_clause(parent.alias.c[spec.columns[0].name] == alias.c[SID_COLUMN])
            return _SqlScope(
                self,
                schema,
                alias,
                (*parent.froms, alias),
                _scope_ancestors(parent),
                (*parent.conditions, condition),
                singleton=parent.singleton,
                correlation_depth=depth,
            )
        if spec.role != "child" or spec.child is None:
            raise StoredPropertySqlConfigurationError(
                f"{parent.schema.cls.__name__}.{spec.field} is {spec.role!r}, not a reference or child scope"
            )
        if spec.child.large:
            raise StoredPropertySqlConfigurationError(_large_refusal(parent.schema.cls, spec.field))
        alias = self._searcher._store._table(spec.child.table_name).alias()
        condition = _bool_clause(alias.c[_parent_sid_column(parent.schema.table_name)] == parent.alias.c[SID_COLUMN])
        if spec.child.inline is not None:
            # Inline rows are the elements: the child alias is the element scope (no lineage columns).
            return _SqlScope(
                self,
                spec.child.inline,
                alias,
                (*parent.froms, alias),
                _scope_ancestors(parent),
                (*parent.conditions, condition),
                singleton=False,
                correlation_depth=depth,
                origin=(parent, spec),
            )
        if spec.target is not None:
            schema = resolve_schema(spec.target)
            target = self._searcher._store._table(schema.table_name).alias()
            target_condition = _bool_clause(alias.c[_bounded_identifier(spec.field, "_sid")] == target.c[SID_COLUMN])
            # Keep aliases separately selectable so a nested scope can
            # correlate the parent aliases out of its inner SELECT. Every
            # local alias remains linked by an explicit predicate below.
            return _SqlScope(
                self,
                schema,
                target,
                (*parent.froms, alias, target),
                _scope_ancestors(parent),
                (*parent.conditions, condition, target_condition),
                singleton=False,
                correlation_depth=depth,
                origin=(parent, spec),
            )
        return _SqlScope(
            self,
            parent.schema,
            alias,
            (*parent.froms, alias),
            _scope_ancestors(parent),
            (*parent.conditions, condition),
            scalar_child=spec,
            singleton=False,
            correlation_depth=depth,
            origin=(parent, spec),
        )

    def _child_scalar_value(self, scope: _SqlScope, spec: FieldSpec) -> _SqlValue:
        assert spec.child is not None
        if spec.codec_name is None or _is_float_tensor(spec):
            # Plain elements, and a tensor's first element column.
            return _SqlValue(
                scope.alias.c[spec.child.element_columns[0].name],
                scope=scope,
                correlation_depth=scope.correlation_depth,
            )
        codec = codec_named(spec.codec_name)
        exact = scope.alias.c.get(_exact_column(spec.field)) if spec.codec_name in _EXACT_CODEC_NAMES else None
        return _SqlValue(
            scope.alias.c[_bounded_identifier(spec.field, codec.query_suffix)],
            exact_element=exact,
            codec=codec,
            scope=scope,
            correlation_depth=scope.correlation_depth,
        )


@dataclass(frozen=True)
class _BackingPlan:
    backing: type
    projections: Mapping[str, StoredPropertyProjection]


@dataclass(frozen=True)
class StoredPropertySqlCandidateStream:
    """One raw, SQL-bounded backing stream for a later federation merge.

    ``searcher`` outputs only ``sid``, stored ``id``, stored ``immutable_id``,
    stored ``alt_kind`` (NULL for mains), and one raw SQL value per requested
    sort property.  Iterating it therefore never hydrates a record; a
    federation can select its final page before fetching any object graph.

    :param backing: The concrete record class represented by the stream.
    :param backing_name: The stable persisted name of the backing.
    :param searcher: The SQL searcher yielding the candidate projections.
    :param sort_count: The number of requested sort projections in each row.
    :param timestamp_output: Whether each row ends with a canonical timestamp value.
    """

    backing: type
    backing_name: str
    searcher: SqlSearcher
    sort_count: int
    timestamp_output: bool = False


class StoredPropertySqlPlan:
    """Validated responses and SQL queries for one configured logical entry family.

    The plan has no federation semantics: :meth:`filter_searchers` returns one
    independent searcher per configured concrete backing.  That explicit shape
    preserves backing-local property semantics for a future protocol adapter.

    :param store: The SQL store containing the configured family.
    :param family: The logical entry-family class.
    :param layout: The resolved persisted layout for the family.
    :param entry_type: The served entry type name.
    :param definition: The entry definition used for property validation.
    :param backings: The validated concrete backing plans in persisted order.
    """

    def __init__(
        self,
        store: SqlStore,
        family: type,
        layout: Any,
        entry_type: str,
        definition: EntryTypeDefinition,
        backings: tuple[_BackingPlan, ...],
    ) -> None:
        self.store = store
        self.family = family
        self.layout = layout
        self.entry_type = entry_type
        self.definition = definition
        self._backings = backings
        self._fulltypes: dict[tuple[bool, bool], Mapping[str, str]] = {}
        # Served relationship-type names per target class (the store layout is fixed once opened).
        self._served_types: dict[type, str | None] = {}

    @functools.cached_property
    def _strong_link_families(self) -> list[StrongLinkFamily]:
        """Return the store's StrongLink families, computed once (the store layout is fixed once opened)."""
        return strong_link_families(self.store)

    @functools.cached_property
    def _member_keys(self) -> Mapping[str, tuple[str, ...]]:
        """Return each served property's dotted member keys, computed once per plan."""
        return {
            name: tuple(f"{name}.{path}" for path in definition.member_fulltypes())
            for name, definition in self.definition.properties.items()
        }

    def _property_fulltypes(self, revisions: bool, alternatives: bool) -> Mapping[str, str]:
        """Return the filter fulltypes of this plan's definition, computed once per stream mode."""
        key = (revisions, alternatives)
        fulltypes = self._fulltypes.get(key)
        if fulltypes is None:
            fulltypes = _property_fulltypes(self.definition, revisions=revisions, alternatives=alternatives)
            self._fulltypes[key] = fulltypes
        return fulltypes

    @property
    def backings(self) -> tuple[type, ...]:
        """Return the configured concrete record classes in persisted order.

        :return: The configured backing classes.
        """
        return tuple(item.backing for item in self._backings)

    def records(self) -> Iterator[Mapping[str, Any]]:
        """Yield protocol-boundary rows projected from concrete backing records.

        :yield: A projected protocol-boundary row.
        """
        for backing in self._backings:
            yield from self._records_for(backing)

    def filter_searchers(
        self,
        filter_string: str | FilterAst,
        *,
        sort: Sequence[tuple[str, bool]] = (),
        public_id_prefix: str = "",
        as_of: object = None,
        only_latest: bool = False,
        revisions: bool = False,
        alternatives: bool = False,
        related_property_resolver: RelatedPropertyResolver | None = None,
    ) -> tuple[SqlSearcher, ...]:
        """Return one concrete-backing SQL searcher for an OPTIMADE filter and sort list.

        :param filter_string: The OPTIMADE filter or parsed filter tree.
        :param sort: The property sort keys and directions.
        :param public_id_prefix: The prefix used when filtering or sorting ids.
        :param as_of: Optional historic cutoff in canonical timestamp form.
        :param only_latest: Whether root variables are restricted to the latest row of each lineage.
        :param revisions: Whether ids render immutable revisions instead of mains (mains-only lineage stream).
        :param alternatives: Whether the stream serves named alternatives with composite ``<id>~<kind>`` ids.
        :param related_property_resolver: Optional depth-1 related-property resolver; the default matches nothing.
        :return: One searcher for each configured backing.
        """
        ast = parse_optimade_filter(filter_string) if isinstance(filter_string, str) else filter_string
        return tuple(
            self._filter_searcher(
                backing,
                ast,
                sort,
                public_id_prefix,
                as_of,
                only_latest,
                revisions,
                alternatives,
                related_property_resolver,
            )
            for backing in self._backings
        )

    def candidate_searchers(
        self,
        filter_string: str | FilterAst | None = None,
        *,
        sort: Sequence[tuple[str, bool]] = (),
        public_id_prefix: str = "",
        as_of: object = None,
        only_latest: bool = False,
        revisions: bool = False,
        alternatives: bool = False,
        related_property_resolver: RelatedPropertyResolver | None = None,
        relationship_source_map: RelationshipSourceMap | None = None,
    ) -> tuple[StoredPropertySqlCandidateStream, ...]:
        """Return ID-only concrete streams for a bounded federated page.

        ``None`` emits the query context's portable true predicate.  It never
        adds an ``ORDER BY`` unless a sort was explicitly requested.  The
        supplied public-id prefix participates in both the intrinsic id
        filter handlers and id sort expression.  Every row also carries the
        raw ``alt_kind`` (NULL for mains) so a federation can render composite
        alternative ids without a second read.

        :param filter_string: The OPTIMADE filter, parsed filter tree, or no filter.
        :param sort: The property sort keys and directions.
        :param public_id_prefix: The prefix used when filtering or sorting ids.
        :param as_of: Optional historic cutoff in canonical timestamp form.
        :param only_latest: Whether root variables are restricted to the latest row of each lineage.
        :param revisions: Whether ids render immutable revisions instead of mains (mains-only lineage stream).
        :param alternatives: Whether the stream serves named alternatives with composite ``<id>~<kind>`` ids.
        :param related_property_resolver: Optional depth-1 related-property resolver; the default matches nothing.
        :param relationship_source_map: Resolved relationship mount prefixes and wire names, when federated.
        :return: One candidate stream for each configured backing.
        """
        ast = parse_optimade_filter(filter_string) if isinstance(filter_string, str) else filter_string
        streams: list[StoredPropertySqlCandidateStream] = []
        for backing, backing_name in zip(self._backings, self.layout.record_names, strict=True):
            searcher, variable, sort_values = self._candidate_searcher(
                backing,
                ast,
                sort,
                public_id_prefix,
                as_of,
                only_latest,
                revisions,
                alternatives,
                related_property_resolver,
                relationship_source_map,
            )
            searcher._output(SqlColumn(searcher, variable._alias.c[SID_COLUMN]), "sid")
            searcher._output(SqlColumn(searcher, variable._alias.c["id"]), "id")
            searcher._output(SqlColumn(searcher, variable._alias.c["immutable_id"]), "immutable_id")
            searcher._output(SqlColumn(searcher, variable._alias.c[ALT_KIND_COLUMN]), "alt_kind")
            for index, value in enumerate(sort_values):
                searcher._output(
                    SqlColumn(
                        searcher,
                        value.element,
                        presentation_converter=value.presentation_converter,
                    ),
                    f"sort_{index}",
                )
            timestamp_output = self.store.store_timestamps
            if timestamp_output:
                searcher._output(cast(SqlColumn, variable.store_timestamp), "store_timestamp")
            streams.append(
                StoredPropertySqlCandidateStream(
                    backing.backing,
                    backing_name,
                    searcher,
                    len(sort_values),
                    timestamp_output,
                )
            )
        return tuple(streams)

    def response_row(
        self,
        backing: type,
        record: object,
        *,
        public_id: str | None = None,
        httk_id: str | None = None,
        revisions: bool = False,
        kind: str | None = None,
        store_timestamp: int | None = None,
        fields: Collection[str] | None = None,
    ) -> Mapping[str, Any]:
        """Render one hydrated backing record at the protocol boundary.

        :param backing: The configured concrete class of ``record``.
        :param record: The hydrated backing record to project.
        :param public_id: The public id to use, or the record's canonical id when omitted.
        :param httk_id: The plain group entry id rendered for ``_httk_id`` when serving revisions or alternatives.
        :param revisions: Whether the row is served from a revision stream (synthesizes ``_httk_id``).
        :param kind: The alternative kind rendered for ``_httk_kind`` when serving alternatives, else ``None``.
        :param store_timestamp: An already-normalized timestamp from a candidate stream, when available.
        :param fields: The response property names to render, or ``None`` to render every configured property.
        :return: The protocol-boundary response row.
        :raises StoredPropertySqlConfigurationError: If ``backing`` is not configured for the family.
        """
        configured = next((item for item in self._backings if item.backing is backing), None)
        if configured is None:
            raise StoredPropertySqlConfigurationError(
                f"{backing.__name__} is not a configured backing for {self.family.__name__}"
            )
        row: dict[str, Any] = {"id": cast(Any, record).id if public_id is None else public_id, "type": self.entry_type}
        names = (
            list(self.definition.properties)
            if fields is None
            else [name for name in self.definition.properties if name in fields]
        )
        if (revisions or kind is not None) and "_httk_id" not in names and (fields is None or "_httk_id" in fields):
            names.append("_httk_id")
        if kind is not None and "_httk_kind" not in names and (fields is None or "_httk_kind" in fields):
            names.append("_httk_kind")
        for name in names:
            if name in _CORE_PROPERTIES:
                continue
            if name == "_httk_store_timestamp":
                if not self.store.store_timestamps:
                    row[name] = None
                else:
                    sid = self.store.sid_of(record, as_record=backing)
                    if sid is None:
                        row[name] = None
                    elif store_timestamp is not None:
                        row[name] = store_timestamp
                    else:
                        table = self.store._table(resolve_schema(backing).table_name)
                        with self.store._read_connection() as connection:
                            value = connection.execute(
                                sqlalchemy.select(table.c[STORE_TIMESTAMP_COLUMN]).where(table.c[SID_COLUMN] == sid)
                            ).scalar_one_or_none()
                        row[name] = (
                            None if value is None else int(value) * cast(int, self.store.store_timestamp_resolution)
                        )
                continue
            if name == "_httk_logical_id":
                # Unconditional and unscaled: the store manages the lineage id,
                # so no backing projection can produce it. Unlike store_timestamp
                # no candidate value is threaded here, so this re-reads the column.
                # ponytail: one small SELECT per served row; add candidate
                # pass-through if this shows up in profiles.
                sid = self.store.sid_of(record, as_record=backing)
                if sid is None:
                    row[name] = None
                else:
                    table = self.store._table(resolve_schema(backing).table_name)
                    with self.store._read_connection() as connection:
                        value = connection.execute(
                            sqlalchemy.select(table.c[LOGICAL_ID_COLUMN]).where(table.c[SID_COLUMN] == sid)
                        ).scalar_one_or_none()
                    row[name] = None if value is None else int(value)
                continue
            if name == "immutable_id":
                row[name] = cast(Any, record).immutable_id
                continue
            if name == "_httk_id":
                row[name] = cast(Any, record).id if httk_id is None else httk_id
                continue
            if name == "_httk_kind":
                row[name] = kind
                continue
            projection = configured.projections.get(name)
            row[name] = None if projection is None else _response_json_value(projection.response(record))
        return row

    def _records_for(self, backing: _BackingPlan, *, only_latest: bool = False) -> Iterator[Mapping[str, Any]]:
        searcher = self.store.searcher(only_latest=only_latest)
        variable = searcher.variable(backing.backing)
        sid = SqlColumn(searcher, variable._alias.c[SID_COLUMN])
        searcher._output(sid, "sid")
        sids = tuple(int(values[0]) for values, _names in searcher._matches())
        hydrator = RowHydrator(self.store, backing.backing, sids)
        for record in hydrator.materialize_many():
            yield self.response_row(backing.backing, record)

    def _filter_searcher(
        self,
        backing: _BackingPlan,
        ast: FilterAst,
        sort: Sequence[tuple[str, bool]],
        public_id_prefix: str,
        as_of: object,
        only_latest: bool = False,
        revisions: bool = False,
        alternatives: bool = False,
        related_property_resolver: RelatedPropertyResolver | None = None,
    ) -> SqlSearcher:
        searcher, variable, _sort_values = self._candidate_searcher(
            backing, ast, sort, public_id_prefix, as_of, only_latest, revisions, alternatives, related_property_resolver
        )
        searcher._output(variable, "record")
        return searcher

    def _candidate_searcher(
        self,
        backing: _BackingPlan,
        ast: FilterAst | None,
        sort: Sequence[tuple[str, bool]],
        public_id_prefix: str,
        as_of: object,
        only_latest: bool = False,
        revisions: bool = False,
        alternatives: bool = False,
        related_property_resolver: RelatedPropertyResolver | None = None,
        relationship_source_map: RelationshipSourceMap | None = None,
    ) -> tuple[SqlSearcher, SqlVariable, tuple[_SqlValue, ...]]:
        # Alternatives are each their own lineage, so every listed alternative
        # is its latest revision (only_latest); ``only_main_alt=False`` lets
        # them through the default mains-only filter, and an explicit
        # ``alt_kind IS NOT NULL`` then excludes the mains themselves.
        searcher = self.store.searcher(
            as_of=as_of,
            only_latest=only_latest or alternatives,
            only_main_alt=not alternatives,
        )
        variable = searcher.variable(backing.backing)
        if alternatives:
            searcher.add(
                cast(
                    SqlExpression,
                    _SqlPredicate(_bool_clause(variable._alias.c[ALT_KIND_COLUMN].is_not(None))),
                )
            )
        context = _SqlQueryContext(searcher, variable)
        if ast is None:
            searcher.add(cast(SqlExpression, context.always_true()))
        else:
            handlers, relationship_targets = self._handlers(
                backing,
                context,
                public_id_prefix,
                revisions,
                alternatives,
                relationship_source_map,
            )
            try:
                predicate = translate_filter_ast(
                    ast,
                    cast(Any, variable),
                    self._property_fulltypes(revisions, alternatives),
                    handlers,
                    known_definition_prefixes(),
                    relationship_targets=relationship_targets,
                    related_property_resolver=related_property_resolver or _empty_related_resolver,
                    entry_type=self.entry_type,
                )
            except QueryLiteralError as error:
                raise FilterTranslationError(str(error), "invalid-value") from error
            self._validate_clickhouse_correlation(predicate)
            searcher.add(cast(SqlExpression, predicate))
        sort_values: list[_SqlValue] = []
        for name, descending in sort:
            value = self._sort_value(backing, context, name, public_id_prefix, revisions, alternatives)
            self._validate_clickhouse_correlation(value)
            sort_values.append(value)
            if isinstance(value.element, Null):
                # A constant NULL key ties every row of this backing: it is output
                # for the federation merge but not ordered by (PostgreSQL rejects
                # a bare constant in ORDER BY).
                continue
            # SqlSearcher._order_by ranks NULLs last before each sort key.
            searcher.add_sort(SqlColumn(searcher, value.element), descending)
        return searcher, variable, tuple(sort_values)

    def _validate_clickhouse_correlation(self, value: object) -> None:
        """Reject only nested correlation that survives a callback's return value."""

        if self.store._database.engine.dialect.name != "clickhousedb":
            return
        depth = getattr(value, "correlation_depth", 0)
        if depth <= 1:
            return
        from httk.store.backend.clickhouse.support import ClickHouseUnsupportedQueryError

        raise ClickHouseUnsupportedQueryError(
            "clickhousedb does not support stored-property correlation beyond one immediate scope; "
            "nested composition quantifiers must be de-correlated"
        )

    def _handlers(
        self,
        backing: _BackingPlan,
        context: _SqlQueryContext,
        public_id_prefix: str,
        revisions: bool,
        alternatives: bool,
        relationship_source_map: RelationshipSourceMap | None = None,
    ) -> tuple[HandlerTable, tuple[str, ...]]:
        handlers: dict[str, Mapping[str, Callable[..., Any]]] = {
            "id": _id_handlers(
                context,
                public_id_prefix,
                revisions=revisions,
                alternatives=alternatives,
            ),
            "type": _type_handlers(self.entry_type),
        }
        if revisions:
            handlers["_httk_id"] = _id_handlers(context, public_id_prefix, revisions=False)
        if alternatives:
            # ``_httk_id`` renders the plain group entry id, ``_httk_kind`` the kind.
            handlers["_httk_id"] = _id_handlers(context, public_id_prefix)
            handlers["_httk_kind"] = _column_handlers(context, ALT_KIND_COLUMN)
        null = _null_handlers(context)  # Stateless beyond the context, so one table serves every unprojected key.
        for name, definition in self.definition.properties.items():
            if name in _CORE_PROPERTIES:
                continue
            if name == "immutable_id":
                handlers[name] = _column_handlers(context, "immutable_id")
                continue
            if name in {"_httk_id", "_httk_kind"}:
                # In alternatives mode the intrinsic handlers were set above.
                if not alternatives and name == "_httk_id":
                    handlers[name] = _id_handlers(context, public_id_prefix, revisions=not revisions)
                continue
            projection = backing.projections.get(name)
            if projection is None:
                assert definition.nullable
                handlers[name] = null
                handlers.update((key, null) for key in self._member_keys[name])
                continue
            if projection.query is not None or projection.zip_query is not None:
                handlers[name] = _projection_handlers(projection, context)
            handlers.update(_member_handlers(name, projection, context))
        relationship_handlers, relationship_targets = self._relationship_handlers(
            backing.backing, alternatives, relationship_source_map
        )
        # A relationship that only sibling backings of the family serve is empty on this
        # backing's rows, exactly like a NULL reference: see ``_EMPTY_RELATIONSHIP_HANDLERS``.
        # Rebuilding the siblings' handlers is cheap with the served types cached on the plan.
        for other in self._backings:
            if other is backing:
                continue
            other_handlers, other_targets = self._relationship_handlers(
                other.backing, alternatives, relationship_source_map
            )
            for key in other_handlers.keys() - relationship_handlers.keys():
                relationship_handlers[key] = _EMPTY_RELATIONSHIP_HANDLERS
            relationship_targets += tuple(item for item in other_targets if item not in relationship_targets)
        handlers.update(relationship_handlers)
        return handlers, relationship_targets

    def _relationship_handlers(
        self,
        backing: type,
        alternatives: bool,
        source_map: RelationshipSourceMap | None = None,
    ) -> tuple[dict[str, Mapping[str, Callable[..., Any]]], tuple[str, ...]]:
        """Build the backing's relationship-filter handlers and 2-segment targets.

        Registers each typed reference/child-of-storable field and exposed weak
        link under BOTH its bare ``<type>.id`` spelling (added to
        ``relationship_targets`` so the 2-segment dispatch reaches it) and the
        ``_httk_relationships.<type>.id`` alias, and each StrongLink forward /
        reverse semantic key under ``_httk_relationships.<wire key>.id`` only.
        On an alternatives stream, reverse keys match the composite
        ``<id>~<kind>`` an edge names, never the group id its raw id column carries.

        :param backing: The concrete backing class whose relationships are derived.
        :param alternatives: Whether this is an alternatives (``~alts``) stream.
        :param source_map: Resolved source mount prefixes and wire names.
        :return: The relationship handler table and the bare relationship targets.
        """
        store = self.store
        schema = resolve_schema(backing)
        handlers: dict[str, Mapping[str, Callable[..., Any]]] = {}
        targets: list[str] = []

        # Collect per served type first: several fields (and exposed weak links)
        # may target different backings of ONE served family, and the wire
        # relationship then holds the UNION of their targets — registering the
        # first-declared field's handler alone would silently drop the rest.
        typed: dict[str, list[Mapping[str, Callable[..., Any]]]] = {}

        def add_typed(target: type, handler: Mapping[str, Callable[..., Any]]) -> None:
            if target not in self._served_types:
                self._served_types[target] = _served_type_for_target(store, target)
            rtype = self._served_types[target]
            if rtype is None:
                return
            if source_map is not None:
                internal = store._entry_record_types[target][0]
                rtype = source_map.wire_types.get(internal, rtype)
                handler = _prefixed_has_handlers(handler, source_map.backing_prefixes.get(target, ""))
            typed.setdefault(rtype, []).append(handler)

        for spec in schema.fields:
            if (
                spec.role in ("reference", "child")
                and spec.target is not None
                and (spec.related is None or spec.related.serve)
            ):
                add_typed(
                    spec.target,
                    _related_id_has_handlers(store, spec.target, spec.field),
                )
        for link in schema.links:
            if link.exposed_relationship and link.target is not None:
                add_typed(
                    link.target,
                    _weak_link_id_has_handlers(store, link.target, link.name),
                )
        for rtype, per_field in typed.items():
            handler = per_field[0] if len(per_field) == 1 else _union_has_handlers(per_field)
            handlers[f"{rtype}.id"] = handler
            handlers[f"{_REL_ROOT}.{rtype}.id"] = handler
            targets.append(rtype)

        strong = self._strong_link_families
        forward = next((family for family in strong if family.backing is backing), None)
        if forward is not None:
            # Group by forward wire key so several fields sharing a marker
            # relationship name compose into ONE handler (OR of per-field EXISTS)
            # rather than first-wins.
            forward_by_key: dict[str, list[tuple[StrongLinkFamily, str]]] = {}
            for field_name, marker in forward.markers.items():
                wire_key = wire_relationship_key(marker.relationship, forward.definition_id)
                forward_by_key.setdefault(wire_key, []).append((forward, field_name))
            for wire_key, families_fields in forward_by_key.items():
                handlers.setdefault(
                    f"{_REL_ROOT}.{wire_key}.id",
                    _forward_edge_has_handlers(store, families_fields, source_map),
                )

        internal_target = getattr(self.family, "type", None)
        if strong and isinstance(internal_target, str):
            # Group by reverse wire key ACROSS every StrongLink family and backing
            # (`strong_link_families` yields one entry per backing): serving ORs a
            # target's reverse edges over all backings, so filtering must too.
            reverse_by_key: dict[str, list[tuple[StrongLinkFamily, str]]] = {}
            for family in strong:
                for field_name, marker in family.markers.items():
                    if marker.reverse is None:
                        continue
                    wire_key = wire_relationship_key(marker.reverse, family.definition_id)
                    reverse_by_key.setdefault(wire_key, []).append((family, field_name))
            for wire_key, families_fields in reverse_by_key.items():
                handlers.setdefault(
                    f"{_REL_ROOT}.{wire_key}.id",
                    _reverse_edge_has_handlers(store, families_fields, internal_target, source_map, alternatives),
                )
        return handlers, tuple(targets)

    def _sort_value(
        self,
        backing: _BackingPlan,
        context: _SqlQueryContext,
        name: str,
        public_id_prefix: str,
        revisions: bool,
        alternatives: bool,
    ) -> _SqlValue:
        if name == "id":
            return _public_id_value(context, public_id_prefix, revisions=revisions, alternatives=alternatives)
        if name == "type":
            return context.constant(self.entry_type)
        if name == "immutable_id":
            return _column_value(context, "immutable_id")
        if name == "_httk_kind":
            if not alternatives:
                raise StoredPropertySqlConfigurationError(f"{self.entry_type} has no property {name!r} to sort")
            return _column_value(context, ALT_KIND_COLUMN)
        if name == "_httk_id":
            if alternatives:
                return _public_id_value(context, public_id_prefix)
            if not revisions and name not in self.definition.properties:
                raise StoredPropertySqlConfigurationError(f"{self.entry_type} has no property {name!r} to sort")
            return _public_id_value(context, public_id_prefix, revisions=not revisions)
        if name not in self.definition.properties:
            raise StoredPropertySqlConfigurationError(f"{self.entry_type} has no property {name!r} to sort")
        projection = backing.projections.get(name)
        if projection is None and self.definition.properties[name].nullable:
            # An unprojected nullable property is NULL on every row of this
            # backing; it sorts with the other NULLs (last, in both directions).
            return context.null()
        if projection is None or projection.sort is None:
            raise StoredPropertySqlConfigurationError(
                f"{backing.backing.__name__} has no sortable projection for {name!r}"
            )
        sorter = projection.sort
        assert sorter is not None
        value = _value(sorter(cast(Any, context)))
        if value.exact_element is not None:
            raise StoredPropertySqlConfigurationError(
                f"{backing.backing.__name__}.{name} cannot sort an exact value through its canonical text column"
            )
        return value


def stored_property_sql_plan(
    store: SqlStore, family: type, *, served: EntryTypeDefinition | None = None
) -> StoredPropertySqlPlan:
    """Validate and return the SQL property plan for one configured logical family.

    The family must be present in ``store.entry_layout``; unconfigured family
    classes and their records cannot accidentally become part of a durable
    entry source. ``id``, ``type``, ``immutable_id``, ``_httk_id``, and
    ``_httk_kind`` are intrinsic: a concrete backing's store-minted identifiers
    and the family's fixed entry type. Backings must not redeclare any intrinsic
    property.

    The family's internal definition is used only to establish identity (that
    the family and its records agree on one durable definition). Everything the
    plan then serves — the entry ``type``, the property set that response and
    filter/sort validation runs against, and the projection names backings must
    match — is taken from ``served``: the OPTIMADE wire form of that definition
    (see ``EntryTypeDefinition.served_form()``). A prefixed family
    declares its ``__httk_stored_properties__`` projections under those served
    names, so it MUST be planned with ``served=`` set; without it the bare
    internal definition rejects the prefixed projection keys as unknown. When
    ``served`` is omitted the internal definition serves itself, which is
    byte-identical for standard (unprefixed) families.

    :param store: The SQL store containing the configured family.
    :param family: The logical entry-family class to validate.
    :param served: The served (wire) definition to serve, or ``None`` for the internal definition.
    :return: The validated SQL property plan.
    :raises StoredPropertySqlConfigurationError: If the family or any backing is inconsistent with its definition.
    """
    layout = next((item for item in store.entry_layout if item.family is family), None)
    if layout is None:
        raise StoredPropertySqlConfigurationError(
            f"entry family {getattr(family, '__name__', family)!r} is not configured in this SqlStore"
        )
    entry_type = getattr(family, "type", None)
    if not isinstance(entry_type, str) or not entry_type or entry_type != entry_type.strip():
        raise StoredPropertySqlConfigurationError(f"{family.__name__}.type must be a non-empty stripped entry type")
    definition_id = getattr(family, "definition_id", layout.definition_id)
    if definition_id != layout.definition_id:
        raise StoredPropertySqlConfigurationError(
            f"{family.__name__}.definition_id does not match the store family definition id"
        )
    if not isinstance(definition_id, str) or not definition_id:
        raise StoredPropertySqlConfigurationError(f"{family.__name__} needs an entry definition id")
    try:
        definition = family_entry_type_definition(layout)
    except (TypeError, ValueError) as error:
        raise StoredPropertySqlConfigurationError(str(error)) from error
    source_id = definition.definition_id or definition.extends_id
    if source_id != definition_id:
        raise StoredPropertySqlConfigurationError(
            f"{family.__name__}.entry_type_definition() does not describe {definition_id!r}"
        )
    if definition.name != entry_type:
        raise StoredPropertySqlConfigurationError(
            f"{family.__name__}.type is {entry_type!r}, but {definition_id!r} defines {definition.name!r}"
        )

    # Identity is settled against the internal definition above; everything the
    # plan serves runs against the served (wire) definition.
    served_definition = definition if served is None else served
    served_entry_type = served_definition.name

    backing_plans: list[_BackingPlan] = []
    definition_names = set(served_definition.properties)
    for backing in layout.records:
        projections = stored_property_projections(backing)
        reserved = sorted(_INTRINSIC_PROPERTIES & set(projections))
        if reserved:
            raise StoredPropertySqlConfigurationError(
                f"{backing.__name__} must not declare intrinsic properties: {', '.join(reserved)}"
            )
        unknown = sorted(set(projections) - definition_names)
        if unknown:
            raise StoredPropertySqlConfigurationError(
                f"{backing.__name__} projects properties absent from {served_entry_type!r}: {', '.join(unknown)}"
            )
        required = sorted(
            name
            for name, property_definition in served_definition.properties.items()
            if name not in _INTRINSIC_PROPERTIES and not property_definition.nullable and name not in projections
        )
        if required:
            raise StoredPropertySqlConfigurationError(
                f"{backing.__name__} has no response mapping for non-null property/properties: {', '.join(required)}"
            )
        backing_plans.append(_BackingPlan(backing, projections))
    return StoredPropertySqlPlan(store, family, layout, served_entry_type, served_definition, tuple(backing_plans))


def _property_fulltypes(
    definition: EntryTypeDefinition, *, revisions: bool = False, alternatives: bool = False
) -> Mapping[str, str]:
    result = {name: _definition_fulltype(item) for name, item in definition.properties.items()}
    for name, item in definition.properties.items():
        result.update((f"{name}.{path}", fulltype) for path, fulltype in item.member_fulltypes().items())
    if revisions:
        result["_httk_id"] = "string"
    if alternatives:
        result["_httk_id"] = "string"
        result["_httk_kind"] = "string"
    return MappingProxyType(result)


def _definition_fulltype(definition: PropertyDefinition) -> str:
    document = definition.as_optimade()
    value = document["x-optimade-type"]
    if value == "list":
        return "list of " + _fulltype_from_document(cast(Mapping[str, Any], document["items"]))
    if value == "dictionary":
        return "dict"
    return cast(str, value)


def _fulltype_from_document(document: Mapping[str, Any]) -> str:
    value = document["x-optimade-type"]
    if value == "list":
        return "list of " + _fulltype_from_document(cast(Mapping[str, Any], document["items"]))
    if value == "dictionary":
        return "dict"
    return cast(str, value)


def _projection_handlers(
    projection: StoredPropertyProjection, context: _SqlQueryContext
) -> Mapping[str, Callable[..., Any]]:
    query = projection.query
    zip_query = projection.zip_query
    handlers: dict[str, Callable[..., Any]] = {}

    def checked(result: object) -> _SqlPredicate:
        if not isinstance(result, _SqlPredicate):
            raise StoredPropertySqlConfigurationError("stored-property query callback returned a foreign expression")
        return result

    if query is not None:

        def invoke(operator: str, literal: object) -> _SqlPredicate:
            return checked(query(cast(Any, context), operator, literal))

        handlers.update(
            {
                "comparison": lambda entry, operator, value, _variable: invoke(operator, value),
                "stringmatching": lambda entry, value, operator, _variable: invoke(operator, value),
                "HAS": lambda entry, _ops, values, _variable, operator: invoke(operator, tuple(values)),
                "length": lambda entry, operator, value, _variable: invoke(f"LENGTH {operator}", value),
                "unknown": lambda entry, _variable, operator: invoke(operator, None),
            }
        )
    if zip_query is not None:

        def invoke_zip(owner: str, literal: ZipLiteral, _variable: object, has_type: str) -> _SqlPredicate:
            result = zip_query(cast(Any, context), has_type, literal)
            if result is None:
                raise FilterTranslationError(
                    "Filtering on " + owner + " with correlated (zip) values is not implemented.", "not-implemented"
                )
            return checked(result)

        handlers["HAS_ZIP"] = invoke_zip
    return handlers


def _member_handlers(
    name: str, projection: StoredPropertyProjection, context: _SqlQueryContext
) -> Iterator[tuple[str, Mapping[str, Callable[..., Any]]]]:
    """Yield the dotted-key handlers of every queryable (nested) member of ``projection``."""
    for member_name, member in projection.members.items():
        key = f"{name}.{member_name}"
        if member.query is not None or member.zip_query is not None:
            yield key, _projection_handlers(member, context)
        yield from _member_handlers(key, member, context)


def _null_handlers(context: _SqlQueryContext) -> Mapping[str, Callable[..., Any]]:
    return {
        "comparison": lambda entry, operator, value, variable: _sql_unknown(),
        "stringmatching": lambda entry, value, operator, variable: _sql_unknown(),
        "HAS": lambda entry, ops, values, variable, operator: _sql_unknown(),
        "HAS_ZIP": lambda owner, literal, variable, has_type: _sql_unknown(),
        "length": lambda entry, operator, value, variable: _sql_unknown(),
        "unknown": lambda entry, variable, operator: (
            context.always_true() if operator == "IS_UNKNOWN" else context.always_false()
        ),
    }


def _column_value(context: _SqlQueryContext, name: str) -> _SqlValue:
    """Return one store-managed root column value."""
    return _SqlValue(context._root.alias.c[name])


def _public_id_value(
    context: _SqlQueryContext, prefix: str, *, revisions: bool = False, alternatives: bool = False
) -> _SqlValue:
    """The source-prefixed public id as one portable SQL string expression.

    Alternatives render a composite ``<prefix><id>~<kind>`` id by concatenating
    the plain lineage id with its ``alt_kind``, mirroring the plain prefix
    concatenation used everywhere else.
    """
    if alternatives:
        composite = context._root.alias.c["id"] + sqlalchemy.literal("~") + context._root.alias.c[ALT_KIND_COLUMN]
        if prefix:
            composite = sqlalchemy.literal(prefix) + composite
        return _SqlValue(composite)
    column = "immutable_id" if revisions else "id"
    if not prefix:
        return _column_value(context, column)
    return _SqlValue(sqlalchemy.literal(prefix) + context._root.alias.c[column])


def _column_handlers(context: _SqlQueryContext, name: str) -> Mapping[str, Callable[..., Any]]:
    value = _column_value(context, name)
    return {
        "comparison": lambda entry, operator, literal, variable: context.compare(
            value, operator, context.constant(literal)
        ),
        "stringmatching": lambda entry, literal, operator, variable: context.compare(
            value, operator, context.constant(literal)
        ),
        "unknown": lambda entry, variable, operator: (
            context.always_false() if operator == "IS_UNKNOWN" else context.always_true()
        ),
    }


def _id_handlers(
    context: _SqlQueryContext, prefix: str, *, revisions: bool = False, alternatives: bool = False
) -> Mapping[str, Callable[..., Any]]:
    value = _public_id_value(context, prefix, revisions=revisions, alternatives=alternatives)
    return {
        "comparison": lambda entry, operator, literal, variable: context.compare(
            value, operator, context.constant(literal)
        ),
        "stringmatching": lambda entry, literal, operator, variable: context.compare(
            value, operator, context.constant(literal)
        ),
        "unknown": lambda entry, variable, operator: (
            context.always_false() if operator == "IS_UNKNOWN" else context.always_true()
        ),
    }


# The ``.id`` HAS handler of a relationship a backing has no field or link for: its rows
# carry an empty relationship, so they answer as a row whose reference is NULL does
# (``HAS ONLY`` matches vacuously, every other ``HAS`` form matches nothing).
_EMPTY_RELATIONSHIP_HANDLERS: Final[Mapping[str, Callable[..., Any]]] = MappingProxyType(
    {
        "HAS": lambda entry, ops, values, variable, has_type: (
            variable.always_true() if has_type == "HAS_ONLY" else variable.always_false()
        )
    }
)


def _type_handlers(entry_type: str) -> Mapping[str, Callable[..., Any]]:
    return {
        "comparison": lambda entry, operator, literal, variable: constant_comparison_handler(
            entry_type, operator, literal, variable
        ),
        "stringmatching": lambda entry, literal, operator, variable: constant_stringmatching_handler(
            entry_type, literal, operator, variable
        ),
        "unknown": lambda entry, variable, operator: (
            variable.always_false() if operator == "IS_UNKNOWN" else variable.always_true()
        ),
    }


def _served_type_for_target(store: SqlStore, target: type) -> str | None:
    """Return the served (wire) relationship-type name for a related backing class.

    Mirrors the reverse-serving derivation: an unmapped target falls back to its
    family's served (wire) name, then its internal type. Returns ``None`` when
    the target is not a configured entry family (so the relationship cannot be
    named and is not registered).

    :param store: The SQL store whose configured families supply the mapping.
    :param target: The related backing class to name.
    :return: The served relationship-type name, or ``None`` when unconfigured.
    """
    internal = store._entry_record_types.get(target)
    if internal is None:
        return None
    family_layout = store._family_for_backing(target)
    served = _served_definition(family_layout) if family_layout is not None else None
    return served.name if served is not None else internal[0]


def _edge_source(store: SqlStore, family: StrongLinkFamily, field_name: str) -> tuple[Any, Any, FieldSpec, str]:
    """Resolve one StrongLink edge field to its ``(run table, child table, field spec, parent fk name)``."""
    spec = family.schema.field(field_name)
    assert spec.child is not None
    return (
        store._table(family.schema.table_name),
        store._table(spec.child.table_name),
        spec,
        _parent_sid_column(family.schema.table_name),
    )


def _prefixed_has_handlers(handler: Mapping[str, Callable[..., Any]], prefix: str) -> Mapping[str, Callable[..., Any]]:
    """Translate public target ids back to stored ids without accepting another mount."""
    if not prefix:
        return handler

    def has(entry: str, ops: Any, values: Any, variable: Any, has_type: str) -> Any:
        raw = [
            (value[len(prefix) :] if isinstance(value, str) and value.startswith(prefix) else None) for value in values
        ]
        return handler["HAS"](entry, ops, raw, variable, has_type)

    return {"HAS": has}


def _forward_edge_has_handlers(
    store: SqlStore,
    families_fields: list[tuple[StrongLinkFamily, str]],
    source_map: RelationshipSourceMap | None = None,
) -> Mapping[str, Callable[..., Any]]:
    """A forward StrongLink ``.id`` HAS handler over the filtered run's own edges.

    A run matches when one of its ``field_name`` edges names a listed target
    (``edge.entry_id``), keyed on the filtered run row's own sid — so
    per-revision on ``~revs``. ``HAS``/``HAS ANY``/``HAS ALL`` are inverted to
    ``run.sid IN (link rows of the matching edges)``, which the edge-id and
    link-edge indexes drive without visiting every run. Fields sharing one
    forward wire key OR their per-field clauses. ``HAS ALL`` ANDs one such
    (OR-of-fields) clause per value, ``HAS ANY`` matches any value, and
    ``HAS ONLY`` is the correlated ``NOT EXISTS`` complement (an edge-less run
    matches vacuously).

    :param store: The SQL store backing the run family.
    :param families_fields: The ``(family, field)`` pairs sharing one forward wire key.
    :param source_map: Resolved mount prefixes, selected by each edge's actual target type.
    :return: A handler mapping containing the ``HAS`` operation.
    """
    sources = [_edge_source(store, family, field_name) for family, field_name in families_fields]

    def one_source(
        source: tuple[Any, Any, FieldSpec, str],
        outer_sid: Any,
        edge_predicate: Callable[[Any], Any],
        correlated: bool,
    ) -> Any:
        _run_table, child_table, spec, parent_fk = source
        child_alias = child_table.alias()
        joined, edge_alias = edge_rows(store, spec, child_alias)
        if not correlated:
            # Inverted: the edge-id indexes locate the matching edges, the link
            # table's edge-column index their runs; no per-run probe.
            return outer_sid.in_(
                sqlalchemy.select(child_alias.c[parent_fk]).select_from(joined).where(edge_predicate(edge_alias))
            )
        statement = (
            sqlalchemy.select(sqlalchemy.literal(1))
            .select_from(joined)
            .where(child_alias.c[parent_fk] == outer_sid, edge_predicate(edge_alias))
        )
        return sqlalchemy.exists(statement)

    def has_handler(entry: str, ops: Any, values: Any, search_variable: SqlVariable, has_type: str) -> _SqlPredicate:
        outer_sid = search_variable._alias.c[SID_COLUMN]
        # HAS ONLY tests every edge of a run against the complement, which no
        # edge-id index can drive; it keeps the per-run NOT EXISTS.
        correlated = has_type == "HAS_ONLY"

        def any_source(edge_predicate: Callable[[Any], Any]) -> Any:
            return sqlalchemy.or_(*(one_source(source, outer_sid, edge_predicate, correlated) for source in sources))

        def matches(row: Any, selected: Sequence[Any]) -> Any:
            if source_map is None:
                return row.c["entry_id"].in_(selected)
            return edge_public_id_in(store, row, selected, source_map.prefixes, source_map.target_backings)

        clause = _has_family_clause(has_type, values, any_source, matches)
        return _SqlPredicate(_bool_clause(clause), correlation_depth=1)

    return {"HAS": has_handler}


def _reverse_edge_has_handlers(
    store: SqlStore,
    families_fields: list[tuple[StrongLinkFamily, str]],
    internal_target: str,
    source_map: RelationshipSourceMap | None = None,
    alternatives: bool = False,
) -> Mapping[str, Callable[..., Any]]:
    """A reverse StrongLink ``.id`` HAS handler naming the runs that point at each row.

    The filtered row (a data entry) matches when a run's edge names it exactly
    (``entry_type``/``entry_id`` against the raw stored id of a main, or the
    composite ``<id>~<kind>`` of a named alternative) and
    that run is a lineage's latest main revision (the same constraint the
    reverse serving applies). The reverse edges of ALL run families/backings
    sharing one reverse wire key OR their per-source ``EXISTS`` — serving merges
    a target's reverse edges over every backing, so filtering must too. ``HAS
    ALL`` ANDs one (OR-of-sources) ``EXISTS`` per run id, ``HAS ANY`` matches
    any listed run, and ``HAS ONLY`` is the ``NOT EXISTS`` complement (an
    unreferenced row matches vacuously).

    :param store: The SQL store backing the run families.
    :param families_fields: The ``(family, field)`` pairs sharing one reverse wire key.
    :param internal_target: The filtered family's internal (unprefixed) type name.
    :param source_map: Resolved reverse mounts whose forward mapping points to this source.
    :param alternatives: Whether the filtered stream serves named alternatives.
    :return: A handler mapping containing the ``HAS`` operation.
    """
    sources = [
        (_edge_source(store, family, field_name), prefix)
        for family, field_name in families_fields
        for prefix in (source_map.reverse_prefixes.get(family.backing, ()) if source_map is not None else ("",))
    ]

    def one_exists(
        source: tuple[Any, Any, FieldSpec, str],
        prefix: str,
        outer_id: Any,
        run_id_predicate: Callable[[Any], Any],
    ) -> Any:
        run_table, child_table, spec, parent_fk = source
        run_alias = run_table.alias()
        child_alias = child_table.alias()
        edges, edge_alias = edge_rows(
            store, spec, child_alias, run_alias.join(child_alias, child_alias.c[parent_fk] == run_alias.c[SID_COLUMN])
        )
        statement = (
            sqlalchemy.select(sqlalchemy.literal(1))
            .select_from(edges)
            .where(
                edge_alias.c["entry_type"] == internal_target,
                edge_alias.c["entry_id"] == outer_id,
                latest_main_condition(run_table, run_alias),
                run_id_predicate(sqlalchemy.literal(prefix) + run_alias.c["id"] if prefix else run_alias.c["id"]),
            )
        )
        return sqlalchemy.exists(statement)

    def has_handler(entry: str, ops: Any, values: Any, search_variable: SqlVariable, has_type: str) -> _SqlPredicate:
        row = search_variable._alias
        outer_id = row.c["id"] + sqlalchemy.literal("~") + row.c[ALT_KIND_COLUMN] if alternatives else row.c["id"]

        def any_source(run_id_predicate: Callable[[Any], Any]) -> Any:
            return sqlalchemy.or_(
                sqlalchemy.false(),
                *(one_exists(source, prefix, outer_id, run_id_predicate) for source, prefix in sources),
            )

        clause = _has_family_clause(has_type, values, any_source, lambda run_id, selected: run_id.in_(selected))
        return _SqlPredicate(_bool_clause(clause), correlation_depth=1)

    return {"HAS": has_handler}


def _has_family_clause(
    has_type: str,
    values: Any,
    any_source: Callable[[Callable[[Any], Any]], Any],
    matches: Callable[[Any, Sequence[Any]], Any],
) -> Any:
    """Compose one HAS-family clause from a per-value EXISTS-over-sources builder.

    ``any_source(predicate)`` yields the OR (across edge sources) of the
    correlated ``EXISTS`` constrained by ``predicate`` on a matched row alias.

    :param has_type: The ``HAS_ALL``/``HAS_ANY``/``HAS_ONLY`` operator.
    :param values: The filter id values.
    :param any_source: The OR-of-sources EXISTS builder for one row predicate.
    :param matches: ``(row, values) -> clause`` testing whether a matched row's id is one of ``values``.
    :return: The composed SQL boolean clause.
    :raises FilterTranslationError: If ``has_type`` is not a supported set operator.
    """

    if has_type == "HAS_ANY":
        return any_source(lambda row: matches(row, values))
    if has_type == "HAS_ALL":

        def match_value(value: Any) -> Any:
            return any_source(lambda row: matches(row, [value]))

        return sqlalchemy.and_(*(match_value(value) for value in values))
    if has_type == "HAS_ONLY":
        return sqlalchemy.not_(any_source(lambda row: sqlalchemy.not_(matches(row, values))))
    raise FilterTranslationError("Unexpected set operator type: " + str(has_type), "internal")


def _union_has_handlers(
    per_field: list[Mapping[str, Callable[..., Any]]],
) -> Mapping[str, Callable[..., Any]]:
    """A typed-relationship ``.id`` HAS handler over the UNION of several fields' targets.

    Used when one backing declares several reference/child fields (or exposed
    weak links) whose targets serve under the SAME wire entry type: the served
    relationship lists all of their targets, so the filter must treat the id
    list as their union rather than one field's. ``HAS ANY`` ORs the per-field
    ``HAS ANY``; ``HAS ALL`` ANDs, per required value, the OR over fields of a
    single-value ``HAS ANY`` (each value may be reached through any field);
    ``HAS ONLY`` ANDs the per-field ``HAS ONLY`` (every field's targets inside
    the allowed set — the union is a subset iff each part is, and an edgeless
    row still matches vacuously).

    :param per_field: The per-field handler mappings contributing to one wire type.
    :return: A handler mapping containing the ``HAS`` operation.
    :raises FilterTranslationError: If an unexpected set operator is supplied.
    """

    def has_handler(entry: str, ops: Any, values: Any, search_variable: Any, has_type: str) -> Any:
        def combine(parts: Iterator[Any], conjunction: bool) -> Any:
            combined = next(parts)
            for part in parts:
                combined = combined & part if conjunction else combined | part
            return combined

        def any_field(selected: Any) -> Any:
            return combine(
                (handler["HAS"](entry, ops, selected, search_variable, "HAS_ANY") for handler in per_field), False
            )

        if has_type == "HAS_ANY":
            return any_field(values)
        if has_type == "HAS_ALL":
            return combine((any_field([value]) for value in values), True)
        if has_type == "HAS_ONLY":
            return combine(
                (handler["HAS"](entry, ops, values, search_variable, "HAS_ONLY") for handler in per_field), True
            )
        raise FilterTranslationError("Unexpected set operator type: " + str(has_type), "internal")

    return {"HAS": has_handler}


def _empty_related_resolver(related_type: str, sub_ast: FilterAst) -> tuple[str, ...]:
    """The stored route's fallback depth-1 related-property resolver (matches nothing).

    Used when no real resolver is supplied (id-only fetch/probe/audit paths, and
    directly constructed federations). Returning no ids yields the matches-nothing
    behavior rather than raising not-implemented, while ``<type>.id HAS ...`` is
    still served directly by its registered handler. A real depth-1 resolver
    (built by :func:`~httk.store.backend.sql.stored_federation.related_property_resolver_factory`
    and threaded through :meth:`StoredPropertySqlPlan.candidate_searchers`) collects the
    sibling family's own matching ids and replaces this fallback.

    :param related_type: The related entry type named by the dotted filter.
    :param sub_ast: The sub-filter with the ``<related_type>.`` prefix stripped.
    :return: An empty tuple (no matching related ids).
    """
    return ()


def _response_json_value(value: object) -> Any:
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, fractions.Fraction | decimal.Decimal):
        return float(value)
    if isinstance(value, datetime.datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("stored-property response timestamps must be timezone-aware")
        return value.astimezone(datetime.UTC).isoformat()
    if isinstance(value, FracVector):
        if value.dim in ((), (0,)):
            return []
        return _response_json_value(value.to_fractions())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _response_json_value(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("stored-property response dictionaries must have string keys")
        return {key: _response_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_response_json_value(item) for item in value]
    to_float = getattr(value, "to_float", None)
    if callable(to_float):
        return float(cast(Any, to_float)())
    raise TypeError(f"stored-property response cannot serialize {type(value).__name__}")


def _scope(value: object) -> _SqlScope:
    if not isinstance(value, _SqlScope):
        raise StoredPropertySqlConfigurationError("stored-property query callback received a foreign scope")
    return value


def _correlated_count(statement: sqlalchemy.Select[Any]) -> sqlalchemy.ColumnElement[Any]:
    """Return a correlated ``count`` subquery that is ``0``, never NULL, for a parent without matches.

    ClickHouse's correlated-subquery decorrelation rewrites a correlated count
    into a join and aggregation and yields ``NULL`` for parents without
    matching rows, so ``count = 0`` / ``NOT count > 0`` silently drop them.
    ``coalesce`` restores SQL's empty-set count on every dialect and is a
    no-op where the subquery is already never NULL.
    """
    return sqlalchemy.func.coalesce(statement.scalar_subquery(), 0)


def _scope_from(scope: _SqlScope) -> tuple[sqlalchemy.FromClause, ...]:
    """Return local aliases, falling back to the root alias for a root scope."""
    return (scope.alias,) if not scope.froms else scope.froms


def _scope_ancestors(scope: _SqlScope) -> tuple[sqlalchemy.FromClause, ...]:
    """All aliases supplied by the parent query, kept in stable identity order."""
    result: list[sqlalchemy.FromClause] = []
    for alias in (*scope.ancestors, *scope.froms, scope.alias):
        if not any(alias is existing for existing in result):
            result.append(alias)
    return tuple(result)


def _codec_literals(left: _SqlValue, right: _SqlValue) -> tuple[_SqlValue, _SqlValue]:
    """Encode a raw literal through the codec of the field it is compared with."""
    if left.codec is not None and right.literal is not _NO_LITERAL:
        right = _codec_literal(right, left.codec, left.exact_element is not None)
    elif right.codec is not None and left.literal is not _NO_LITERAL:
        left = _codec_literal(left, right.codec, right.exact_element is not None)
    return left, right


def _timestamp_literals(left: _SqlValue, right: _SqlValue) -> tuple[_SqlValue, _SqlValue]:
    """Convert a literal beside the store timestamp into store units."""
    if left.operand_converter is not None and right.literal is not _NO_LITERAL:
        right = dataclasses.replace(
            right,
            element=sqlalchemy.literal(left.operand_converter(right.literal)),
            literal=_NO_LITERAL,
        )
    elif right.operand_converter is not None and left.literal is not _NO_LITERAL:
        left = dataclasses.replace(
            left,
            element=sqlalchemy.literal(right.operand_converter(left.literal)),
            literal=_NO_LITERAL,
        )
    return left, right


def _codec_literal(value: _SqlValue, codec: ValueCodec, needs_exact: bool) -> _SqlValue:
    """Render one callback literal in a field codec's persisted query domain."""
    raw = value.literal
    if codec.name == "datetime" and isinstance(raw, str):
        raw = _parse_rfc3339_datetime(raw)
    if not isinstance(raw, codec.python_type):
        raise QueryLiteralError(f"{codec.name} property requires a {codec.python_type.__name__} literal")
    try:
        encoded = codec.encode(raw)
    except (TypeError, ValueError) as error:
        raise QueryLiteralError(f"invalid {codec.name} property literal") from error
    try:
        query_index = next(index for index, (suffix, _kind) in enumerate(codec.columns) if suffix == codec.query_suffix)
    except StopIteration as error:  # pragma: no cover - ValueCodec registration validates this convention
        raise StoredPropertySqlConfigurationError(f"{codec.name} codec has no query column") from error
    exact_element = None
    if needs_exact:
        try:
            exact_index = next(index for index, (suffix, _kind) in enumerate(codec.columns) if suffix == "_exact")
        except StopIteration as error:  # pragma: no cover - field/schema codec inconsistency
            raise StoredPropertySqlConfigurationError(f"{codec.name} codec has no exact column") from error
        exact_element = sqlalchemy.literal(encoded[exact_index])
    return _SqlValue(sqlalchemy.literal(encoded[query_index]), exact_element=exact_element)


def _parse_rfc3339_datetime(value: str) -> datetime.datetime:
    """Parse an OPTIMADE timestamp literal so the datetime codec can canonicalize it."""
    if _RFC3339_TIMESTAMP.fullmatch(value) is None:
        raise QueryLiteralError("timestamp property requires an RFC 3339 literal")
    normalized_text = value.replace("t", "T", 1)
    if normalized_text.endswith(("Z", "z")):
        normalized_text = normalized_text[:-1] + "+00:00"
    try:
        parsed = datetime.datetime.fromisoformat(normalized_text)
    except ValueError as error:
        raise QueryLiteralError("timestamp property requires an RFC 3339 literal") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise QueryLiteralError("timestamp property requires an RFC 3339 UTC offset")
    return parsed


def _correlate_nested(
    clause: sqlalchemy.ColumnElement[bool], aliases: tuple[sqlalchemy.FromClause, ...]
) -> sqlalchemy.ColumnElement[bool]:
    """Correlate subqueries in one scope predicate to that scope's local aliases.

    A declaration can construct a descendant scope before placing it inside
    ``exists(parent, ...)``.  The descendant query must then see the parent
    aliases from that outer query rather than add same-named local aliases of
    its own.  SQLAlchemy only applies ``correlate`` to the immediate SELECT,
    so walk the predicate tree and make that relationship explicit for every
    nested EXISTS or scalar subquery.
    """

    def replace(node: sqlalchemy.ClauseElement) -> sqlalchemy.ClauseElement | None:
        if isinstance(node, Exists | ScalarSelect):
            return cast(Any, node).correlate(*aliases)
        return None

    return cast(
        sqlalchemy.ColumnElement[bool],
        cast(Any, replacement_traverse)(clause, {}, replace),
    )


def _value(value: object) -> _SqlValue:
    if not isinstance(value, _SqlValue):
        raise StoredPropertySqlConfigurationError("stored-property query callback received a foreign value")
    return value


def _predicate(value: object) -> _SqlPredicate:
    if isinstance(value, SqlExpression):
        return _SqlPredicate(
            value.where_clause,
            correlation_depth=value.correlation_depth,
        )
    if not isinstance(value, _SqlPredicate):
        raise StoredPropertySqlConfigurationError("stored-property query callback received a foreign predicate")
    return value


def _sql_unknown() -> _SqlPredicate:
    """A SQL UNKNOWN predicate, which stays unknown under boolean negation."""
    return _SqlPredicate(cast(sqlalchemy.ColumnElement[bool], sqlalchemy.null()))


def _is_null(value: sqlalchemy.ColumnElement[Any]) -> bool:
    return isinstance(value, Null)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
