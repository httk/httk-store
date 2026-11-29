"""Stored-property plans and exact query contexts for MongoDB.

The context builds the frozen neutral AST in :mod:`httk.store.backend.mongo.evaluator`.
MongoDB supplies a conservative candidate stream and the existing verified
iterator evaluates that AST over hydrated backing records.
"""

import dataclasses
import datetime
import decimal
import fractions
import functools
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, cast

from httk.core import (
    EntryTypeDefinition,
    FracVector,
    PropertyDefinition,
    known_definition_prefixes,
)
from httk.core.optimade import FilterAst, parse_optimade_filter
from httk.core.storage import (
    QueryLiteralError,
    StoredPropertyProjection,
    ZipLiteral,
    stored_property_projections,
)

from httk.store.backend.schema import FieldSpec, SchemaError, _large_refusal, resolve_schema
from httk.store.query.optimade_filters import (
    FilterTranslationError,
    HandlerTable,
    translate_filter_ast,
)
from httk.store.query.protocols import SearchResult
from httk.store.storage_layout import family_entry_type_definition
from httk.store.store_timestamp import ns_operand_to_store_units

from .evaluator import (
    MongoPredicate,
    MongoScope,
    MongoValue,
    canonical_predicate,
    evaluate,
)
from .mapping import collection_name_for
from .searcher import MongoField, MongoSearcher, MongoVariable

__all__ = [
    "MongoStoredPropertyCandidateStream",
    "MongoStoredPropertyConfigurationError",
    "MongoStoredPropertyPlan",
    "stored_property_mongo_plan",
]

_CORE_PROPERTIES = frozenset(("id", "type"))
_INTRINSIC_PROPERTIES = frozenset(("id", "type", "immutable_id", "_httk_id", "_httk_kind"))
_RFC3339_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})\Z",
    re.IGNORECASE,
)


class MongoStoredPropertyConfigurationError(ValueError):
    """A Mongo entry family cannot realize its stored-property declaration."""


class _MongoQueryContext:
    """Mongo implementation of httk-core's neutral ``QueryContext`` protocol."""

    def __init__(self, backing: type, store: Any | None = None) -> None:
        self._next_scope = 0
        self._store = store
        self._root = self._new_scope(resolve_schema(backing))

    def _new_scope(
        self,
        schema: Any,
        parent: MongoScope | None = None,
        relationship: FieldSpec | None = None,
        *,
        scalar_child: bool = False,
    ) -> MongoScope:
        result = MongoScope(
            self._next_scope,
            schema,
            parent,
            relationship,
            scalar_child=scalar_child,
            context=self,
        )
        self._next_scope += 1
        return result

    def field(self, name: str) -> MongoValue:
        return self._field(self._root, name)

    def scope(self, name: str) -> MongoScope:
        return self._scope(self._root, name)

    def constant(self, value: object) -> MongoValue:
        return MongoValue("constant", literal=value)

    def null(self) -> MongoValue:
        return MongoValue("null")

    def always_true(self) -> MongoPredicate:
        return MongoPredicate("constant", (True,))

    def always_false(self) -> MongoPredicate:
        return MongoPredicate("constant", (False,))

    def compare(self, left: MongoValue, operator: str, right: MongoValue) -> MongoPredicate:
        if operator not in {"=", "!=", "<", "<=", ">", ">=", "CONTAINS", "STARTS", "ENDS"}:
            raise FilterTranslationError(
                f"stored-property comparison operator {operator!r} is not implemented; the property's"
                " StoredPropertyProjection query callback must handle it rather than forward it to compare()",
                "not-implemented",
            )
        left, right = self._coerce_literals(_value(left), _value(right))
        if operator == "=":
            return self.equal(left, right)
        return MongoPredicate("compare", (left, operator, right))

    def equal(self, left: MongoValue, right: MongoValue) -> MongoPredicate:
        left, right = self._coerce_literals(_value(left), _value(right))
        return MongoPredicate("compare", (left, "=", right))

    def exact_equal(self, left: MongoValue, right: MongoValue) -> MongoPredicate:
        left, right = self._coerce_literals(_value(left), _value(right))
        return MongoPredicate("compare", (left, "=", right))

    def is_null(self, value: MongoValue) -> MongoPredicate:
        return MongoPredicate("is_null", (_value(value),))

    def exists(self, scope: MongoScope, predicate: MongoPredicate) -> MongoPredicate:
        return MongoPredicate("exists", (_scope(scope), _predicate(predicate)))

    def filtered(self, scope: MongoScope, predicate: MongoPredicate) -> MongoScope:
        target = _scope(scope)
        return replace(target, filter_predicate=_predicate(predicate))

    def count(self, scope: MongoScope) -> MongoValue:
        return MongoValue("count", scope=_scope(scope))

    def aligned(self, *scopes: MongoScope) -> tuple[MongoScope, ...]:
        targets = tuple(_scope(scope) for scope in scopes)
        if len(targets) < 2:
            raise MongoStoredPropertyConfigurationError("aligned needs at least two sibling list scopes")
        parent = targets[0].parent
        for target in targets:
            if (
                parent is None
                or target.parent != parent
                or target.relationship is None
                or target.relationship.role != "child"
                or target.filter_predicate is not None
                or target.aligned
            ):
                raise MongoStoredPropertyConfigurationError(
                    "aligned scopes must be unfiltered list children of one parent scope"
                )
        group = tuple(cast(FieldSpec, target.relationship) for target in targets)
        identifier = self._next_scope  # One fresh identifier binds the whole group.
        self._next_scope += 1
        return tuple(
            replace(target, identifier=identifier, aligned=group, aligned_index=index)
            for index, target in enumerate(targets)
        )

    def distinct_count(self, scope: MongoScope, value: MongoValue) -> MongoValue:
        target, selected = _scope(scope), _value(value)
        if selected.scope is not target:
            raise MongoStoredPropertyConfigurationError("distinct_count value must belong to its scope")
        return MongoValue("distinct_count", scope=target, value=selected)

    def scaled_exact_equal(
        self,
        left: MongoValue,
        left_factor: MongoValue,
        right: MongoValue,
        right_factor: MongoValue,
    ) -> MongoPredicate:
        return MongoPredicate(
            "scaled",
            tuple(_value(item) for item in (left, left_factor, right, right_factor)),
        )

    def and_(self, *predicates: MongoPredicate) -> MongoPredicate:
        result = self.always_true()
        for predicate in predicates:
            result &= _predicate(predicate)
        return result

    def or_(self, *predicates: MongoPredicate) -> MongoPredicate:
        result = self.always_false()
        for predicate in predicates:
            result |= _predicate(predicate)
        return result

    def not_(self, predicate: MongoPredicate) -> MongoPredicate:
        return ~_predicate(predicate)

    def when_known(self, known: MongoPredicate, predicate: MongoPredicate) -> MongoPredicate:
        return MongoPredicate("when_known", (_predicate(known), _predicate(predicate)))

    def _field(self, scope: MongoScope, name: str) -> MongoValue:
        if name == "store_timestamp":
            if self._store is None or not self._store.store_timestamps:
                raise MongoStoredPropertyConfigurationError(
                    "store_timestamp queries require MongoStore(store_timestamps=True)"
                )
            if scope.parent is not None:
                raise MongoStoredPropertyConfigurationError("store_timestamp is only available on parent scopes")
            return MongoValue("store_timestamp", scope=scope, field=name)
        if name == "logical_id":
            # The store-managed lineage id: unconditional (no store_timestamps
            # requirement) and unscaled. Parent-only, like store_timestamp.
            if scope.parent is not None:
                raise MongoStoredPropertyConfigurationError("logical_id is only available on parent scopes")
            return MongoValue("logical_id", scope=scope, field=name)
        if scope.scalar_child:
            if scope.relationship is None or name not in {
                "value",
                scope.relationship.field,
            }:
                raise MongoStoredPropertyConfigurationError("scalar child scopes use field('value')")
            return MongoValue("field", scope=scope, field=name, spec=scope.relationship)
        if name.endswith("_present"):
            try:
                child_spec = scope.schema.field(name.removesuffix("_present"))
            except SchemaError:
                child_spec = None
            if child_spec is not None and child_spec.role == "child" and child_spec.optional:
                return MongoValue("present", scope=scope, field=child_spec.field)
        try:
            spec = scope.schema.field(name)
        except SchemaError as error:
            raise MongoStoredPropertyConfigurationError(str(error)) from error
        if spec.child is not None and spec.child.large:
            raise MongoStoredPropertyConfigurationError(_large_refusal(scope.schema.cls, name))
        if spec.role not in {"scalar", "encoded"}:
            raise MongoStoredPropertyConfigurationError(
                f"{scope.schema.cls.__name__}.{name} is not a scalar query field"
            )
        return MongoValue("field", scope=scope, field=name, spec=spec)

    def _scope(self, parent: MongoScope, name: str) -> MongoScope:
        try:
            spec = parent.schema.field(name)
        except SchemaError as error:
            raise MongoStoredPropertyConfigurationError(str(error)) from error
        if spec.role == "reference":
            assert spec.target is not None
            return self._new_scope(resolve_schema(spec.target), parent, spec)
        if spec.role != "child" or spec.child is None:
            raise MongoStoredPropertyConfigurationError(
                f"{parent.schema.cls.__name__}.{name} is not a child or reference scope"
            )
        if spec.child.large:
            raise MongoStoredPropertyConfigurationError(_large_refusal(parent.schema.cls, name))
        if spec.child.inline is not None:
            # Inline elements are the scope's items, read like the fields of an element record.
            return self._new_scope(spec.child.inline, parent, spec)
        return self._new_scope(
            resolve_schema(spec.target) if spec.target is not None else parent.schema,
            parent,
            spec,
            scalar_child=spec.target is None,
        )

    @staticmethod
    def _coerce_literals(left: MongoValue, right: MongoValue) -> tuple[MongoValue, MongoValue]:
        if left.kind == "store_timestamp" and right.kind == "constant" and right.literal is not None:
            assert left.scope is not None
            store = left.scope.context._store
            assert store is not None
            right = replace(
                right,
                literal=ns_operand_to_store_units(right.literal, store.store_timestamp_resolution),
            )
        elif right.kind == "store_timestamp" and left.kind == "constant" and left.literal is not None:
            assert right.scope is not None
            store = right.scope.context._store
            assert store is not None
            left = replace(
                left,
                literal=ns_operand_to_store_units(left.literal, store.store_timestamp_resolution),
            )
        elif left.spec is not None and right.kind == "constant":
            right = replace(right, literal=_literal_for(left.spec, right.literal))
        elif right.spec is not None and left.kind == "constant":
            left = replace(left, literal=_literal_for(right.spec, left.literal))
        return left, right


@dataclass(frozen=True, slots=True)
class _BackingPlan:
    backing: type
    projections: Mapping[str, StoredPropertyProjection]


@dataclass(frozen=True, slots=True)
class MongoStoredPropertyCandidateStream:
    """An ID-only Mongo candidate stream for a configured concrete backing."""

    backing: type
    backing_name: str
    searcher: Any
    sort_count: int
    timestamp_output: bool = False


class _ConstantSortSearcher:
    """Inject backing-constant sort values into a Mongo candidate projection.

    MongoDB need not sort on a value that is constant for the backing (the
    family ``type``, or ``None`` for a nullable property the backing does not
    project), but federation's merge contract consumes sort values
    positionally.  This adapter restores those values in exactly the requested
    positions while delegating query execution and limits to the real Mongo
    searcher.
    """

    def __init__(self, searcher: MongoSearcher, sort_count: int, constants: Mapping[int, object]) -> None:
        self._searcher = searcher
        self._sort_count = sort_count
        self._constants = constants

    def set_limit(self, limit: int) -> None:
        self._searcher.set_limit(limit)

    def _matches(self) -> Iterator[SearchResult]:
        for result in self._searcher._matches():
            # Four fixed outputs precede the sort values: sid, id, immutable_id, alt_kind.
            values = iter(result.values[4:])
            sort_values = tuple(
                self._constants[index] if index in self._constants else next(values)
                for index in range(self._sort_count)
            )
            tail = tuple(values)
            names = (
                "sid",
                "id",
                "immutable_id",
                "alt_kind",
                *(f"sort_{index}" for index in range(self._sort_count)),
                *(("store_timestamp",) if tail else ()),
            )
            yield SearchResult(
                (
                    result.values[0],
                    result.values[1],
                    result.values[2],
                    result.values[3],
                    *sort_values,
                    *tail,
                ),
                names,
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._searcher, name)


class MongoStoredPropertyPlan:
    """Stored-property responses and verified Mongo candidate plans for one family."""

    def __init__(
        self,
        store: Any,
        family: type,
        layout: Any,
        entry_type: str,
        definition: EntryTypeDefinition,
        backings: tuple[_BackingPlan, ...],
    ) -> None:
        (
            self.store,
            self.family,
            self.layout,
            self.entry_type,
            self.definition,
            self._backings,
        ) = (
            store,
            family,
            layout,
            entry_type,
            definition,
            backings,
        )
        self._fulltypes: dict[tuple[bool, bool], Mapping[str, str]] = {}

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
        return tuple(item.backing for item in self._backings)

    def records(self) -> Iterator[Mapping[str, Any]]:
        for backing in self._backings:
            searcher = self.store.searcher(only_latest=False)
            variable = searcher.variable(backing.backing)
            searcher._output(variable, "record")
            for result in searcher._matches():
                yield self.response_row(backing.backing, result[0][0])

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
    ) -> tuple[MongoSearcher, ...]:
        ast = parse_optimade_filter(filter_string) if isinstance(filter_string, str) else filter_string
        return tuple(
            self._searcher_for(
                item,
                ast,
                sort,
                public_id_prefix,
                candidate=False,
                as_of=as_of,
                only_latest=only_latest,
                revisions=revisions,
                alternatives=alternatives,
            )[0]
            for item in self._backings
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
    ) -> tuple[MongoStoredPropertyCandidateStream, ...]:
        ast = parse_optimade_filter(filter_string) if isinstance(filter_string, str) else filter_string
        streams: list[MongoStoredPropertyCandidateStream] = []
        for backing, name in zip(self._backings, self.layout.record_names, strict=True):
            searcher, variable, sorts = self._searcher_for(
                backing,
                ast,
                sort,
                public_id_prefix,
                candidate=True,
                as_of=as_of,
                only_latest=only_latest,
                revisions=revisions,
                alternatives=alternatives,
            )
            searcher._output(variable.sid, "sid")
            searcher._output(self._public_id_field(variable, ""), "id")
            searcher._output(self._immutable_id_field(variable), "immutable_id")
            # A fourth fixed output carries the raw alt_kind (absent -> None for
            # mains) so a federation can render composite alternative ids.
            searcher._output(self._alt_kind_field(variable), "alt_kind")
            for index, value in enumerate(sorts):
                searcher._output(value, f"sort_{index}")
            timestamp_output = self.store.store_timestamps
            if timestamp_output:
                searcher._output(cast(MongoField, variable.store_timestamp), "store_timestamp")
            constants: dict[int, object] = {
                index: self.entry_type if sort_name == "type" else None
                for index, (sort_name, _descending) in enumerate(sort)
                if sort_name == "type" or self._unprojected_nullable(backing, sort_name)
            }
            candidate_searcher: Any = _ConstantSortSearcher(searcher, len(sort), constants) if constants else searcher
            streams.append(
                MongoStoredPropertyCandidateStream(
                    backing.backing,
                    name,
                    candidate_searcher,
                    len(sort),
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
        fields: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        """Render one hydrated backing record at the protocol boundary.

        :param backing: The configured concrete record class.
        :param record: The hydrated backing record.
        :param public_id: The public id, or the record's canonical id when omitted.
        :param httk_id: The plain group entry id rendered for ``_httk_id`` when serving revisions or alternatives.
        :param revisions: Whether the row is served from a revision stream (synthesizes ``_httk_id``).
        :param kind: The alternative kind rendered for ``_httk_kind`` when serving alternatives, else ``None``.
        :param store_timestamp: An already-normalized candidate timestamp; otherwise the fallback lookup is used.
        :param fields: The response property names to render, or ``None`` to render every configured property.
        :return: The protocol response row.

        Candidate/federation rows carry this value; ``records()`` and entry-provider paths may use the fallback lookup.
        """
        configured = next((item for item in self._backings if item.backing is backing), None)
        if configured is None:
            raise MongoStoredPropertyConfigurationError(
                f"{backing.__name__} is not a configured backing for {self.family.__name__}"
            )
        result: dict[str, Any] = {
            "id": cast(Any, record).id if public_id is None else public_id,
            "type": self.entry_type,
        }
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
            if name not in _CORE_PROPERTIES:
                if name == "_httk_kind":
                    result[name] = kind
                    continue
                if name == "_httk_store_timestamp":
                    if store_timestamp is not None:
                        result[name] = store_timestamp
                    elif not self.store.store_timestamps:
                        result[name] = None
                    else:
                        sid = self.store.sid_of(record, as_record=backing)
                        found = (
                            None
                            if sid is None
                            else self.store._database.database[collection_name_for(resolve_schema(backing))].find_one(
                                {"_id": sid},
                                {"store_timestamp": 1},
                                **self.store._session_kwargs(),
                            )
                        )
                        value = None if found is None else found.get("store_timestamp")
                        result[name] = None if value is None else int(value) * self.store.store_timestamp_resolution
                    continue
                if name == "_httk_logical_id":
                    # Unconditional and unscaled: the store manages the lineage
                    # id, so no backing projection can produce it. This re-reads
                    # the document field (no candidate value is threaded here).
                    sid = self.store.sid_of(record, as_record=backing)
                    found = (
                        None
                        if sid is None
                        else self.store._database.database[collection_name_for(resolve_schema(backing))].find_one(
                            {"_id": sid},
                            {"logical_id": 1},
                            **self.store._session_kwargs(),
                        )
                    )
                    value = None if found is None else found.get("logical_id")
                    result[name] = None if value is None else int(value)
                    continue
                if name == "immutable_id":
                    result[name] = cast(Any, record).immutable_id
                    continue
                if name == "_httk_id":
                    result[name] = cast(Any, record).id if httk_id is None else httk_id
                    continue
                projection = configured.projections.get(name)
                result[name] = None if projection is None else _response_json_value(projection.response(record))
        return result

    def _searcher_for(
        self,
        backing: _BackingPlan,
        ast: FilterAst | None,
        sort: Sequence[tuple[str, bool]],
        public_id_prefix: str,
        *,
        candidate: bool,
        as_of: object = None,
        only_latest: bool = False,
        revisions: bool = False,
        alternatives: bool = False,
    ) -> tuple[MongoSearcher, MongoVariable, tuple[MongoField, ...]]:
        # Alternatives are each their own lineage, so every listed alternative
        # is its latest revision (only_latest); only_main_alt=False lets them
        # through the default mains-only filter, and the explicit alt_kind
        # not-null condition then excludes the mains themselves.
        searcher = self.store.searcher(
            as_of=as_of,
            only_latest=only_latest or alternatives,
            only_main_alt=not alternatives,
        )
        variable = searcher.variable(backing.backing)
        if alternatives:
            searcher.add(cast(MongoField, variable.alt_kind) != None)
        context = _MongoQueryContext(backing.backing, self.store)
        if ast is not None:
            try:
                predicate = translate_filter_ast(
                    ast,
                    cast(Any, variable),
                    self._property_fulltypes(revisions, alternatives),
                    self._handlers(backing, context, public_id_prefix, revisions, alternatives),
                    known_definition_prefixes(),
                    entry_type=self.entry_type,
                )
            except QueryLiteralError as error:
                raise FilterTranslationError(str(error), "invalid-value") from error
            if not isinstance(predicate, MongoPredicate):
                raise MongoStoredPropertyConfigurationError("stored-property filter produced a foreign expression")
            # The candidate query is intentionally unrestrictive unless a
            # renderer can prove a necessary condition.  Verification is the
            # authority; this cannot drop exact or UNKNOWN-sensitive matches.
            searcher.add(variable.always_true())
            identity = canonical_predicate(predicate)

            def verify(document: dict[str, Any], p=predicate, cls=backing.backing) -> bool:
                sid = int(document["_id"])
                timestamp: dict[str, object] = {}
                lineage: dict[str, object] = {}
                kind: dict[str, object] = {}

                def resolve_timestamp() -> object:
                    if "value" not in timestamp:
                        found = self.store._database.database[collection_name_for(resolve_schema(cls))].find_one(
                            {"_id": sid},
                            {"store_timestamp": 1},
                            **self.store._session_kwargs(),
                        )
                        timestamp["value"] = None if found is None else found.get("store_timestamp")
                    return timestamp["value"]

                def resolve_logical_id() -> object:
                    if "value" not in lineage:
                        found = self.store._database.database[collection_name_for(resolve_schema(cls))].find_one(
                            {"_id": sid},
                            {"logical_id": 1},
                            **self.store._session_kwargs(),
                        )
                        lineage["value"] = None if found is None else found.get("logical_id")
                    return lineage["value"]

                def resolve_alt_kind() -> object:
                    if "value" not in kind:
                        found = self.store._database.database[collection_name_for(resolve_schema(cls))].find_one(
                            {"_id": sid},
                            {"alt_kind": 1},
                            **self.store._session_kwargs(),
                        )
                        kind["value"] = None if found is None else found.get("alt_kind")
                    return kind["value"]

                return (
                    evaluate(
                        p,
                        self.store.fetch(cls, sid),
                        store_timestamp_resolver=resolve_timestamp,
                        logical_id_resolver=resolve_logical_id,
                        alt_kind_resolver=resolve_alt_kind,
                    )
                    is True
                )

            searcher.set_row_verifier(verify, identity)
        elif not candidate:
            searcher.add(variable.always_true())
        sort_fields: list[MongoField] = []
        for name, descending in sort:
            if name == "type" or self._unprojected_nullable(backing, name):
                # Constant for this backing: nothing to sort server-side; the
                # candidate adapter restores the value (None sorts last).
                continue
            field = self._sort_field(backing, variable, name, public_id_prefix, revisions, alternatives)
            searcher.add_sort(field, descending)
            if alternatives and name == "id":
                # The composite id key sorts server-side on ``f.id`` only (it
                # serves the composite ``<id>~<kind>`` sort_value for the merge),
                # so a group's kinds tie on f.id and MongoDB $sort is unstable
                # between them. Append the unique sid as a total, page-stable
                # final tiebreak; its ``_id`` path can never collide with a user
                # sort key (unlike an alt_kind key, which would clobber a
                # ``_httk_kind`` direction in the path-keyed $sort).
                searcher.add_sort(variable.sid, False)
            sort_fields.append(field)
        if not candidate:
            searcher._output(variable, "record")
        return searcher, variable, tuple(sort_fields)

    def _handlers(
        self,
        backing: _BackingPlan,
        context: _MongoQueryContext,
        prefix: str,
        revisions: bool,
        alternatives: bool,
    ) -> HandlerTable:
        handlers: dict[str, Mapping[str, Callable[..., Any]]] = {
            "id": _id_handlers(context, prefix, revisions=revisions, alternatives=alternatives),
            "type": _type_handlers(context, self.entry_type),
        }
        if revisions:
            handlers["_httk_id"] = _id_handlers(context, prefix, revisions=False)
        if alternatives:
            # ``_httk_id`` renders the plain group entry id, ``_httk_kind`` the kind.
            handlers["_httk_id"] = _id_handlers(context, prefix)
            handlers["_httk_kind"] = _alt_kind_handlers(context)
        null = _null_handlers(context)  # Stateless beyond the context, so one table serves every unprojected key.
        for name, definition in self.definition.properties.items():
            if name in _CORE_PROPERTIES:
                continue
            if name == "immutable_id":
                handlers[name] = _field_handlers(context, "immutable_id")
                continue
            if name in {"_httk_id", "_httk_kind"}:
                # In alternatives mode the intrinsic handlers were set above.
                if not alternatives and name == "_httk_id":
                    handlers[name] = _id_handlers(context, prefix, revisions=not revisions)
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
        return handlers

    def _unprojected_nullable(self, backing: _BackingPlan, name: str) -> bool:
        """Return whether ``name`` is a nullable property ``backing`` does not project (NULL on its rows)."""
        if name in _INTRINSIC_PROPERTIES or name in backing.projections:
            return False
        definition = self.definition.properties.get(name)
        return definition is not None and definition.nullable

    def _sort_field(
        self,
        backing: _BackingPlan,
        variable: MongoVariable,
        name: str,
        prefix: str,
        revisions: bool = False,
        alternatives: bool = False,
    ) -> MongoField:
        if name == "id":
            return self._public_id_field(variable, prefix, revisions=revisions, alternatives=alternatives)
        if name == "immutable_id":
            return self._immutable_id_field(variable)
        if name == "_httk_kind":
            if not alternatives:
                raise MongoStoredPropertyConfigurationError(f"{self.entry_type} has no property {name!r} to sort")
            return self._alt_kind_field(variable)
        if name == "_httk_id":
            if alternatives:
                return self._public_id_field(variable, prefix)
            if not revisions and name not in self.definition.properties:
                raise MongoStoredPropertyConfigurationError(f"{self.entry_type} has no property {name!r} to sort")
            return self._public_id_field(variable, prefix, revisions=not revisions)
        if name not in self.definition.properties:
            raise MongoStoredPropertyConfigurationError(f"{self.entry_type} has no property {name!r} to sort")
        projection = backing.projections.get(name)
        if projection is None or projection.sort is None:
            raise MongoStoredPropertyConfigurationError(
                f"{backing.backing.__name__} has no sortable projection for {name!r}"
            )
        value = projection.sort(cast(Any, _MongoFieldSortContext(variable)))
        if not isinstance(value, MongoField):
            raise MongoStoredPropertyConfigurationError(
                "stored-property sort callback must return a direct Mongo field"
            )
        if value._codec is not None and any(suffix == "_exact" for suffix, _kind in value._codec.columns):
            raise MongoStoredPropertyConfigurationError(
                f"{backing.backing.__name__}.{name} cannot sort an exact value through its canonical text channel"
            )
        return value

    @staticmethod
    def _public_id_field(
        variable: MongoVariable,
        prefix: str,
        *,
        revisions: bool = False,
        alternatives: bool = False,
    ) -> MongoField:
        """Return a source-prefixed stored entry, immutable revision, or composite alternative id.

        Alternatives render a composite ``<prefix><id>~<kind>`` id (see the
        ``_alternative_composite`` rendering in the searcher); the server sort
        orders on ``f.id`` only, so the caller appends the unique sid as the
        final page-stable tiebreak (a group's kinds share ``f.id``).
        """
        if alternatives:
            return MongoField(
                variable,
                "f.id",
                FieldSpec("id", str, "scalar", ()),
                presentation_prefix=prefix,
                alternative_composite=True,
            )
        return MongoField(
            variable,
            f"f.{'immutable_id' if revisions else 'id'}",
            FieldSpec("immutable_id" if revisions else "id", str, "scalar", ()),
            presentation_prefix=prefix,
        )

    @staticmethod
    def _immutable_id_field(variable: MongoVariable) -> MongoField:
        """Return the physical immutable revision identifier field."""
        return MongoField(variable, "f.immutable_id", FieldSpec("immutable_id", str, "scalar", ()))

    @staticmethod
    def _alt_kind_field(variable: MongoVariable) -> MongoField:
        """Return the store-managed alternative-kind field (absent -> None for mains)."""
        return MongoField(variable, "alt_kind", FieldSpec("alt_kind", str, "scalar", ()))


class _MongoFieldSortContext:
    """Small sort-only context returning native root fields."""

    def __init__(self, variable: MongoVariable) -> None:
        self._variable = variable

    def field(self, name: str) -> MongoField:
        return getattr(self._variable, name)


def stored_property_mongo_plan(
    store: Any, family: type, *, served: EntryTypeDefinition | None = None
) -> MongoStoredPropertyPlan:
    """Validate and return the Mongo property plan for one configured logical family.

    The family's internal definition establishes identity only (that the family
    and its records agree on one durable definition). Everything the plan then
    serves — the entry ``type``, the property set response and filter/sort
    validation run against, and the projection names backings must match — is
    taken from ``served``: the OPTIMADE wire form of that definition (see
    ``EntryTypeDefinition.served_form()``). A prefixed family
    declares its ``__httk_stored_properties__`` projections under those served
    names, so it MUST be planned with ``served=`` set; without it the bare
    internal definition rejects the prefixed projection keys as unknown. When
    ``served`` is omitted the internal definition serves itself, which is
    byte-identical for standard (unprefixed) families.

    :param store: The MongoStore containing the configured family.
    :param family: The logical entry-family class to validate.
    :param served: The served (wire) definition to serve, or ``None`` for the internal definition.
    :return: The validated Mongo property plan.
    :raises MongoStoredPropertyConfigurationError: If the family or any backing is inconsistent with its definition.
    """
    layout = next((item for item in store.entry_layout if item.family is family), None)
    if layout is None:
        raise MongoStoredPropertyConfigurationError(
            f"entry family {getattr(family, '__name__', family)!r} is not configured in this MongoStore"
        )
    entry_type = getattr(family, "type", None)
    if not isinstance(entry_type, str) or not entry_type or entry_type != entry_type.strip():
        raise MongoStoredPropertyConfigurationError(f"{family.__name__}.type must be a non-empty stripped entry type")
    definition_id = getattr(family, "definition_id", layout.definition_id)
    if definition_id != layout.definition_id:
        raise MongoStoredPropertyConfigurationError(
            f"{family.__name__}.definition_id does not match the store family definition id"
        )
    try:
        definition = family_entry_type_definition(layout)
    except (TypeError, ValueError) as error:
        raise MongoStoredPropertyConfigurationError(str(error)) from error
    if (definition.definition_id or definition.extends_id) != definition_id or definition.name != entry_type:
        raise MongoStoredPropertyConfigurationError(f"{family.__name__} has an inconsistent entry definition")

    # Identity is settled against the internal definition above; everything the
    # plan serves runs against the served (wire) definition.
    served_definition = definition if served is None else served
    served_entry_type = served_definition.name

    plans: list[_BackingPlan] = []
    names = set(served_definition.properties)
    for backing in layout.records:
        projections = stored_property_projections(backing)
        reserved, unknown = sorted(set(_INTRINSIC_PROPERTIES) & set(projections)), sorted(set(projections) - names)
        if reserved:
            raise MongoStoredPropertyConfigurationError(
                f"{backing.__name__} must not declare intrinsic properties: {', '.join(reserved)}"
            )
        if unknown:
            raise MongoStoredPropertyConfigurationError(
                f"{backing.__name__} projects properties absent from {served_entry_type!r}: {', '.join(unknown)}"
            )
        required = [
            name
            for name, item in served_definition.properties.items()
            if name not in _INTRINSIC_PROPERTIES and not item.nullable and name not in projections
        ]
        if required:
            raise MongoStoredPropertyConfigurationError(
                f"{backing.__name__} has no response mapping for non-null property/properties: {', '.join(required)}"
            )
        plans.append(_BackingPlan(backing, projections))
    return MongoStoredPropertyPlan(store, family, layout, served_entry_type, served_definition, tuple(plans))


def _projection_handlers(
    projection: StoredPropertyProjection, context: _MongoQueryContext
) -> Mapping[str, Callable[..., Any]]:
    query, zip_query = projection.query, projection.zip_query

    def checked(result: object) -> MongoPredicate:
        if not isinstance(result, MongoPredicate):
            raise MongoStoredPropertyConfigurationError("stored-property query callback returned a foreign expression")
        return result

    handlers: dict[str, Callable[..., Any]] = {}
    if query is not None:

        def invoke(operator: str, value: object) -> MongoPredicate:
            return checked(query(cast(Any, context), operator, value))

        handlers = {
            "comparison": lambda _e, op, value, _v: invoke(op, value),
            "stringmatching": lambda _e, value, op, _v: invoke(op, value),
            "HAS": lambda _e, _o, values, _v, op: invoke(op, tuple(values)),
            "length": lambda _e, op, value, _v: invoke(f"LENGTH {op}", value),
            "unknown": lambda _e, _v, op: invoke(op, None),
        }
    if zip_query is not None:

        def invoke_zip(owner: str, literal: ZipLiteral, _variable: object, has_type: str) -> MongoPredicate:
            result = zip_query(cast(Any, context), has_type, literal)
            if result is None:
                raise FilterTranslationError(
                    "Filtering on " + owner + " with correlated (zip) values is not implemented.", "not-implemented"
                )
            return checked(result)

        handlers["HAS_ZIP"] = invoke_zip
    return handlers


def _member_handlers(
    name: str, projection: StoredPropertyProjection, context: _MongoQueryContext
) -> Iterator[tuple[str, Mapping[str, Callable[..., Any]]]]:
    """Yield the dotted-key handlers of every queryable (nested) member of ``projection``."""
    for member_name, member in projection.members.items():
        key = f"{name}.{member_name}"
        if member.query is not None or member.zip_query is not None:
            yield key, _projection_handlers(member, context)
        yield from _member_handlers(key, member, context)


def _null_handlers(context: _MongoQueryContext) -> Mapping[str, Callable[..., Any]]:
    unknown = lambda: MongoPredicate("constant", (None,))
    return {
        "comparison": lambda *_: unknown(),
        "stringmatching": lambda *_: unknown(),
        "HAS": lambda *_: unknown(),
        "HAS_ZIP": lambda *_: unknown(),
        "length": lambda *_: unknown(),
        "unknown": lambda _e, _v, op: context.always_true() if op == "IS_UNKNOWN" else context.always_false(),
    }


def _field_handlers(context: _MongoQueryContext, name: str) -> Mapping[str, Callable[..., Any]]:
    value = context._field(context._root, name)
    return {
        "comparison": lambda _e, op, literal, _v: context.compare(value, op, context.constant(literal)),
        "stringmatching": lambda _e, literal, op, _v: context.compare(value, op, context.constant(literal)),
        "unknown": lambda _e, _v, op: context.always_false() if op == "IS_UNKNOWN" else context.always_true(),
    }


def _id_handlers(
    context: _MongoQueryContext,
    prefix: str,
    *,
    revisions: bool = False,
    alternatives: bool = False,
) -> Mapping[str, Callable[..., Any]]:
    name = "immutable_id" if revisions else "id"
    value = context._field(context._root, name)
    if alternatives:
        # The composite ``<prefix><id>~<kind>`` public id (see the evaluator).
        value = MongoValue(
            "alternative_id",
            scope=value.scope,
            field=name,
            spec=value.spec,
            literal=prefix,
        )
    elif prefix:
        value = MongoValue(
            "field",
            scope=value.scope,
            field="__presentation_prefix__" + prefix + "\0" + name,
            spec=value.spec,
        )
    return {
        "comparison": lambda _e, op, literal, _v: context.compare(value, op, context.constant(literal)),
        "stringmatching": lambda _e, literal, op, _v: context.compare(value, op, context.constant(literal)),
        "unknown": lambda _e, _v, op: context.always_false() if op == "IS_UNKNOWN" else context.always_true(),
    }


def _alt_kind_handlers(context: _MongoQueryContext) -> Mapping[str, Callable[..., Any]]:
    value = MongoValue("alt_kind", scope=context._root, field="alt_kind")
    return {
        "comparison": lambda _e, op, literal, _v: context.compare(value, op, context.constant(literal)),
        "stringmatching": lambda _e, literal, op, _v: context.compare(value, op, context.constant(literal)),
        "unknown": lambda _e, _v, op: context.always_false() if op == "IS_UNKNOWN" else context.always_true(),
    }


def _type_handlers(context: _MongoQueryContext, entry_type: str) -> Mapping[str, Callable[..., Any]]:
    def compare(_e: object, op: str, literal: object, _v: object) -> MongoPredicate:
        if not isinstance(literal, str):
            raise QueryLiteralError("type comparison needs a string literal")
        result = {
            "=": entry_type == literal,
            "!=": entry_type != literal,
            "<": entry_type < literal,
            "<=": entry_type <= literal,
            ">": entry_type > literal,
            ">=": entry_type >= literal,
        }[op]
        return context.always_true() if result else context.always_false()

    return {
        "comparison": compare,
        "stringmatching": lambda _e, literal, op, _v: (
            context.always_true()
            if {
                "CONTAINS": str(literal) in entry_type,
                "STARTS": entry_type.startswith(str(literal)),
                "ENDS": entry_type.endswith(str(literal)),
            }[op]
            else context.always_false()
        ),
        "unknown": lambda _e, _v, op: context.always_false() if op == "IS_UNKNOWN" else context.always_true(),
    }


def _property_fulltypes(
    definition: EntryTypeDefinition,
    *,
    revisions: bool = False,
    alternatives: bool = False,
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
    return _fulltype_from_document(definition.as_optimade())


def _fulltype_from_document(document: Mapping[str, Any]) -> str:
    value = document["x-optimade-type"]
    if value == "list":
        return "list of " + _fulltype_from_document(cast(Mapping[str, Any], document["items"]))
    # The translator's (and SQL's) spelling of OPTIMADE ``dictionary``.
    return "dict" if value == "dictionary" else cast(str, value)


def _literal_for(spec: FieldSpec, value: object) -> object:
    if spec.codec_name == "datetime" and isinstance(value, str):
        if _RFC3339_TIMESTAMP.fullmatch(value) is None:
            raise QueryLiteralError("timestamp property requires an RFC 3339 literal")
        normalized = value.replace("t", "T", 1)
        normalized = normalized[:-1] + "+00:00" if normalized.endswith(("Z", "z")) else normalized
        try:
            parsed = datetime.datetime.fromisoformat(normalized)
        except ValueError as error:
            raise QueryLiteralError("timestamp property requires an RFC 3339 literal") from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise QueryLiteralError("timestamp property requires an RFC 3339 UTC offset")
        return parsed
    if spec.codec_name == "float" and isinstance(value, (int, float)):
        return float(value)
    return value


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
        return [] if value.dim in ((), (0,)) else _response_json_value(value.to_fractions())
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


def _scope(value: object) -> MongoScope:
    if not isinstance(value, MongoScope):
        raise MongoStoredPropertyConfigurationError("stored-property callback received a foreign scope")
    return value


def _value(value: object) -> MongoValue:
    if not isinstance(value, MongoValue):
        raise MongoStoredPropertyConfigurationError("stored-property callback received a foreign value")
    return value


def _predicate(value: object) -> MongoPredicate:
    if not isinstance(value, MongoPredicate):
        raise MongoStoredPropertyConfigurationError("stored-property callback received a foreign predicate")
    return value
