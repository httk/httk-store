"""MongoDB query planning for the neutral :mod:`httk.store.query` protocols.

The planner keeps a truth/falsity pair for each predicate.  This is important
for embedded arrays: the negation of "some element matches" is "no element
matches", not MongoDB's row-like ``$ne`` interpretation.
"""

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import reduce
from itertools import islice
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NoReturn, cast

from httk.core.storage import resolve_storage_record

from httk.store.backend.codecs import ValueCodec, codec_named
from httk.store.backend.schema import (
    FieldSpec,
    LinkSpec,
    SchemaError,
    TableSchema,
    _bounded_identifier,
    _is_float_tensor,
    _large_refusal,
    resolve_schema,
)
from httk.store.query import Slicer, UnsupportedQueryError
from httk.store.query.protocols import SearchResult
from httk.store.store_timestamp import ns_operand_to_store_units

if TYPE_CHECKING:
    from httk.store.backend.mongo.store import MongoStore

__all__ = [
    "AlwaysFalseNode",
    "AlwaysTrueNode",
    "AndNode",
    "ComparisonNode",
    "IsInNode",
    "LinkPredicateNode",
    "MongoChildRecordField",
    "MongoChildRecords",
    "MongoExpression",
    "MongoField",
    "MongoInlineRecordField",
    "MongoInlineRecords",
    "MongoLinkField",
    "MongoLinkSet",
    "MongoLinks",
    "MongoSearcher",
    "MongoVariable",
    "NotNode",
    "OrNode",
    "StringMatchNode",
]


@dataclass(frozen=True, slots=True)
class _FieldReference:
    """A field used as the right side of a comparison."""

    field: "MongoField"


@dataclass(frozen=True, slots=True)
class ComparisonNode:
    """Compare one stored field with a literal or another field."""

    field: "MongoField"
    op: Literal["eq", "ne", "lt", "le", "gt", "ge"]
    literal: Any


@dataclass(frozen=True, slots=True)
class IsInNode:
    """Test a scalar field for explicit membership."""

    field: "MongoField"
    values: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class ChildSetNode:
    """Test containment or universality over one embedded child array."""

    field: "MongoField"
    operation: Literal["has_any", "has_only"]
    values: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class ChildComparisonNode:
    """Compare the value channel of any element in an embedded child array."""

    field: "MongoField"
    op: Literal["eq", "ne", "lt", "le", "gt", "ge"]
    value: Any


@dataclass(frozen=True, slots=True)
class ChildStringNode:
    """Match literal text in the value channel of an embedded child array."""

    field: "MongoField"
    mode: Literal["contains", "startswith", "endswith"]
    text: str


@dataclass(frozen=True, slots=True)
class ReferenceEqualityNode:
    """Compare a reference key with a declared query variable's sid."""

    reference: "MongoReference"
    variable: "MongoVariable"


@dataclass(frozen=True, slots=True)
class LinkPredicateNode:
    """A no-``$unwind`` existential/universal predicate over a weak-link target array.

    The link ``$lookup`` leaves each source document carrying an array field at
    ``path`` of its live, latest-of-lineage link elements (each with ``target_lid``
    and an embedded ``_httk_target`` doc). ``predicate`` is an ``$elemMatch`` body
    matching one such element. For an existential (``universal=False``: ``==`` /
    ``has_any`` / a chained-field comparison) the truth is "some element matches"
    and the falsity "no element matches" — the latter vacuously true for a
    zero-link source, so ``~`` negates set-wise. For a universal (``universal=True``:
    ``has_only``) ``predicate`` matches an *outsider*: truth is "no outsider",
    falsity "some outsider".
    """

    path: str
    predicate: dict[str, Any]
    universal: bool


@dataclass(frozen=True, slots=True)
class ChildRecordNode:
    """An existential ``$elemMatch`` predicate over one child-record traversal's looked-up elements.

    ``path`` is the traversal's temporary ``$lookup`` array of element documents
    and ``predicate`` an ``$elemMatch`` body over one of them. Conjoined (or
    disjoined) nodes of one path merge into a single body before rendering (see
    :func:`_correlate`), so they constrain one element; ``~`` is set-wise.
    An ``Inline`` traversal reads the embedded element array itself, shared by
    every access, so its nodes carry the traversal object's own ``key``.
    """

    path: str
    predicate: dict[str, Any]
    key: Any = None


@dataclass(frozen=True, slots=True, eq=False)
class ElementNode:
    """Merged per-element conditions on one collection-valued search object: one ``$elemMatch`` body.

    Built by :func:`_correlate` from two or more positive conditions taken from
    one object (a plain list field, a child-record traversal, a weak-link set),
    so they hold on the same element; ``~`` is set-wise ("no element satisfies
    them"). ``guarded`` marks an embedded child array, whose null and missing
    states are rendered as the empty set; a ``$lookup`` array is always present.
    """

    key: Any
    use: Any
    label: str
    path: str
    predicate: dict[str, Any]
    guarded: bool


@dataclass(frozen=True, slots=True)
class StringMatchNode:
    """Match literal text in a scalar string field."""

    field: "MongoField"
    mode: Literal["contains", "startswith", "endswith"]
    text: str


@dataclass(frozen=True, slots=True)
class AndNode:
    """Conjoin two AST nodes."""

    left: Any
    right: Any


@dataclass(frozen=True, slots=True)
class OrNode:
    """Disjoin two AST nodes."""

    left: Any
    right: Any


@dataclass(frozen=True, slots=True)
class NotNode:
    """Negate an AST node by swapping its truth and falsity filters."""

    child: Any


@dataclass(frozen=True, slots=True)
class AlwaysTrueNode:
    """An AST constant that is true for every document."""


@dataclass(frozen=True, slots=True)
class AlwaysFalseNode:
    """An AST constant that is false for every document."""


Node = (
    ComparisonNode
    | IsInNode
    | ChildSetNode
    | ChildComparisonNode
    | ChildStringNode
    | ReferenceEqualityNode
    | LinkPredicateNode
    | ChildRecordNode
    | ElementNode
    | StringMatchNode
    | AndNode
    | OrNode
    | NotNode
    | AlwaysTrueNode
    | AlwaysFalseNode
)


def _and(*filters: dict[str, Any]) -> dict[str, Any]:
    """Conjoin Mongo filters without relying on duplicate mapping keys."""
    present = [item for item in filters if item]
    if not present:
        return {}
    if len(present) == 1:
        return present[0]
    return {"$and": present}


def _or(*filters: dict[str, Any]) -> dict[str, Any]:
    """Disjoin Mongo filters."""
    if any(not item for item in filters):
        return {}
    if not filters:
        return _unknown_constant()
    if len(filters) == 1:
        return filters[0]
    return {"$or": list(filters)}


def _unknown_constant() -> dict[str, Any]:
    """Return a filter that cannot match a normal Mongo document."""
    return {"_id": {"$exists": False}}


def _type_in(path: str, types: list[str]) -> dict[str, Any]:
    """Match a path whose aggregation type belongs to ``types``.

    ``$type`` is deliberately used here instead of ``$exists``/``$ne``: Mongo
    treats missing fields specially for several query operators.
    """
    return {"$expr": {"$in": [{"$type": f"${path}"}, types]}}


def _known(path: str) -> dict[str, Any]:
    """Return the explicit SQL-known predicate for a scalar path."""
    return _type_in(
        path,
        [
            "double",
            "string",
            "object",
            "array",
            "binData",
            "undefined",
            "objectId",
            "bool",
            "date",
            "regex",
            "int",
            "timestamp",
            "long",
            "decimal",
        ],
    )


def _null(path: str) -> dict[str, Any]:
    """Match Mongo null and absent values, the scalar NULL state here."""
    return _type_in(path, ["missing", "null"])


def _safe_expr(path: str, other: str, expression: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a field comparison only after both operands are non-null."""
    return {
        "$expr": {
            "$cond": [
                {
                    "$and": [
                        {"$not": [{"$in": [{"$type": f"${path}"}, ["missing", "null"]]}]},
                        {"$not": [{"$in": [{"$type": f"${other}"}, ["missing", "null"]]}]},
                    ]
                },
                expression,
                False,
            ]
        }
    }


def _render_comparison(node: ComparisonNode) -> tuple[dict[str, Any], dict[str, Any]]:
    path = node.field._path
    if node.literal is None and not isinstance(node.literal, _FieldReference):
        if node.op == "eq":
            return _null(path), _known(path)
        if node.op == "ne":
            return _known(path), _null(path)
        return _unknown_constant(), _known(path)

    operators = {
        "eq": "$eq",
        "ne": "$ne",
        "lt": "$lt",
        "le": "$lte",
        "gt": "$gt",
        "ge": "$gte",
    }
    complements = {
        "eq": "ne",
        "ne": "eq",
        "lt": "ge",
        "le": "gt",
        "gt": "le",
        "ge": "lt",
    }
    value = node.literal
    if isinstance(value, _FieldReference):
        right = value.field._path
        return (
            _safe_expr(path, right, {operators[node.op]: [f"${path}", f"${right}"]}),
            _safe_expr(
                path,
                right,
                {operators[complements[node.op]]: [f"${path}", f"${right}"]},
            ),
        )
    truth_op = {path: {operators[node.op]: value}}
    false_op = {path: {operators[complements[node.op]]: value}}
    return _and(truth_op, _known(path)), _and(false_op, _known(path))


def _render_is_in(node: IsInNode) -> tuple[dict[str, Any], dict[str, Any]]:
    path = node.field._path
    non_null = tuple(value for value in node.values if value is not None)
    includes_null = len(non_null) != len(node.values)
    if non_null:
        member = _and({path: {"$in": list(non_null)}}, _known(path))
        truth = _or(_null(path), member) if includes_null else member
        # ``$nin`` is the exact complement of ``$in`` and keeps null/missing
        # rows: ``~is_in`` is definite and drops NULL only for an explicit None.
        excluded = {path: {"$nin": list(non_null)}}
        false = _and(excluded, _known(path)) if includes_null else excluded
    elif includes_null:
        truth = _null(path)
        false = _known(path)
    else:
        truth = _unknown_constant()
        false = {}
    return truth, false


def _array_domain(path: str) -> dict[str, Any]:
    """Match the canonical array/missing/null states of a child field."""
    return _type_in(path, ["array", "missing", "null"])


def _child_element_condition(field: "MongoField", values: tuple[Any, ...], *, outside: bool) -> dict[str, Any]:
    """Return an ``$elemMatch`` body for members or outsiders."""
    encoded = [field._encode_child(value) for value in values]
    keys = field._child_keys
    assert keys
    if not encoded:
        # Every element is outside an empty allowed set; no element is a
        # member.  Avoid Mongo's invalid empty $or/$nor forms.
        return {} if outside else {keys[0]: {"$in": []}}
    if len(keys) == 1:
        return {keys[0]: {"$nin" if outside else "$in": [value[keys[0]] for value in encoded]}}
    clauses = [{key: encoded_value[key] for key in keys} for encoded_value in encoded]
    if outside:
        return {"$nor": clauses}
    return {"$or": clauses}


def _render_child_set(node: ChildSetNode) -> tuple[dict[str, Any], dict[str, Any]]:
    path = node.field._path
    member = {path: {"$elemMatch": _child_element_condition(node.field, node.values, outside=False)}}
    no_member = {path: {"$not": {"$elemMatch": _child_element_condition(node.field, node.values, outside=False)}}}
    outsider = {path: {"$elemMatch": _child_element_condition(node.field, node.values, outside=True)}}
    no_outsider = {path: {"$not": {"$elemMatch": _child_element_condition(node.field, node.values, outside=True)}}}
    if node.operation == "has_any":
        return _and(_type_in(path, ["array"]), member), _and(_array_domain(path), no_member)
    return _and(_array_domain(path), no_outsider), _and(_type_in(path, ["array"]), outsider)


def _child_value_key(field: "MongoField") -> str:
    """Return the physical key used for an element's query value."""
    assert field._child_keys
    if field._codec is None:
        return field._child_keys[0]
    return next(
        key for key in field._child_keys if key == _bounded_identifier(field._spec.field, field._codec.query_suffix)
    )


def _render_child_predicate(field: "MongoField", predicate: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render existential child-element truth and universal falsity."""
    path = field._path
    member = {path: {"$elemMatch": predicate}}
    no_member = {path: {"$not": {"$elemMatch": predicate}}}
    return _and(_type_in(path, ["array"]), member), _and(_array_domain(path), no_member)


def _render_child_comparison(
    node: ChildComparisonNode,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return _render_child_predicate(node.field, _child_comparison_predicate(node))


def _child_comparison_predicate(node: ChildComparisonNode) -> dict[str, Any]:
    """Return the ``$elemMatch`` body of one child-element comparison."""
    key = _child_value_key(node.field)
    operators = {"lt": "$lt", "le": "$lte", "gt": "$gt", "ge": "$gte"}
    predicate: dict[str, Any]
    if node.op == "ne":
        predicate = {key: {"$nin": [None, node.value]}}
    elif node.op == "eq":
        predicate = {key: {"$eq": node.value}}
    else:
        # The explicit null guard makes a null element unknown rather than a
        # witness for a rich comparison.
        predicate = {key: {"$ne": None, operators[node.op]: node.value}}
    return predicate


def _render_child_string(
    node: ChildStringNode,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return _render_child_predicate(node.field, _child_string_predicate(node))


def _child_string_predicate(node: ChildStringNode) -> dict[str, Any]:
    """Return the ``$elemMatch`` body of one child-element literal string match."""
    key = _child_value_key(node.field)
    escaped = re.escape(node.text)
    pattern = {
        "contains": f".*{escaped}.*",
        "startswith": f"^{escaped}",
        "endswith": f"{escaped}$",
    }[node.mode]
    return {key: {"$regex": pattern}}


def _reject_link_output(value: Any) -> None:
    """Reject projecting or sorting by a weak-link path or a field of child records (variable-length)."""
    if isinstance(value, (MongoChildRecordField, MongoInlineRecords)):
        raise UnsupportedQueryError(
            "a field of child records is variable-length and cannot be a scalar output or sort key; child-record "
            "traversals are usable only as search predicates, so project the variable and read its records instead"
        )
    if isinstance(value, (MongoLinkSet, MongoLinkField)):
        raise UnsupportedQueryError(
            "a weak-link path is variable-length and cannot be a scalar or object output or sort key"
        )


def _render_link(node: LinkPredicateNode) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render a weak-link array predicate to its TRUE and FALSE Mongo filters.

    The link array is always present (produced by ``$lookup``), so no null/array
    domain guard is needed; ``$not $elemMatch`` alone gives set-wise negation and
    vacuous truth on a zero-link source.
    """
    member = {node.path: {"$elemMatch": node.predicate}}
    no_member = {node.path: {"$not": {"$elemMatch": node.predicate}}}
    if node.universal:
        # ``predicate`` matches an outsider: true iff no outsider exists.
        return no_member, member
    return member, no_member


def _render_string(node: StringMatchNode) -> tuple[dict[str, Any], dict[str, Any]]:
    path = node.field._path
    escaped = re.escape(node.text)
    pattern = {
        "contains": f".*{escaped}.*",
        "startswith": f"^{escaped}",
        "endswith": f"{escaped}$",
    }[node.mode]
    regex = {"$regex": pattern}
    return _and({path: regex}, _known(path)), _and({path: {"$not": regex}}, _known(path))


def render_node(node: Node) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render an AST node to its TRUE and FALSE Mongo filters."""
    if isinstance(node, ComparisonNode):
        return _render_comparison(node)
    if isinstance(node, IsInNode):
        return _render_is_in(node)
    if isinstance(node, ChildSetNode):
        return _render_child_set(node)
    if isinstance(node, ChildComparisonNode):
        return _render_child_comparison(node)
    if isinstance(node, ChildStringNode):
        return _render_child_string(node)
    if isinstance(node, ReferenceEqualityNode):
        left = node.reference._field
        right = node.variable.sid
        return _render_comparison(ComparisonNode(left, "eq", _FieldReference(right)))
    if isinstance(node, LinkPredicateNode):
        return _render_link(node)
    if isinstance(node, ChildRecordNode):
        # The lookup array is always present, exactly as for a weak link.
        return _render_link(LinkPredicateNode(node.path, node.predicate, False))
    if isinstance(node, ElementNode):
        truth, false = _render_link(LinkPredicateNode(node.path, node.predicate, False))
        if node.guarded:
            return _and(_type_in(node.path, ["array"]), truth), _and(_array_domain(node.path), false)
        return truth, false
    if isinstance(node, StringMatchNode):
        return _render_string(node)
    if isinstance(node, AndNode):
        left_truth, left_false = render_node(node.left)
        right_truth, right_false = render_node(node.right)
        return _and(left_truth, right_truth), _or(left_false, right_false)
    if isinstance(node, OrNode):
        left_truth, left_false = render_node(node.left)
        right_truth, right_false = render_node(node.right)
        return _or(left_truth, right_truth), _and(left_false, right_false)
    if isinstance(node, NotNode):
        false, truth = render_node(node.child)
        return truth, false
    if isinstance(node, AlwaysTrueNode):
        return {}, _unknown_constant()
    if isinstance(node, AlwaysFalseNode):
        return _unknown_constant(), {}
    raise TypeError(f"unsupported Mongo query node {type(node).__name__}")


def _conjuncts(node: Node) -> list[Node]:
    """Flatten a chain of ``AND`` nodes."""
    if isinstance(node, AndNode):
        return [*_conjuncts(node.left), *_conjuncts(node.right)]
    return [node]


def _field_use(field: Any) -> tuple[Any, str] | None:
    """The use key and label of the collection-valued object a field-based condition reads, if any."""
    if not isinstance(field, MongoField) or not field._child_keys:
        return None
    label = f"{field._variable._cls.__name__}.{field._spec.field}"
    if isinstance(field, MongoChildRecords) and field._lookup_path is not None:
        # An element-sid condition on a chained traversal reads the same object as its field conditions.
        return field._lookup_path, label
    return id(field), label


def _element(node: Node, labels: Mapping[str, str]) -> ElementNode | None:
    """Describe ``node`` as a positive per-element condition on one collection-valued object, if it is one."""
    if isinstance(node, ElementNode):
        return node
    if isinstance(node, ChildRecordNode) and node.key is not None:
        label = labels.get(node.path, node.path)
        return ElementNode(node.key, node.key, label, node.path, node.predicate, False)
    if isinstance(node, ChildRecordNode) or (isinstance(node, LinkPredicateNode) and not node.universal):
        return ElementNode(node.path, node.path, labels.get(node.path, node.path), node.path, node.predicate, False)
    field = getattr(node, "field", None)
    use = _field_use(field)
    if use is None:
        return None
    field = cast(MongoField, field)
    if isinstance(node, ChildSetNode) and node.operation == "has_any":
        predicate = _child_element_condition(field, node.values, outside=False)
    elif isinstance(node, ChildComparisonNode) and not isinstance(node.value, _FieldReference):
        predicate = _child_comparison_predicate(node)
    elif isinstance(node, ChildStringNode):
        predicate = _child_string_predicate(node)
    else:
        return None
    # A child-record traversal's element-sid array is not its element lookup: its own merge key.
    key = ("sid", id(field)) if isinstance(field, MongoChildRecords) else id(field)
    return ElementNode(key, use[0], use[1], field._path, predicate, True)


def _uses(node: Node, labels: Mapping[str, str], positive: bool = True) -> dict[Any, tuple[bool, str]]:
    """Map each collection-valued object ``node`` reads to whether it selects that object's elements.

    A condition selects (picks witness elements, as a SQL WHERE condition on
    the joined element row does) unless it sits below ``NOT`` or is a for-all
    form (``has_only``/``is_in``); those read the whole set instead.
    """
    if isinstance(node, (AndNode, OrNode)):
        uses = _uses(node.left, labels, positive)
        for key, (selects, label) in _uses(node.right, labels, positive).items():
            uses[key] = (uses.get(key, (False, label))[0] or selects, label)
        return uses
    if isinstance(node, NotNode):
        return _uses(node.child, labels, False)
    if isinstance(node, ElementNode):
        return {node.use: (positive, node.label)}
    if isinstance(node, (ChildRecordNode, LinkPredicateNode)):
        universal = isinstance(node, LinkPredicateNode) and node.universal
        key = node.key if isinstance(node, ChildRecordNode) and node.key is not None else node.path
        return {key: (positive and not universal, labels.get(node.path, node.path))}
    use = _field_use(getattr(node, "field", None))
    if use is None:
        return {}
    return {use[0]: (positive and getattr(node, "operation", None) != "has_only", use[1])}


def _reuse_error(label: str) -> UnsupportedQueryError:
    access = "v." + label.split(".", 1)[1]
    return UnsupportedQueryError(
        f"{label} is used through one search object in several conditions that MongoDB cannot evaluate on one "
        f"element; combine its conditions with & and | only, or write {access} afresh in each condition, as in "
        f"{access}.has_any(a) & ~{access}.has_any(b)"
    )


def _correlate(node: Node, labels: Mapping[str, str]) -> Node:
    """Merge the conditions on one collection-valued object into one ``$elemMatch``, as SQL shares one joined row.

    Within an ``AND`` chain (and within an ``OR``), the positive per-element
    conditions of one object (a plain list field, a child-record traversal, a
    weak-link set) merge into one :class:`ElementNode`, so they must hold on
    one element. Any other mix that SQL evaluates on one joined element row,
    i.e. an object used by several conjuncts of which one selects elements
    while not being merged with the others, has no faithful per-array
    rendering and is refused.

    :param node: The predicate tree to rewrite.
    :param labels: ``Class.field`` labels of the ``$lookup`` array paths, for error messages.
    :return: The rewritten tree.
    :raises httk.store.query.UnsupportedQueryError: If an object is used in a combination that cannot be correlated.
    """
    if isinstance(node, OrNode):
        left, right = _correlate(node.left, labels), _correlate(node.right, labels)
        left_element, right_element = _element(left, labels), _element(right, labels)
        if left_element is not None and right_element is not None and left_element.key == right_element.key:
            predicate = {"$or": [left_element.predicate, right_element.predicate]}
            return replace(left_element, predicate=predicate)
        return OrNode(left, right)
    if isinstance(node, NotNode):
        return NotNode(_correlate(node.child, labels))
    if not isinstance(node, AndNode):
        return node
    conjuncts: list[Node] = []
    groups: dict[Any, tuple[int, list[ElementNode]]] = {}
    for conjunct in (_correlate(item, labels) for item in _conjuncts(node)):
        element = _element(conjunct, labels)
        if element is None:
            conjuncts.append(conjunct)
        elif element.key in groups:
            groups[element.key][1].append(element)
        else:
            groups[element.key] = (len(conjuncts), [element])
            conjuncts.append(conjunct)
    for index, members in groups.values():
        if len(members) > 1:
            predicate = {"$and": [member.predicate for member in members]}
            conjuncts[index] = replace(members[0], predicate=predicate)
    uses = [_uses(conjunct, labels) for conjunct in conjuncts]
    for key in {key for use in uses for key in use}:
        selects = [use[key] for use in uses if key in use]
        if len(selects) > 1 and any(flag for flag, _label in selects):
            raise _reuse_error(selects[0][1])
    return reduce(AndNode, conjuncts)


class MongoExpression:
    """A composable MongoDB expression backed by a neutral AST node."""

    __slots__ = ("node",)

    def __init__(self, node: Node) -> None:
        self.node = node

    def __and__(self, other: "MongoExpression") -> "MongoExpression":
        if not isinstance(other, MongoExpression):
            return NotImplemented
        return MongoExpression(AndNode(self.node, other.node))

    def __or__(self, other: "MongoExpression") -> "MongoExpression":
        if not isinstance(other, MongoExpression):
            return NotImplemented
        return MongoExpression(OrNode(self.node, other.node))

    def __invert__(self) -> "MongoExpression":
        return MongoExpression(NotNode(self.node))


class MongoField:
    """A scalar field, or the value channel of an embedded child field."""

    __slots__ = (
        "_alternative_composite",
        "_child_keys",
        "_codec",
        "_key_path",
        "_operand_converter",
        "_presentation_converter",
        "_presentation_prefix",
        "_spec",
        "_variable",
    )

    def __init__(
        self,
        variable: "MongoVariable",
        key_path: str,
        spec: FieldSpec,
        codec: ValueCodec | None = None,
        child_keys: tuple[str, ...] = (),
        presentation_prefix: str = "",
        operand_converter: Callable[[Any], Any] | None = None,
        presentation_converter: Callable[[Any], Any] | None = None,
        alternative_composite: bool = False,
    ) -> None:
        self._variable = variable
        self._key_path = key_path
        self._spec = spec
        self._codec = codec
        self._child_keys = child_keys
        self._presentation_prefix = presentation_prefix
        self._operand_converter = operand_converter
        self._presentation_converter = presentation_converter
        # When set, this field renders the composite ``<prefix><id>~<alt_kind>``
        # public id of a named alternative for output/sort (see _scalar_value).
        self._alternative_composite = alternative_composite

    @property
    def _path(self) -> str:
        """Return the aggregate path after this variable's lookup alias."""
        return f"{self._variable._document_path}.{self._key_path}" if self._variable._document_path else self._key_path

    def _encode(self, value: Any) -> Any:
        if isinstance(value, MongoField):
            return _FieldReference(value)
        if value is None:
            return value
        if self._operand_converter is not None:
            value = self._operand_converter(value)
        if self._codec is None:
            return value
        if isinstance(value, self._codec.python_type):
            query_index = next(
                index for index, (suffix, _kind) in enumerate(self._codec.columns) if suffix == self._codec.query_suffix
            )
            return self._codec.encode(value)[query_index]
        return value

    def _encode_child(self, value: Any) -> dict[str, Any]:
        if self._codec is not None and isinstance(value, self._codec.python_type):
            encoded = self._codec.encode(value)
            return dict(zip(self._child_keys, encoded, strict=True))
        if len(self._child_keys) != 1:
            if not isinstance(value, tuple) or len(value) != len(self._child_keys):
                raise TypeError(f"{self._spec.field} child values require {len(self._child_keys)} components")
            return dict(zip(self._child_keys, value, strict=True))
        return {self._child_keys[0]: value}

    def _comparison(self, op: Literal["eq", "ne", "lt", "le", "gt", "ge"], value: Any) -> MongoExpression:
        if self._child_keys:
            if value is None:
                raise ValueError("None is not a valid member of a child-field set operation")
            return MongoExpression(ChildComparisonNode(self, op, self._encode(value)))
        return MongoExpression(ComparisonNode(self, op, self._encode(value)))

    def __eq__(self, other: object) -> MongoExpression:  # type: ignore[override]
        return self._comparison("eq", other)

    def __ne__(self, other: object) -> MongoExpression:  # type: ignore[override]
        return self._comparison("ne", other)

    def __hash__(self) -> int:
        return id(self)

    def __lt__(self, other: Any) -> MongoExpression:
        return self._comparison("lt", other)

    def __le__(self, other: Any) -> MongoExpression:
        return self._comparison("le", other)

    def __gt__(self, other: Any) -> MongoExpression:
        return self._comparison("gt", other)

    def __ge__(self, other: Any) -> MongoExpression:
        return self._comparison("ge", other)

    def _set_values(self, values: tuple[Any, ...]) -> tuple[Any, ...]:
        if any(value is None for value in values):
            raise ValueError("None is not a valid member of a child-field set operation")
        return values

    def is_in(self, *values: Any) -> MongoExpression:
        """Match a scalar member, or universally constrain a child field."""
        if self._child_keys:
            return MongoExpression(ChildSetNode(self, "has_only", self._set_values(values)))
        return MongoExpression(IsInNode(self, tuple(self._encode(value) for value in values)))

    def has(self, value: Any) -> MongoExpression:
        """Match a child collection containing ``value``."""
        return MongoExpression(ChildSetNode(self, "has_any", self._set_values((value,))))

    def has_any(self, *values: Any) -> MongoExpression:
        """Match a child collection containing any supplied value."""
        return MongoExpression(ChildSetNode(self, "has_any", self._set_values(values)))

    def has_only(self, *values: Any) -> MongoExpression:
        """Match a child collection containing no value outside those supplied."""
        return MongoExpression(ChildSetNode(self, "has_only", self._set_values(values)))

    def contains(self, text: str) -> MongoExpression:
        """Match a literal substring, case-sensitively."""
        if self._child_keys:
            return MongoExpression(ChildStringNode(self, "contains", text))
        return MongoExpression(StringMatchNode(self, "contains", text))

    def startswith(self, prefix: str) -> MongoExpression:
        """Match a literal, case-sensitive prefix."""
        if self._child_keys:
            return MongoExpression(ChildStringNode(self, "startswith", prefix))
        return MongoExpression(StringMatchNode(self, "startswith", prefix))

    def endswith(self, suffix: str) -> MongoExpression:
        """Match a literal, case-sensitive suffix."""
        if self._child_keys:
            return MongoExpression(ChildStringNode(self, "endswith", suffix))
        return MongoExpression(StringMatchNode(self, "endswith", suffix))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(f"{self._path!r} holds a value, not a reference to another record")


class MongoChildRecords(MongoField):
    """A child field holding storable records (``v.sites``), chainable into the element fields.

    As a field it is the embedded array of element sids, so comparisons and the
    set operations behave exactly as on any child field. Attribute access
    (``v.sites.symbol``) registers one ``$lookup`` of the element collection per
    traversal object, into a temporary array, and yields a
    :class:`MongoChildRecordField` over it. Conditions taken from one traversal
    object therefore constrain one element: ``site = v.sites`` then
    ``(site.symbol == 'Cl') & (site.x > 0.4)`` needs one site satisfying both.
    A fresh ``v.sites`` access is independent. Scalar and encoded element
    fields chain; reference, child and tensor element fields raise
    :class:`~httk.store.query.UnsupportedQueryError`.

    :param variable: The query variable owning the child field.
    :param spec: The stored child field specification.
    """

    __slots__ = ("_lookup_path",)

    def __init__(self, variable: "MongoVariable", spec: FieldSpec) -> None:
        assert spec.child is not None and spec.target is not None
        super().__init__(
            variable, f"f.{spec.field}", spec, None, tuple(column.name for column in spec.child.element_columns)
        )
        self._lookup_path: str | None = None

    def __getattr__(self, name: str) -> "MongoChildRecordField":
        if name.startswith("_"):
            raise AttributeError(name)
        target = cast(type, self._spec.target)
        schema = resolve_schema(target)
        try:
            element_spec = schema.field(name)
        except SchemaError:
            raise AttributeError(
                f"{target.__name__} has no stored field {name!r} to query through "
                f"{self._variable._cls.__name__}.{self._spec.field}"
            ) from None
        if element_spec.role not in ("scalar", "encoded"):
            raise UnsupportedQueryError(
                f"child-record chaining reaches only scalar and encoded fields; {target.__name__}.{name} "
                f"is a {element_spec.role} field"
            )
        if self._lookup_path is None:
            from httk.store.backend.mongo.mapping import collection_name_for

            # No as_of filter: element documents are stored with or before their parent document.
            searcher = self._variable._searcher
            self._lookup_path = f"_httk_child_{len(searcher._child_lookups)}"
            searcher._collection_labels[self._lookup_path] = f"{self._variable._cls.__name__}.{self._spec.field}"
            searcher._child_lookups.append(
                {
                    "$lookup": {
                        "from": collection_name_for(schema),
                        "localField": f"{self._path}.{self._child_keys[0]}",
                        "foreignField": "_id",
                        "as": self._lookup_path,
                    }
                }
            )
        return MongoChildRecordField(self._lookup_path, element_spec)


class MongoInlineRecords:
    """An ``Inline`` field (``v.sites``): its embedded element subdocuments, chainable into the element fields.

    Attribute access (``v.sites.symbol``) yields a :class:`MongoInlineRecordField`
    over the embedded array, tagged with this object so that conditions from one
    access constrain one element and fresh accesses stay independent, as for
    :class:`MongoChildRecords`. Inline elements have no identity, so the field
    itself refuses comparisons and set operations.

    :param variable: The query variable owning the field.
    :param spec: The stored ``Inline`` child field specification.
    """

    __slots__ = ("_key", "_path", "_spec", "_variable")

    def __init__(self, variable: "MongoVariable", spec: FieldSpec) -> None:
        self._variable = variable
        self._spec = spec
        self._path = MongoField(variable, f"f.{spec.field}", spec)._path
        self._key = object()
        variable._searcher._collection_labels[self._path] = f"{variable._cls.__name__}.{spec.field}"

    def __getattr__(self, name: str) -> "MongoInlineRecordField":
        if name.startswith("_"):
            raise AttributeError(name)
        assert self._spec.child is not None and self._spec.child.inline is not None
        schema = self._spec.child.inline
        try:
            element_spec = schema.field(name)
        except SchemaError:
            raise AttributeError(
                f"{schema.cls.__name__} has no stored field {name!r} to query through "
                f"{self._variable._cls.__name__}.{self._spec.field}"
            ) from None
        if element_spec.role not in ("scalar", "encoded"):
            raise UnsupportedQueryError(
                f"child-record chaining reaches only scalar and encoded fields; {schema.cls.__name__}.{name} "
                f"is a {element_spec.role} field"
            )
        return MongoInlineRecordField(self._path, element_spec, self._key)

    def _refuse(self, *_args: Any) -> NoReturn:
        raise UnsupportedQueryError(
            f"{self._variable._cls.__name__}.{self._spec.field} is an Inline field whose elements have no identity; "
            f"query an element field instead, as in v.{self._spec.field}.<field> == value"
        )

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    has = has_any = has_only = is_in = contains = startswith = endswith = _refuse
    __hash__ = object.__hash__


class MongoReference:
    """A chainable single-sid reference field."""

    __slots__ = ("_field", "_target_variable", "_variable")

    def __init__(self, variable: "MongoVariable", spec: FieldSpec) -> None:
        assert spec.target is not None
        self._variable = variable
        self._field = MongoField(variable, f"f.{spec.columns[0].name}", spec)
        self._target_variable: MongoVariable | None = None

    @property
    def _spec(self) -> FieldSpec:
        return self._field._spec

    def _target(self) -> "MongoVariable":
        if self._target_variable is None:
            assert self._spec.target is not None
            self._target_variable = self._variable._searcher._reference_variable(self)
        return self._target_variable

    def _target_sid(self, other: Any) -> int:
        assert self._spec.target is not None
        sid = self._variable._searcher._store.sid_of(other, as_record=self._spec.target)
        if sid is None:
            raise ValueError(
                f"the {type(other).__name__} instance compared against {self._variable._cls.__name__}."
                f"{self._spec.field} has not been stored or fetched through this store"
            )
        return sid

    def __eq__(self, other: object) -> MongoExpression:  # type: ignore[override]
        if isinstance(other, MongoVariable):
            target = self._spec.target
            assert target is not None
            if other._cls is not target:
                raise SchemaError(
                    f"{self._variable._cls.__name__}.{self._spec.field} references "
                    f"{target.__name__}, not {other._cls.__name__}"
                )
            return MongoExpression(ReferenceEqualityNode(self, other))
        value = None if other is None else self._target_sid(other)
        return MongoExpression(ComparisonNode(self._field, "eq", value))

    def __ne__(self, other: object) -> MongoExpression:  # type: ignore[override]
        if isinstance(other, MongoVariable):
            return ~self.__eq__(other)
        value = None if other is None else self._target_sid(other)
        return MongoExpression(ComparisonNode(self._field, "ne", value))

    def __hash__(self) -> int:
        return id(self)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._target(), name)


class MongoLinks:
    """The ``links`` namespace of a query variable: one weak link per attribute.

    Each attribute access resolves the declared :class:`~httk.store.backend.schema.LinkSpec`
    and returns a **fresh** :class:`MongoLinkSet` — a new link ``$lookup`` array
    every time, never memoized on ``(variable, name)``. That freshness lets
    AND-composed predicates on the same link constrain independent link elements
    (so ``(v.links.p.name == 'A') & (v.links.p.name == 'B')`` is a HAS-ALL over
    two distinct linked targets), matching the SQL backend and OPTIMADE HAS ALL.

    :param variable: The query variable whose weak links this namespace exposes.
    """

    __slots__ = ("_variable",)

    def __init__(self, variable: "MongoVariable") -> None:
        self._variable = variable

    def __getattr__(self, name: str) -> "MongoLinkSet":
        if name.startswith("_"):
            raise AttributeError(name)
        for spec in self._variable._schema.links:
            if spec.name == name:
                return MongoLinkSet(self._variable, spec)
        if _is_strong_link_name(self._variable, name):
            raise UnsupportedQueryError(
                f"strong-link search ({self._variable._cls.__name__}.links.{name}) is not supported on MongoDB"
            )
        declared = ", ".join(link.name for link in self._variable._schema.links) or "none"
        raise SchemaError(
            f"{self._variable._cls.__name__} declares no weak link named {name!r} (declared links: {declared})"
        )


def _is_strong_link_name(variable: "MongoVariable", name: str) -> bool:
    """Whether ``name`` is a forward or reverse StrongLink relationship reachable from ``variable``."""
    from httk.store.entry_providers import strong_link_markers

    classes: list[type] = [variable._cls]
    for family in variable._searcher._store.layout.families:
        classes.extend(backing for backing in family.records if backing not in classes)
    for cls in classes:
        try:
            markers = strong_link_markers(cls)
        except TypeError:
            continue
        for marker in markers.values():
            if marker.relationship == name and cls is variable._cls:
                return True
            if marker.reverse == name:
                return True
    return False


class MongoLinkSet:
    """One weak-link traversal from a query variable to the latest live-linked targets.

    Construction registers nothing: the ``$lookup`` that leaves each source
    document carrying an array field (``_httk_link_<n>``) of its live,
    latest-of-lineage link elements, each embedding the latest revision of its
    target lineage as ``_httk_target`` (bounded by ``as_of`` when set), is
    appended lazily by ``_register()`` on first use as a predicate operand —
    so a link set used only as a set-valued ``results()`` output (resolved
    after the query, from the parent document's own ``logical_id``) never adds
    a ``$lookup`` stage. The array is deliberately **not** ``$unwind``-ed once
    registered — that would multiply source documents and break grouped
    multiplicity and count(); predicates are no-unwind ``$elemMatch`` array
    predicates instead (see :class:`LinkPredicateNode`).

    Identity comparisons (``== stored_object``, :meth:`has_any`, :meth:`has_only`)
    run over each element's ``target_lid``; attribute access chains into a scalar
    or encoded field of the latest target revision.

    :param variable: The query variable the link traverses from.
    :param spec: The resolved weak-link declaration.
    """

    __slots__ = ("_path", "_registered", "_searcher", "_spec", "_variable")

    def __init__(self, variable: "MongoVariable", spec: LinkSpec) -> None:
        self._variable = variable
        self._spec = spec
        searcher = variable._searcher
        self._searcher = searcher
        self._path = f"_httk_link_{searcher._next_link_index()}"
        searcher._collection_labels[self._path] = f"{variable._cls.__name__}.links.{spec.name}"
        self._registered = False

    def _register(self) -> None:
        """Append this link's ``$lookup`` stage once, on first predicate use.

        ``_link_lookups`` is consumed only when a pipeline is rendered (``_lookup_stages``),
        so a late append (from a predicate built after other stages exist) is
        order-safe.
        """
        if self._registered:
            return
        self._registered = True
        self._searcher._link_lookups.append(self._build_lookup_stage())

    def _as_of_units(self) -> int | None:
        if self._searcher._as_of is None:
            return None
        return ns_operand_to_store_units(
            self._searcher._as_of,
            cast(int, self._searcher._store.store_timestamp_resolution),
        )

    def _latest_anti_join(self, collection: str, id_field: str) -> list[dict[str, Any]]:
        """A correlated self-``$lookup`` + anti-match keeping only latest-of-lineage rows."""
        as_of_units = self._as_of_units()
        newer: list[dict[str, Any]] = [
            {"$eq": ["$logical_id", "$$httklid"]},
            {"$gt": ["$_id", "$$httksid"]},
        ]
        if as_of_units is not None:
            newer.append({"$lte": ["$store_timestamp", as_of_units]})
        alias = f"_httk_newer_{id_field}"
        return [
            {
                "$lookup": {
                    "from": collection,
                    "let": {"httklid": "$logical_id", "httksid": "$_id"},
                    "pipeline": [{"$match": {"$expr": {"$and": newer}}}, {"$limit": 1}],
                    "as": alias,
                }
            },
            {"$match": {alias: {"$eq": []}}},
        ]

    def _build_lookup_stage(self) -> dict[str, Any]:
        from httk.store.backend.mongo.mapping import collection_name_for

        as_of_units = self._as_of_units()
        link_collection = self._spec.table_name
        target_collection = collection_name_for(resolve_schema(self._spec.target))
        local = f"{self._variable._document_path}.logical_id" if self._variable._document_path else "logical_id"

        candidate: list[dict[str, Any]] = [
            {"$eq": ["$source_lid", "$$httpsrclid"]},
            {"$eq": ["$retracted", 0]},
        ]
        if as_of_units is not None:
            candidate.append({"$lte": ["$store_timestamp", as_of_units]})

        target_pipeline: list[dict[str, Any]] = [
            {"$match": {"$expr": {"$eq": ["$logical_id", "$$httptgtlid"]}}},
            *self._latest_anti_join(target_collection, "target"),
        ]
        if as_of_units is not None:
            target_pipeline.append({"$match": {"$expr": {"$lte": ["$store_timestamp", as_of_units]}}})

        inner: list[dict[str, Any]] = [
            {"$match": {"$expr": {"$and": candidate}}},
            *self._latest_anti_join(link_collection, "link"),
            {
                "$lookup": {
                    "from": target_collection,
                    "let": {"httptgtlid": "$target_lid"},
                    "pipeline": target_pipeline,
                    "as": "_httk_target",
                }
            },
            {"$unwind": {"path": "$_httk_target", "preserveNullAndEmptyArrays": True}},
        ]
        return {
            "$lookup": {
                "from": link_collection,
                "let": {"httpsrclid": f"${local}"},
                "pipeline": inner,
                "as": self._path,
            }
        }

    def _operand(self, value: Any) -> int:
        """Resolve one identity operand to a target lineage id.

        A stored target resolves to its ``logical_id`` through the store. A target
        search variable is rejected (unsupported on this backend); any other value
        — a bare string, an unstored object — is a usage error.
        """
        if isinstance(value, MongoVariable):
            raise UnsupportedQueryError(
                f"comparing weak link {self._spec.name!r} against a target search variable is not supported on the "
                f"Mongo backend; compare against a stored {self._spec.target.__name__} or chain a target field "
                f"(for example v.links.{self._spec.name}.<field> == ...)"
            )
        try:
            resolve_storage_record(value)
        except TypeError:
            raise TypeError(
                f"cannot compare weak link {self._spec.name!r} against {value!r}; compare against a stored "
                f"{self._spec.target.__name__} or chain a target field "
                f"(for example v.links.{self._spec.name}.<field> == ...)"
            ) from None
        store = self._searcher._store
        return store._link_target_lid(self._spec, value, self._variable._cls, self._spec.name)

    def _has_any_lids(self, lids: list[int]) -> MongoExpression:
        """Match a source with a live linked target among ``lids`` (the node :meth:`has_any` emits)."""
        self._register()
        return MongoExpression(LinkPredicateNode(self._path, {"target_lid": {"$in": lids}}, False))

    def _has_only_lids(self, lids: list[int]) -> MongoExpression:
        """Require every live linked target among ``lids`` (the node :meth:`has_only` emits)."""
        self._register()
        return MongoExpression(LinkPredicateNode(self._path, {"target_lid": {"$nin": lids}}, True))

    def __eq__(self, other: object) -> MongoExpression:  # type: ignore[override]
        """Match sources with a live linked target whose lineage equals ``other``."""
        return self._has_any_lids([self._operand(other)])

    def __ne__(self, other: object) -> MongoExpression:  # type: ignore[override]
        """Match sources with no live linked target whose lineage equals ``other`` (set-wise)."""
        return ~self.__eq__(other)

    def __hash__(self) -> int:
        return id(self)

    def has(self, value: Any) -> MongoExpression:
        """Match a live linked target among ``value``.

        :param value: The stored target to match.
        :return: The matching expression.
        """
        return self.has_any(value)

    def has_any(self, *values: Any) -> MongoExpression:
        """Match at least one live linked target among ``values``.

        :param \\*values: The stored targets to match.
        :return: The matching expression.
        """
        return self._has_any_lids([self._operand(value) for value in values])

    def has_only(self, *values: Any) -> MongoExpression:
        """Require every live linked target to be among ``values`` (a no-links source matches).

        :param \\*values: The complete set of allowed stored targets.
        :return: The condition requiring every linked target to match.
        """
        return self._has_only_lids([self._operand(value) for value in values])

    def __getattr__(self, name: str) -> "MongoLinkField":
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
        self._register()
        return MongoLinkField(self._path, spec)


class MongoLinkField:
    """A scalar or encoded field of a weak-link target, compared existentially.

    Each comparison yields a :class:`LinkPredicateNode` whose ``$elemMatch`` body
    reaches into the embedded ``_httk_target`` doc of a link element: the match is
    "some live-linked target satisfies the comparison", and ``~`` negates set-wise
    (including a vacuous match on a zero-link source).

    :param path: The link ``$lookup`` array path of the traversal.
    :param spec: The resolved scalar or encoded target field.
    """

    __slots__ = ("_codec", "_path", "_spec", "_value_key")
    _key_prefix: ClassVar[str] = "_httk_target.f."

    def __init__(self, path: str, spec: FieldSpec) -> None:
        self._path = path
        self._spec = spec
        if spec.role == "scalar":
            self._codec = None
            self._value_key = f"{self._key_prefix}{spec.columns[0].name}"
        else:
            assert spec.codec_name is not None
            codec = codec_named(spec.codec_name)
            self._codec = codec
            query_column = next(
                column for column in spec.columns if column.name == _bounded_identifier(spec.field, codec.query_suffix)
            )
            self._value_key = f"{self._key_prefix}{query_column.name}"

    def _encode(self, value: Any) -> Any:
        if value is None or self._codec is None:
            return value
        if isinstance(value, self._codec.python_type):
            query_index = next(
                index for index, (suffix, _kind) in enumerate(self._codec.columns) if suffix == self._codec.query_suffix
            )
            return self._codec.encode(value)[query_index]
        return value

    def _predicate(self, op: Literal["eq", "ne", "lt", "le", "gt", "ge"], value: Any) -> dict[str, Any]:
        key = self._value_key
        if op == "eq":
            return {key: {"$eq": value}}
        if op == "ne":
            # Some element with a known value differing from ``value``.
            return {key: {"$nin": [None, value]}}
        operators = {"lt": "$lt", "le": "$lte", "gt": "$gt", "ge": "$gte"}
        return {key: {"$ne": None, operators[op]: value}}

    def _node(self, predicate: dict[str, Any]) -> MongoExpression:
        return MongoExpression(LinkPredicateNode(self._path, predicate, False))

    def _comparison(self, op: Literal["eq", "ne", "lt", "le", "gt", "ge"], value: Any) -> MongoExpression:
        return self._node(self._predicate(op, self._encode(value)))

    def __eq__(self, other: object) -> MongoExpression:  # type: ignore[override]
        return self._comparison("eq", other)

    def __ne__(self, other: object) -> MongoExpression:  # type: ignore[override]
        return self._comparison("ne", other)

    def __hash__(self) -> int:
        return id(self)

    def __lt__(self, other: Any) -> MongoExpression:
        return self._comparison("lt", other)

    def __le__(self, other: Any) -> MongoExpression:
        return self._comparison("le", other)

    def __gt__(self, other: Any) -> MongoExpression:
        return self._comparison("gt", other)

    def __ge__(self, other: Any) -> MongoExpression:
        return self._comparison("ge", other)

    def _string_match(self, mode: Literal["contains", "startswith", "endswith"], text: str) -> MongoExpression:
        escaped = re.escape(text)
        pattern = {
            "contains": f".*{escaped}.*",
            "startswith": f"^{escaped}",
            "endswith": f"{escaped}$",
        }[mode]
        return self._node({self._value_key: {"$regex": pattern}})

    def contains(self, text: str) -> MongoExpression:
        """Match a live-linked target whose field contains ``text`` (case-sensitive)."""
        return self._string_match("contains", text)

    def startswith(self, prefix: str) -> MongoExpression:
        """Match a live-linked target whose field starts with ``prefix``."""
        return self._string_match("startswith", prefix)

    def endswith(self, suffix: str) -> MongoExpression:
        """Match a live-linked target whose field ends with ``suffix``."""
        return self._string_match("endswith", suffix)

    def _members(self, values: tuple[Any, ...]) -> list[Any]:
        if any(value is None for value in values):
            raise ValueError("None is not a valid member of a child-field set operation")
        return [self._encode(value) for value in values]

    def has(self, value: Any) -> MongoExpression:
        """Match a source with an element (live-linked target or child record) whose field equals ``value``.

        :param value: The element value to find.
        :return: The matching expression.
        """
        return self.has_any(value)

    def has_any(self, *values: Any) -> MongoExpression:
        """Match a source with an element whose field is among ``values``.

        :param \\*values: The values of which at least one element must match.
        :return: The matching expression.
        """
        return self._node({self._value_key: {"$in": self._members(values)}})

    def has_only(self, *values: Any) -> MongoExpression:
        """Match a source none of whose elements has a known field value outside ``values``.

        :param \\*values: The complete set of allowed element values.
        :return: The condition; a source without elements matches.
        """
        return ~self._node({self._value_key: {"$nin": [*self._members(values), None]}})

    def is_in(self, *values: Any) -> MongoExpression:
        """Universally constrain the element values, exactly as :meth:`has_only`.

        :param \\*values: The complete set of allowed element values.
        :return: The condition; a source without elements matches.
        """
        return self.has_only(*values)


class MongoChildRecordField(MongoLinkField):
    """A scalar or encoded element field of a child-record traversal (``v.sites.symbol``), compared existentially.

    Each condition is a ``ChildRecordNode`` over the traversal's looked-up
    element array: "some element satisfies it", with ``~`` set-wise ("no
    element satisfies it", true for a record without elements). Conditions of
    one traversal object combined with ``&``/``|`` constrain one element.

    :param path: The traversal's temporary ``$lookup`` array path.
    :param spec: The resolved scalar or encoded element field.
    """

    __slots__ = ()
    _key_prefix: ClassVar[str] = "f."

    def _node(self, predicate: dict[str, Any]) -> MongoExpression:
        return MongoExpression(ChildRecordNode(self._path, predicate))

    def _comparison(self, op: Literal["eq", "ne", "lt", "le", "gt", "ge"], value: Any) -> MongoExpression:
        if value is None or isinstance(value, (MongoField, MongoLinkField)):
            # ponytail: SQL matches `== None` on the outer join's phantom row and compares columns; neither maps
            # onto an $elemMatch body, so both are refused rather than approximated.
            raise UnsupportedQueryError(
                f"a child-record element field ({self._spec.field}) compares only with literal values on MongoDB"
            )
        return super()._comparison(op, value)


class MongoInlineRecordField(MongoChildRecordField):
    """An element field of an ``Inline`` traversal (``v.sites.symbol``), compared existentially.

    As :class:`MongoChildRecordField`, but its keys sit directly in the embedded
    element subdocuments and its nodes carry the traversal's merge key.

    :param path: The embedded element array path.
    :param spec: The resolved scalar or encoded element field.
    :param key: The owning traversal object's merge key.
    """

    __slots__ = ("_traversal_key",)
    _key_prefix: ClassVar[str] = ""

    def __init__(self, path: str, spec: FieldSpec, key: Any) -> None:
        super().__init__(path, spec)
        self._traversal_key = key

    def _node(self, predicate: dict[str, Any]) -> MongoExpression:
        return MongoExpression(ChildRecordNode(self._path, predicate, self._traversal_key))


class MongoVariable:
    """A query variable, optionally produced by a lookup from another variable."""

    __slots__ = ("_alias", "_cls", "_references", "_schema", "_searcher", "_source")

    def __init__(self, searcher: "MongoSearcher", cls: type, schema: TableSchema, alias: str) -> None:
        self._searcher = searcher
        self._cls = cls
        self._schema = schema
        self._alias = alias
        self._source: MongoReference | tuple[MongoField, MongoField] | None = None
        self._references: dict[str, MongoReference] = {}

    @property
    def _document_path(self) -> str:
        return "" if self is self._searcher._root else self._alias

    @property
    def sid(self) -> MongoField:
        """Return the store-managed sid field."""
        return MongoField(self, "_id", FieldSpec("sid", int, "scalar", ()))

    def always_true(self) -> MongoExpression:
        """Return an expression matching every stored document."""
        return MongoExpression(AlwaysTrueNode())

    def always_false(self) -> MongoExpression:
        """Return an expression matching no stored document."""
        return MongoExpression(AlwaysFalseNode())

    @property
    def links(self) -> MongoLinks:
        """Return the weak-link namespace of this variable."""
        return MongoLinks(self)

    def __getattr__(self, name: str) -> MongoField | MongoReference | MongoInlineRecords:
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "sid":
            return self.sid
        if name == "logical_id":
            # The store-managed lineage id: a top-level document field (like sid
            # and store_timestamp), carrying no unit conversion and, unlike
            # store_timestamp, no store_timestamps=True requirement.
            return MongoField(self, "logical_id", FieldSpec("logical_id", int, "scalar", ()))
        if name == "alt_kind":
            # The store-managed alternative kind: a top-level document field
            # (absent on mains), served for the ``_httk_kind`` intrinsic.
            return MongoField(self, "alt_kind", FieldSpec("alt_kind", str, "scalar", ()))
        if name == "store_timestamp":
            if not self._searcher._store.store_timestamps:
                raise AttributeError("store_timestamp queries require MongoStore(store_timestamps=True)")
            return MongoField(
                self,
                "store_timestamp",
                FieldSpec("store_timestamp", int, "scalar", ()),
                operand_converter=lambda value: ns_operand_to_store_units(
                    value, cast(int, self._searcher._store.store_timestamp_resolution)
                ),
                presentation_converter=lambda value: (
                    None if value is None else value * cast(int, self._searcher._store.store_timestamp_resolution)
                ),
            )
        try:
            spec = self._schema.field(name)
        except SchemaError:
            raise AttributeError(f"{self._cls.__name__} has no stored field {name!r} to query") from None
        if spec.role == "scalar":
            return MongoField(self, f"f.{spec.columns[0].name}", spec)
        if spec.role == "encoded":
            assert spec.codec_name is not None
            codec = codec_named(spec.codec_name)
            query_column = next(
                column for column in spec.columns if column.name == _bounded_identifier(spec.field, codec.query_suffix)
            )
            return MongoField(self, f"f.{query_column.name}", spec, codec)
        if spec.role == "reference":
            reference = self._references.get(spec.field)
            if reference is None:
                reference = MongoReference(self, spec)
                self._references[spec.field] = reference
            return reference
        if spec.role == "child":
            assert spec.child is not None
            if spec.child.large:
                raise UnsupportedQueryError(_large_refusal(self._cls, spec.field))
            if spec.child.inline is not None:
                return MongoInlineRecords(self, spec)
            if spec.target is not None:
                return MongoChildRecords(self, spec)
            # A tensor child (FracVector or float) queries its first element key without a codec.
            child_codec: ValueCodec | None = (
                codec_named(spec.codec_name) if spec.codec_name is not None and not _is_float_tensor(spec) else None
            )
            return MongoField(
                self,
                f"f.{spec.field}",
                spec,
                child_codec,
                tuple(column.name for column in spec.child.element_columns),
            )
        raise SchemaError(
            f"{self._cls.__name__}.{spec.field} is a fixed-shape tensor field and cannot be queried as a whole"
        )


@dataclass(frozen=True, slots=True)
class _MongoOutput:
    """One object, scalar, or weak-link-set projection in a frozen Mongo result plan.

    ``link`` is set only for a weak-link-set output: ``value`` is then the
    *source* variable (never a target), and resolution happens after the
    query, through :func:`_resolve_link_output`.
    """

    name: str
    value: MongoVariable | MongoField
    link: str | None = None


class MongoSearcher:
    """Build and execute a MongoDB query over reference-connected variables.

    An historic cutoff is injected for every root and lookup variable; visible
    rows' dependencies are always visible because references only point at
    earlier-or-equal rows from the same transaction. When ``only_latest`` is set,
    every declared (root) variable is additionally restricted to the latest
    document of its ``logical_id`` lineage by sid (bounded by ``as_of`` when
    given); reference/lookup variables stay unfiltered so pinned references may
    still resolve replaced documents.
    """

    def __init__(
        self,
        store: "MongoStore",
        *,
        as_of: object = None,
        only_latest: bool = False,
        only_main_alt: bool = True,
    ) -> None:
        self._store = store
        self._as_of = as_of
        self._only_latest = only_latest
        self._only_main_alt = only_main_alt
        self._variables: list[MongoVariable] = []
        self._hidden_variables: list[MongoVariable] = []
        self._root: MongoVariable | None = None
        self._expressions: list[MongoExpression] = []
        self._outputs: list[_MongoOutput] = []
        self._sorts: list[tuple[MongoField, bool, str]] = []
        self._limit: int | None = None
        self.offset = 0
        # Weak-link ``$lookup`` stages (one per link namespace access), emitted
        # after reference lookups and before the truth ``$match``.
        self._link_lookups: list[dict[str, Any]] = []
        self._link_index = 0
        # Child-record element ``$lookup`` stages (one per chained traversal object), emitted after the
        # reference lookups by _lookup_stages() and unset after the truth ``$match``.
        self._child_lookups: list[dict[str, Any]] = []
        # ``Class.field`` labels of the child-record and weak-link ``$lookup`` array paths, for error messages.
        self._collection_labels: dict[str, str] = {}
        # Phase 5 attaches its client-authoritative predicate evaluator here.
        # MongoResultSet owns the single candidate iterator that applies it.
        self._row_verifier: Callable[[dict[str, Any]], bool] | None = None
        self._row_verifier_identity: str | bytes | None = None

    def set_row_verifier(self, verifier: Callable[[dict[str, Any]], bool], identity: str | bytes) -> None:
        """Attach the client-authoritative candidate verifier and its frozen identity.

        The identity must be the canonical logical predicate payload, including
        every verifier constant.  It is folded into continuation fingerprints,
        so cursors never cross between otherwise identical server plans.

        :param verifier: Return whether a server candidate is a real match.
        :param identity: Canonical text or bytes identifying the verifier logic.
        :raises TypeError: If either attachment component has the wrong type.
        """
        if not callable(verifier):
            raise TypeError("row verifier must be callable")
        if not isinstance(identity, (str, bytes)):
            raise TypeError("row verifier identity must be str or bytes")
        if not identity:
            raise ValueError("row verifier identity must not be empty")
        self._row_verifier = verifier
        self._row_verifier_identity = identity

    def _require_verifier_identity(self) -> None:
        """Reject an unsafe direct verifier attachment lacking its identity."""
        if self._row_verifier is not None and self._row_verifier_identity is None:
            raise ValueError("row verifier requires a canonical identity payload")
        if self._row_verifier is None and self._row_verifier_identity is not None:
            raise ValueError("row verifier identity requires a row verifier")

    def _next_link_index(self) -> int:
        """Return a fresh index for a weak-link ``$lookup`` array field."""
        index = self._link_index
        self._link_index += 1
        return index

    def variable(self, target: type) -> MongoVariable:
        """Bind a query variable; each additional one must be join-connected."""
        variable = MongoVariable(self, target, resolve_schema(target), f"_httk_var_{len(self._variables)}")
        self._variables.append(variable)
        if self._root is None:
            self._root = variable
        if self._as_of is not None:
            self.add(cast(MongoField, variable.store_timestamp) <= self._as_of)
        return variable

    def _root_sid_field(self) -> MongoField:
        """Return the store-managed SID field of this searcher's root variable.

        Backend wiring may project a nested searcher's SID without depending on
        the searcher's private variable-list layout.

        :return: The root variable's SID query field.
        :raises ValueError: If no root variable has been declared.
        """
        if self._root is None:
            raise ValueError("this searcher has no query variables; call variable() first")
        return self._root.sid

    def _reference_variable(self, reference: MongoReference) -> MongoVariable:
        assert reference._spec.target is not None
        variable = MongoVariable(
            self,
            reference._spec.target,
            resolve_schema(reference._spec.target),
            f"_httk_ref_{len(self._hidden_variables)}",
        )
        variable._source = reference
        self._hidden_variables.append(variable)
        if self._as_of is not None:
            self.add(cast(MongoField, variable.store_timestamp) <= self._as_of)
        return variable

    def _output(self, variable: "MongoVariable | MongoField | MongoLinkSet", name: str) -> None:
        """Declare an object variable, scalar field, or weak-link-set output.

        A weak-link-set output (a bare ``v.links.<name>``) yields a tuple of
        the latest live-linked targets per row, resolved after the query from
        the source document's own ``logical_id``; it registers no ``$lookup``,
        unlike predicate use of the same link set. Chaining into a target
        field (``v.links.<name>.<field>``) stays rejected.
        """
        if isinstance(variable, MongoLinkSet):
            self._outputs.append(_MongoOutput(name, variable._variable, link=variable._spec.name))
            return
        _reject_link_output(variable)
        if not isinstance(variable, (MongoVariable, MongoField)):
            raise TypeError(f"_output() takes a Mongo variable or field, got {type(variable).__name__}")
        self._outputs.append(_MongoOutput(name, variable))

    def add(self, expression: MongoExpression) -> None:
        """Add a filter expression, conjoined with earlier filters."""
        if not isinstance(expression, MongoExpression):
            raise TypeError(f"add() takes a MongoExpression, got {type(expression).__name__}")
        self._expressions.append(expression)

    def add_sort(
        self,
        field: MongoField,
        descending: bool = False,
        *,
        nulls: Literal["first", "last"] = "last",
    ) -> None:
        """Append a stable scalar sort with an explicit null rank."""
        _reject_link_output(field)
        if not isinstance(field, MongoField):
            raise TypeError(f"add_sort() takes a MongoField, got {type(field).__name__}")
        if nulls not in {"first", "last"}:
            raise ValueError("nulls must be 'first' or 'last'")
        self._sorts.append((field, descending, nulls))

    def set_limit(self, limit: int) -> None:
        """Set the iteration limit; negative values clear it."""
        self._limit = None if limit < 0 else limit

    def add_offset(self, offset: int) -> None:
        """Add rows to the iteration offset."""
        self.offset += offset

    def _required_nodes(self, node: Node) -> Iterator[Node]:
        """Yield predicates in positive conjunctive positions only.

        A lookup is a physical restriction, so an equality below ``OR`` or
        ``NOT`` cannot establish a join: that branch may be irrelevant to a
        matching result, and constraining it would silently lose rows.
        """
        if isinstance(node, AndNode):
            yield from self._required_nodes(node.left)
            yield from self._required_nodes(node.right)
        elif not isinstance(node, (OrNode, NotNode)):
            yield node

    def _bind_joins(self) -> None:
        """Infer lookup sources from reference and scalar equality conditions."""
        if self._root is None:
            raise ValueError("this searcher has no query variables; call variable() first")
        nodes = [node for expression in self._expressions for node in self._required_nodes(expression.node)]
        changed = True
        while changed:
            changed = False
            for node in nodes:
                if isinstance(node, ReferenceEqualityNode) and node.variable._source is None:
                    chained = node.reference._target_variable
                    if chained is not None:
                        # A chain may have named this lookup before a second
                        # declared variable compares equal to it.  Both names
                        # then denote the one reference path/lookup alias.
                        node.variable._alias = chained._alias
                    node.variable._source = node.reference
                    changed = True
                if (
                    isinstance(node, ComparisonNode)
                    and node.op == "eq"
                    and isinstance(node.literal, _FieldReference)
                    and node.field._variable is not node.literal.field._variable
                ):
                    left, right = node.field._variable, node.literal.field._variable
                    if (
                        (left is self._root or left._source is not None)
                        and right._source is None
                        and right is not self._root
                    ):
                        right._source = (node.field, node.literal.field)
                        changed = True
                    elif (
                        (right is self._root or right._source is not None)
                        and left._source is None
                        and left is not self._root
                    ):
                        left._source = (node.literal.field, node.field)
                        changed = True
        disconnected = [
            variable for variable in self._variables if variable is not self._root and variable._source is None
        ]
        if disconnected:
            raise UnsupportedQueryError(
                "Mongo search supports reference-connected variables and equality joins; disconnected cartesian "
                "queries are not supported"
            )

    def _lookup_stages(self) -> list[dict[str, Any]]:
        self._bind_joins()
        pending: list[MongoVariable] = []
        aliases: set[str] = set()
        for variable in [*self._variables, *self._hidden_variables]:
            if variable is self._root or variable._alias in aliases:
                continue
            aliases.add(variable._alias)
            pending.append(variable)
        stages: list[dict[str, Any]] = []
        emitted: set[MongoVariable] = set()
        while pending:
            progress = False
            for variable in tuple(pending):
                source = variable._source
                if isinstance(source, MongoReference):
                    parent = source._variable
                    if parent is not self._root and parent not in emitted:
                        continue
                    local = source._field._path
                    pipeline = [{"$match": {"$expr": {"$eq": ["$_id", "$$local"]}}}]
                elif isinstance(source, tuple):
                    outer, foreign = source
                    if outer._variable is not self._root and outer._variable not in emitted:
                        continue
                    local = outer._path
                    pipeline = [{"$match": {"$expr": {"$eq": [f"${foreign._key_path}", "$$local"]}}}]
                else:
                    continue
                from httk.store.backend.mongo.mapping import collection_name_for

                stages.extend(
                    [
                        {
                            "$lookup": {
                                "from": collection_name_for(variable._schema),
                                "let": {"local": f"${local}"},
                                "pipeline": pipeline,
                                "as": variable._alias,
                            }
                        },
                        {
                            "$unwind": {
                                "path": f"${variable._alias}",
                                "preserveNullAndEmptyArrays": True,
                            }
                        },
                    ]
                )
                emitted.add(variable)
                pending.remove(variable)
                progress = True
            if not progress:
                raise UnsupportedQueryError("Mongo search contains a cyclic or disconnected variable join")
        # Weak-link and child-record arrays depend only on the source document (and, for a
        # lookup-variable source, its already-unwound alias), so they follow the reference lookups
        # and precede the truth match that reads them, on every pipeline (paged ones included).
        return [*stages, *self._link_lookups, *self._child_lookups]

    def _truth_filter(self) -> dict[str, Any]:
        if not self._expressions:
            return {}
        # One tree, so conditions on one child-record traversal correlate across add() calls too.
        tree = reduce(AndNode, (expression.node for expression in self._expressions))
        return render_node(_correlate(tree, self._collection_labels))[0]

    def _unset_child_lookups(self) -> list[dict[str, Any]]:
        """Return the stage dropping the child-record element arrays after the truth ``$match``, if any."""
        if not self._child_lookups:
            return []
        return [{"$unset": [stage["$lookup"]["as"] for stage in self._child_lookups]}]

    def _main_alt_stages(self) -> list[dict[str, Any]]:
        """Restrict each declared variable to mains, hiding named alternatives.

        A main carries no ``alt_kind`` field (only named alternatives set it), so
        the match keeps documents where the field is null or absent. Documents
        from a store that predates the alternatives axis lack the field entirely
        and therefore match as mains, as they must.

        :return: One anti-alternative ``$match`` stage per declared variable.
        """
        stages: list[dict[str, Any]] = []
        for variable in self._variables:
            prefix = "" if variable is self._root else f"{variable._alias}."
            # A plain equality to null matches both an explicit null and an
            # absent field in MongoDB, which is exactly the mains predicate.
            stages.append({"$match": {f"{prefix}alt_kind": None}})
        return stages

    def _latest_lineage_stages(self) -> list[dict[str, Any]]:
        """Restrict each declared variable to the latest document of its lineage.

        For every declared (root) variable a correlated self-``$lookup`` finds a
        newer sibling — a same-collection document with equal ``logical_id`` and a
        greater sid, additionally bounded by ``store_timestamp <= as_of`` when a
        cutoff is set — and the following ``$match`` keeps only rows with no such
        sibling. Reference/lookup variables are deliberately left unfiltered.

        :return: The correlated self-join and anti-match stages, in order.
        """
        from httk.store.backend.mongo.mapping import collection_name_for

        as_of_units = (
            ns_operand_to_store_units(self._as_of, cast(int, self._store.store_timestamp_resolution))
            if self._as_of is not None
            else None
        )
        stages: list[dict[str, Any]] = []
        for index, variable in enumerate(self._variables):
            prefix = "" if variable is self._root else f"{variable._alias}."
            newer: list[dict[str, Any]] = [
                {"$eq": ["$logical_id", "$$lid"]},
                {"$gt": ["$_id", "$$sid"]},
            ]
            if as_of_units is not None:
                newer.append({"$lte": ["$store_timestamp", as_of_units]})
            alias = f"_httk_latest_{index}"
            stages.append(
                {
                    "$lookup": {
                        "from": collection_name_for(variable._schema),
                        "let": {"lid": f"${prefix}logical_id", "sid": f"${prefix}_id"},
                        "pipeline": [
                            {"$match": {"$expr": {"$and": newer}}},
                            {"$limit": 1},
                        ],
                        "as": alias,
                    }
                }
            )
            stages.append({"$match": {alias: {"$eq": []}}})
        return stages

    def _pipeline(
        self,
        *,
        count: bool = False,
        limit: int | None = None,
        apply_window: bool = True,
    ) -> list[dict[str, Any]]:
        if self._root is None:
            raise ValueError("this searcher has no query variables; call variable() first")
        self._require_verifier_identity()
        pipeline = self._lookup_stages()
        pipeline.append({"$match": self._truth_filter()})
        pipeline.extend(self._unset_child_lookups())
        if self._only_main_alt:
            pipeline.extend(self._main_alt_stages())
        if self._only_latest:
            pipeline.extend(self._latest_lineage_stages())
        if count:
            pipeline.append({"$count": "count"})
            return pipeline
        for index, (field, _descending, nulls) in enumerate(self._sorts):
            rank = 0 if nulls == "first" else 1
            pipeline.append(
                {
                    "$addFields": {
                        f"_httk_sort_{index}_rank": {
                            "$cond": [
                                {
                                    "$in": [
                                        {"$type": f"${field._path}"},
                                        ["missing", "null"],
                                    ]
                                },
                                rank,
                                1 - rank,
                            ]
                        }
                    }
                }
            )
        if self._sorts:
            order: dict[str, int] = {}
            for index, (field, descending, _nulls) in enumerate(self._sorts):
                order[f"_httk_sort_{index}_rank"] = 1
                order[field._path] = -1 if descending else 1
            order["_id"] = 1
            pipeline.append({"$sort": order})
        server_window = apply_window and self._row_verifier is None
        if server_window and self.offset > 0:
            pipeline.append({"$skip": self.offset})
        effective_limit = self._limit if limit is None else limit
        if server_window and effective_limit is not None:
            pipeline.append({"$limit": effective_limit})
        return pipeline

    def count(self) -> int:
        """Return the exact filtered count, ignoring offset and limit."""
        if self._row_verifier is not None:
            return sum(1 for _document in self._verified_documents(self._pipeline(apply_window=False)))
        row = next(
            iter(self._collection().aggregate(self._pipeline(count=True), **self._store._session_kwargs())),
            None,
        )
        return 0 if row is None else int(row["count"])

    def _collection(self) -> Any:
        if self._root is None:
            raise ValueError("this searcher has no query variables; call variable() first")
        from httk.store.backend.mongo.mapping import collection_name_for

        return self._store._database.database[collection_name_for(self._root._schema)]

    def _candidate_documents(self, pipeline: list[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], bool]]:
        """Yield every server candidate and whether the optional verifier accepts it."""
        self._require_verifier_identity()
        verifier = self._row_verifier
        for document in self._collection().aggregate(pipeline, **self._store._session_kwargs()):
            yield document, verifier is None or verifier(document)

    def _verified_documents(
        self, pipeline: list[dict[str, Any]], *, apply_window: bool = False
    ) -> Iterator[dict[str, Any]]:
        """Yield accepted candidates, applying offset and limit after verification."""
        documents = (document for document, verified in self._candidate_documents(pipeline) if verified)
        if not apply_window or self._row_verifier is None:
            return documents
        start = max(self.offset, 0)
        stop = None if self._limit is None else start + self._limit
        return islice(documents, start, stop)

    def _execute(self, outputs: list[_MongoOutput] | None = None) -> list[tuple[Any, ...]]:
        chosen = self._outputs if outputs is None else outputs
        if not chosen:
            raise ValueError("this search has no outputs; declare outputs or pass them to results()")
        if self._row_verifier is None:
            documents = list(self._collection().aggregate(self._pipeline(), **self._store._session_kwargs()))
        else:
            documents = list(self._verified_documents(self._pipeline(apply_window=False), apply_window=True))
        values: list[tuple[Any, ...]] = []
        for document in documents:
            row: list[Any] = []
            for output in chosen:
                if output.link is not None:
                    row.append(_resolve_link_output(self._store, document, output, self._as_of))
                elif isinstance(output.value, MongoVariable):
                    object_document = _variable_document(document, output.value)
                    if object_document is None:
                        row.append(None)
                    else:
                        row.append(self._store.fetch(output.value._cls, int(object_document["_id"])))
                else:
                    row.append(_scalar_value(document, output.value))
            values.append(tuple(row))
        return values

    def _matches(self) -> Iterator[SearchResult]:
        """Yield declared outputs as neutral search results."""
        names = tuple(output.name for output in self._outputs)
        return iter(SearchResult(values, names) for values in self._execute())

    def results(self, **outputs: Any) -> Any:
        """Return a materialized :class:`~httk.store.backend.mongo.results.MongoResultSet` for this query."""
        selected: list[_MongoOutput] | None = None
        if outputs:
            selected = []
            for name, value in outputs.items():
                if isinstance(value, MongoLinkSet):
                    selected.append(_MongoOutput(name, value._variable, link=value._spec.name))
                    continue
                _reject_link_output(value)
                selected.append(_MongoOutput(name, value))
        return __import__("httk.store.backend.mongo.results", fromlist=["MongoResultSet"]).MongoResultSet(
            self, selected
        )

    def slicer(self, target: type) -> Slicer:
        """A pandas-style ``[]`` indexing view over ``target`` records.

        Each terminal indexing operation runs against a fresh searcher minted
        with this searcher's ``as_of``/``only_latest``/``only_main_alt`` scope,
        so slicer operations never share filter state.

        :param target: The stored record class to index.
        :return: A slicer over ``target``.
        """

        def _make() -> "MongoSearcher":
            return self._store.searcher(
                as_of=self._as_of, only_latest=self._only_latest, only_main_alt=self._only_main_alt
            )

        return Slicer(_make, target)


def _variable_document(document: dict[str, Any], variable: MongoVariable) -> dict[str, Any] | None:
    """Return the root or lookup document represented by ``variable``."""
    if variable is variable._searcher._root:
        return document
    value = document.get(variable._alias)
    return value if isinstance(value, dict) else None


def _resolve_link_output(
    store: "MongoStore", document: dict[str, Any], output: "_MongoOutput", as_of: object
) -> tuple[Any, ...]:
    """Resolve one weak-link-set search output for a matched document.

    Never goes through ``record.links``: the identity cache returns the
    user's plain saved instance for a same-store save-then-search, and a
    plain instance carries no ``.links``. Instead, this reads the source
    document's own ``logical_id`` and resolves the link set the same way
    :meth:`MongoStore.linked` does, honouring the searcher's ``as_of``.

    :param store: The store whose link table and targets are queried.
    :param document: The matched aggregation document.
    :param output: The declared weak-link-set output (``output.link`` set, ``output.value`` the source variable).
    :param as_of: The searcher's historic cutoff, or ``None``.
    :return: The live-linked targets' latest revisions, or ``()`` when the source variable did not match.
    """
    assert isinstance(output.value, MongoVariable)
    assert output.link is not None
    source = _variable_document(document, output.value)
    if source is None:
        return ()
    spec = store._link_spec(output.value._cls, output.link)
    return store._linked_by_lid(spec, int(source["logical_id"]), as_of=as_of)


def _scalar_value(document: dict[str, Any], field: MongoField) -> Any:
    """Decode one scalar projection from a root or lookup record document."""
    source = _variable_document(document, field._variable)
    if source is None:
        return None
    if field._key_path == "_id":
        return source.get("_id")
    if field._key_path == "logical_id":
        return source.get("logical_id")
    if field._key_path == "alt_kind":
        return source.get("alt_kind")
    if field._alternative_composite:
        raw_id = source.get("f", {}).get("id")
        kind = source.get("alt_kind")
        if raw_id is None or kind is None:
            return None
        return f"{field._presentation_prefix}{raw_id}~{kind}"
    if field._key_path == "content_id":
        value = source.get("content_id")
        return None if value is None else field._presentation_prefix + value
    if field._key_path == "store_timestamp":
        value = source.get("store_timestamp")
        return (
            None
            if value is None
            else (field._presentation_converter(value) if field._presentation_converter is not None else value)
        )
    embedded = source.get("f", {})
    spec = field._spec
    if spec.role == "scalar":
        value = embedded.get(field._key_path.removeprefix("f."))
        return (
            None if value is None else (value if not field._presentation_prefix else field._presentation_prefix + value)
        )
    assert field._codec is not None
    parts = [embedded.get(_bounded_identifier(spec.field, suffix)) for suffix, _kind in field._codec.columns]
    return None if all(part is None for part in parts) else field._codec.decode(tuple(parts))
