"""Querying stored dataclasses with OPTIMADE filter strings

`optimade_filter_searcher(store, cls, filter_string)` takes an **OPTIMADE
filter string** — the query language of the OPTIMADE API, as it arrives in a
URL — and returns a searcher over the stored rows of `cls`. It is the bridge
between the text a user (or a remote client) writes and the search DSL of the
*searching* example: the filter is parsed by httk-core's OPTIMADE grammar,
translated by `httk.store.query.optimade_filters` against a handler table derived from
the class's storage schema, and executed as an ordinary search. Each match
is available as a row of the `searcher.results()` stream.

This is useful well before you serve anything: it lets a filter string be
evaluated against a local database with no HTTP server, no adapter and no
OPTIMADE endpoint in sight. (For the full serving path, see the
*serve as OPTIMADE* example.)

## Property names are the *served* names

An OPTIMADE filter may only mention properties the API declares, and a
database-specific property must carry a registered provider prefix. The stored
fields of `cls` are therefore filterable as `_httk_custom_<field>` — `_httk_custom_name`,
`_httk_custom_x`, `_httk_custom_symbols` — and **not** as the bare field name. This holds
inside dotted relationship paths too: `refs._httk_custom_doi`, not `refs.doi`.

The rules for names that do not resolve follow the OPTIMADE specification
rather than being uniformly strict:

- an unknown name *carrying* our prefix, or *no* prefix at all, is an error
  (`FilterTranslationError`, category `"unrecognized-property"`), because a
  client asking for `_httk_bananas` or `bananas` has made a mistake worth
  reporting — unless the name is a standard property of the queried OPTIMADE
  entry type that this store does not serve, which matches nothing;
- an unknown name with *another* provider's prefix (`_exmpl_x`) matches
  nothing, with a warning, because it belongs to a database we do not know.

## Operators

Everything the grammar offers is available. Comparisons on numeric and string
properties; `STARTS WITH`, `ENDS WITH` and `CONTAINS` for substrings; and the
list operators `HAS`, `HAS ALL`, `HAS ANY`, `HAS ONLY` on variable-length
fields, which map onto the set semantics described in the *searching* example.
`NOT` negates, with the same set reading: `NOT _httk_custom_symbols HAS "O"` selects
the records where *no* symbol is O.

A constant of the wrong type for its property (`_httk_custom_name > 3`, or a
single value compared with a list) raises `FilterTranslationError` with
category `"type-mismatch"`; a constant of the right token type that is no valid
value, such as a string that is not an RFC 3339 timestamp for a timestamp
property, has category `"invalid-value"`. Correlated "zip" filters
(`a:b HAS "x":"y"`) and `HAS` with a comparison operator are `"not-implemented"`
here: zip filters are answered only by served stored properties whose
projection implements them (`zip_query`).

Rational fields (`Fraction` and friends) are stored exactly but compared on
their float companion columns, so a numeric filter on one is
documented-approximate.

## Relationship filters

`related_classes={"refs": Publication}` declares that the relationship type
`refs` is served from the `Publication` field of `cls` — either a reference
field or a `list[Publication]` child field. That unlocks depth-1 dotted
filters, resolved as a **two-phase semi-join**: a nested filter search over
`Publication` collects the sids of the matching publications, and those are
then matched against the relationship's own column. Two consequences worth
knowing:

- `NOT refs._httk_custom_year >= 2000` is the complement over the *parent* rows, so it
  includes rows with no related publication at all.
- A related filter matching nothing yields an empty result, not an error.

Relationship *ids* are filterable as `refs.id HAS "<id>"`, where `<id>` is the
related record's own public `id` (here `"publications-1"`). `refs.id HAS ALL
"a" "b"` requires *every* listed id. Nesting deeper than one level
(`refs.other._httk_custom_x`) raises `FilterTranslationError` with category
`"not-implemented"`.

The `_httk_relationships.<key>.id` filter root — which also reaches the semantic
provenance keys — is *not* part of this library `optimade_filter_searcher` API;
it exists only on the served stored route and the in-memory serving adapter (see
[the serving example](https://docs.httk.org/httk-serve/examples/serve_as_optimade.html)
and *httk-serve*'s *how it works* guide).
"""

from dataclasses import dataclass
from fractions import Fraction

from httk.store.backend.sql import Backend, SqlStore, optimade_filter_searcher
from httk.store.query import Searcher
from httk.store.query.optimade_filters import FilterTranslationError

HTTK_EXAMPLE_REQUIRES = ["sqlalchemy"]


@dataclass(frozen=True)
class Publication:
    doi: str
    year: int
    id: str


@dataclass(frozen=True)
class Material:
    name: str
    x: Fraction
    symbols: list[str]
    ref: Publication | None = None
    id: str | None = None


PUB_A = Publication("10.1000/alpha", 1999, "publications-1")
PUB_B = Publication("10.2000/beta", 2005, "publications-2")

MATERIALS = [
    Material("alpha oxide", Fraction(1, 2), ["O", "H"], PUB_A, "materials-1"),
    Material("beta metal", Fraction(5, 2), ["Fe"], PUB_B, "materials-2"),
    Material("gamma oxide", Fraction(7, 2), ["O"], None, "materials-3"),
]

#: Plain filters over the material's own (prefixed) properties.
PLAIN_FILTERS = [
    '_httk_custom_name = "gamma oxide"',
    "_httk_custom_x > 1",
    "_httk_custom_x <= 2.5 AND _httk_custom_x > 0",
    '_httk_custom_name STARTS WITH "beta"',
    '_httk_custom_name CONTAINS "oxide"',
    '_httk_custom_name ENDS WITH "metal"',
    '_httk_custom_symbols HAS "O"',
    '_httk_custom_symbols HAS ALL "O","H"',
    '_httk_custom_symbols HAS ANY "H","Fe"',
    '_httk_custom_symbols HAS ONLY "O","H"',
    'NOT _httk_custom_symbols HAS "O"',
    '_httk_custom_symbols HAS "O" AND _httk_custom_x > 1',
    '_exmpl_x = 3',
]

#: Depth-1 filters through the 'refs' relationship, needing related_classes.
RELATED_FILTERS = [
    'refs._httk_custom_doi CONTAINS "10."',
    'refs._httk_custom_doi CONTAINS "10.2"',
    "refs._httk_custom_year >= 2000",
    "NOT refs._httk_custom_year >= 2000",
    '_httk_custom_x > 1 AND refs._httk_custom_doi CONTAINS "10.2"',
    'refs._httk_custom_doi CONTAINS "nomatch"',
]

#: Filters that cannot be translated, and the category each reports.
REJECTED_FILTERS = [
    "_httk_bananas = 3",
    "bananas = 3",
    "refs.other._httk_custom_x = 1",
]


def populate() -> SqlStore:
    store = SqlStore(Backend.sqlite(), entry_records={})
    with store.transaction():
        for material in MATERIALS:
            store.save(material)
    return store


def names(searcher: Searcher) -> list[str]:
    """The `name` of every matched material."""
    return [row[0].name for row in searcher.results()]


def show_plain_filters(store: SqlStore) -> None:
    print("== Filters over the material's own properties ==")
    for filter_string in PLAIN_FILTERS:
        searcher = optimade_filter_searcher(store, Material, filter_string)
        print(f"  {filter_string:<38} -> {names(searcher)}")
    print("  ('_exmpl_x' carries another provider's prefix, so it is unknown and")
    print("   matches nothing rather than raising.)")
    print()


def show_related_filters(store: SqlStore) -> None:
    print("== Depth-1 relationship filters (two-phase semi-join) ==")
    for filter_string in RELATED_FILTERS:
        searcher = optimade_filter_searcher(store, Material, filter_string, related_classes={"refs": Publication})
        print(f"  {filter_string:<45} -> {names(searcher)}")
    print("  'NOT refs._httk_custom_year >= 2000' also returns 'gamma oxide', which has no")
    print("  related publication at all: the negation is over the material rows.")
    print()

    print("== Filtering on a relationship id ==")
    filter_string = f'refs.id HAS "{PUB_A.id}"'
    searcher = optimade_filter_searcher(store, Material, filter_string, related_classes={"refs": Publication})
    print(f"  {filter_string:<45} -> {names(searcher)}")
    assert names(searcher) == ["alpha oxide"]
    print("  The id is the related record's own public 'id' field.")
    print()


def show_rejections(store: SqlStore) -> None:
    print("== Filters that cannot be translated ==")
    for filter_string in REJECTED_FILTERS:
        try:
            optimade_filter_searcher(store, Material, filter_string, related_classes={"refs": Publication})
        except FilterTranslationError as error:
            print(f"  {filter_string:<28} -> {error.category}: {error}")
        else:
            raise AssertionError(f"expected {filter_string!r} to be rejected")


def main() -> None:
    store = populate()
    show_plain_filters(store)
    show_related_filters(store)
    show_rejections(store)


if __name__ == "__main__":
    main()
