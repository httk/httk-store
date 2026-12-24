# Declaring, storing, and fetching records

## Declaring a storable class

Storability is non-intrusive: any frozen dataclass whose fields resolve is
storable — there is no base class. The stdlib-only marker vocabulary lives in
*httk-core* (`Indexed`, `Unique`, `Skip`, `Shape`, `Inline`, `Large`, `StorageInfo`, `WeakLink`,
`StrongLink`, `stored_property`), so domain modules can declare storable classes without
depending on httk-store:

```python
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, ClassVar

from httk.core import FracVector
from httk.core.storage import Indexed, Shape, StorageInfo, stored_property


@dataclass(frozen=True)
class Author:
    name: str
    year: int


@dataclass(frozen=True)
class StructureRecord:
    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(indexes=(("spacegroup", "formula"),))

    formula: Annotated[str, Indexed()]
    spacegroup: int
    energy: Fraction  # stored exactly
    cell_basis: Annotated[FracVector, Shape(3, 3)]  # fixed-shape tensor, stored inline
    reduced_coords: Annotated[FracVector, Shape(0, 3)]  # variable rows, child table
    symbols: list[str]  # child table
    reference: Author | None = None  # foreign key, saved recursively

    @stored_property
    def natoms(self) -> int:  # stored & queryable; recomputed on load
        return len(self.symbols)
```

Scalars (`int`/`str`/`bool`/`bytes`) become columns, and a `float` (or each
element of a `tuple[float, ...]`) is one `DOUBLE` column with no text
companion. Every binary64 value round-trips, except that signed zero is not
content: `-0.0` is stored as `0.0` on every backend, just as content identity
hashes it. `NaN` is stored on PostgreSQL and DuckDB; ClickHouse bulk ingest
accepts it (its tests do not read the value back), and MongoDB is expected to
store it, which the test suite does not verify. SQLite cannot store it, and a
save raises `ValueError` instead. Since a `NaN` has no content identity, it
only reaches storage in `IdentitySkip` fields or records that are not
content-deduplicated. `X | None` makes fields
nullable, rationals and datetimes are encoded by value codecs, lists and tuples
become child tables, and nested storable dataclasses become foreign keys (saved
recursively first). The CIF decimals `DecimalScalar` and `DecimalVector` are
stored exactly as their token text, such as `"1.2345(6)"`, in one text column
with no float companion, so only equality filters are meaningful on them. A
`list[T | None]` or `tuple[T | None, ...]` of a scalar or codec type `T` stores
`None` elements, while a `None` element in a list declared without `| None`
raises `ValueError`. A stored field name may be at most 63 UTF-8 bytes long
(the portable identifier limit; a longer one raises `SchemaError`); see
[Physical names](db-schema.md#physical-names) for derived table and column
names. Classes you cannot modify can be described externally with
`register_schema_override`. A class-level `StorageInfo(links=...)` declaration
adds store-managed, lineage-following associations that live outside record
fields (see [Weak links](db-relationships.md#weak-links)).

A tuple or list of a frozen dataclass is by default a link table to the
element class's own table. Declaring it
`Annotated[tuple[SiteRow, ...], Inline()]` (or `list[SiteRow]`, optionally
`| None`) instead stores one child table `<parent>_<field>` whose rows are
`<parent>_sid`, `<field>_index` and the element's own columns, derived exactly
as on a record table; there is no element table and no element identity, and
content identity is the same in both layouts. Every element field must be a
scalar, codec, or fixed-shape tensor field: references, sequences, stored
properties, `Unique` and `KeepStored` are rejected, `Skip` omits a column,
`Indexed` indexes it, and of the element's own `StorageInfo` only
`identity_name` matters (for content identity). On MongoDB the elements are
an embedded array of subdocuments. The search DSL chains through it
(`v.sites.symbol == "Si"`) with the same one-object-one-element rule, but the
field itself cannot be compared, sorted on or projected. `Indexed`, `Unique`
and `KeepStored` on the field itself are rejected, as is an `Inline` field
inside an inline element. Any change to the element class, even adding a
nullable field, changes the parent's schema fingerprint, so the store must be
rebuilt. A `dedup="by_value"` parent compares its own columns only, as for
every child field, so two records that differ only in their inline rows
collapse onto the first.

The built-in records use `Inline()` wherever the element allows it: the run
and `product_of` edges (`RunEdge`), reference authors and editors, import
reports, dataset distributions, composition amounts, species constituents,
prototype occupations, protonet bonds and trajectory observable summaries.
Elements that hold sequences or references themselves (a structure's species,
assemblies, Wyckoff sites and occupations, bonds, a trajectory's reference
frames) keep the link layout, and a species row is still shared between
structures while carrying its constituents inline.

A `str` or `bytes` field (optionally `| None`) whose values can be large, such
as a whole source file, is declared `Annotated[str, Large()]`. It is stored in
a child table `<parent>_<field>` of `bytes` rows: the value (UTF-8 for `str`)
is compressed with zlib level 1 and split into ordered chunks of at most
64 KiB, so no stored row grows with the value, and a fetch decompresses it
back exactly. A non-`None` value, even `""`, has at least one chunk. The
marker is layout only: content identity is the same with or without it, but
adding or removing it changes the schema fingerprint, so the store must be
rebuilt. A `Large` field cannot be filtered, sorted on, projected in
`results()`, or used in a stored-property query, and it is not served over
OPTIMADE; fetch the record to read it. A fetched record reads the field's
chunks one record at a time, only when the field is accessed. `Indexed`,
`Unique`, `KeepStored`, `Shape`, `Inline`, `IdentitySkip` and
`IdentitySkipWhenNone` are rejected on it, as is a `Large` field on a
`dedup="by_value"` class. On MongoDB the field is not chunked: it is one
compressed `binData` value in the record's document (absent when `None`), so
the whole document, compressed field included, must stay under MongoDB's
16 MB BSON limit; a save that would exceed it raises `RecordTooLargeError`
before the record is inserted. A MongoDB fetch reads and decompresses the
value with the rest of the document, on every fetch, whether or not the field
is accessed.

For the distinction between exact storage and approximate SQL comparisons, see
[Exact rationals, approximate comparisons](db-querying.md#exact-rationals-approximate-comparisons).

### Float tensors

A float matrix, such as one that starts out as a numpy array, is declared as
`Annotated[tuple[tuple[float, ...], ...], Shape(rows, cols)]`. It is laid out
like a `FracVector` tensor, but its `DOUBLE` columns are the whole value, with
no `*_exact` text column:

- `Shape(3, 3)` stores nine columns `basis_0` to `basis_8` inline (row-major).
  An optional (`| None`) fixed tensor is `None` when its columns are NULL.
- `Shape(0, 3)` stores a child table with one row per matrix row and three
  element columns `coords_0` to `coords_2`. Stored-property queries can count
  or filter those rows (a child scope's `field("value")` is its first column).

The field value must be in the canonical form `tuple[tuple[float, ...], ...]`
with the declared shape, because content identity is computed from it before
the store sees it; the store raises `ValueError` for any other form instead
of converting it, but requires nothing more, so a hand-built canonical tuple
may hold `inf` (or `NaN`, where the backend stores it and the field is outside
content identity). `httk.core.storage.float_matrix` is the strict normaliser:
it produces the canonical form from nested sequences or arrays without
importing numpy, folds `-0.0` to `0.0` and rejects non-finite values. Call it
in the record's `__post_init__`:

```python
from dataclasses import dataclass
from typing import Annotated

from httk.core.storage import Shape, float_matrix


@dataclass(frozen=True)
class RelaxedCell:
    basis: Annotated[tuple[tuple[float, ...], ...], Shape(3, 3)]
    coords: Annotated[tuple[tuple[float, ...], ...], Shape(0, 3)]

    def __post_init__(self) -> None:
        object.__setattr__(self, "basis", float_matrix(self.basis, 3, rows=3))
        object.__setattr__(self, "coords", float_matrix(self.coords, 3))
```

Each element follows the plain-`float` rules above: `-0.0` is stored as
`0.0`, and SQLite rejects `NaN`. `Indexed` indexes every column of a fixed
float tensor. `Unique` is rejected, because no single column carries the
value. `KeepStored` is rejected on every tensor field, exact or float.
Entry providers serve float tensors as lists of lists, with OPTIMADE type
`list of list of float`.

## Storing and fetching

`Backend` names where data lives; `SqlStore` saves and reconstructs
instances. Saving deduplicates per the class's `StorageInfo.dedup` policy
(by content identity by default), and `transaction()` scopes several
operations into one database transaction:

```python
from httk.store import SqliteStore

# or SqliteStore(entry_records={}) in memory
store = SqliteStore("example.sqlite", entry_records={})  # first-time custom-record store
# Reopen an initialized database with: SqliteStore("example.sqlite")

with store.transaction():
    sid = store.save(record)  # returns the integer sid; dedups; recurses

same_record = store.fetch(StructureRecord, sid)  # a lazy row, decoded on access
eager = store.fetch(StructureRecord, sid, eager=True)  # fully materialized now
```

A source object with an exact `__httk_storage_record__` can be saved directly;
`save(source, as_record=OtherRecord)` selects another declared projection.
Nested record fields are projected recursively. A projected source must expose
any derived `stored_property` declared by its target record because storage
does not construct an intermediate record merely to evaluate that property.
Stores trust what they are given: no save runs a record's
`__httk_validate__` classmethod unless asked to. Open the store with
`validate_records=True` to run it for every record instance a write encodes
(top-level and nested), or pass `validate=True` (or `validate=False` to
override a validating store) to `save()`, `replace()` or `bulk_ingest()`. To
check records without a store, for example in parallel workers, call
`httk.core.storage.validate_storage_record(record)`. The setting is not
stamped, so it never affects reopening.
Optional child fields use presence columns, so `None` remains distinct from an
empty child value.

Fields marked `IdentitySkip` are metadata outside content identity. When a save
deduplicates onto an existing row, its metadata must agree with the stored row,
or the save raises `EntryMetadataConflictError`. A field also marked
`KeepStored` is never compared: the first non-null value wins, so a stored
value is kept and a stored `None` is filled in place from a later save of the
same content (the fill creates no revision). `FileRecord` marks its location
and file attributes this way, which is how a lost file's `url` comes back (see
[Lost files and `relocate_file`](db-recovery.md#lost-files-and-relocate_file)).

A store that declares entry families refuses, with `ValueError` and before any
table is created, a top-level save in two cases: the object's entry type names
a declared family whose records do not include the record, or the record is
registered for a family the store does not declare. Plain classes and
unregistered records are unaffected. Fix it with `as_record=<a declared
record>`, or declare the record (or its family) and reopen with
`upgrade=True`.

Repeated default fetches of one live `(class, sid)` return the same object (see
[Lazy records](#lazy-records) for the full identity contract). Join-objects
pointing at a stored instance are found with
`store.referring(TagClass, field="structure", to=record)`, which returns lazy
rows by default and accepts `eager=True`.

### Lazy records

`fetch()`, `fetch_many()`, `fetch_by_content_id()`, `fetch_entry()`, and
`referring()` return **lazy rows** by default: the parent row is read now, but
every child, reference, and derived field decodes only when first accessed, and
recursively — a lazy record's children are lazy rows too. Pass `eager=True` to
any of them to fully materialize the base dataclass up front. A lazy row is a
subclass of the storable class (`isinstance(row, StructureRecord)` holds, and
`type(row)` is the row subclass), exposes its database `sid`, and reuses the
memoized value on repeated access to one field.

**Identity.** Repeated default fetches of one live `(class, sid)` return the
same object; a live materialized instance takes precedence over creating a
proxy, so an `eager=True` fetch after a lazy one hands back a fresh instance and
replaces the cached slot (materialized-wins). Mixing eager and lazy access can
therefore yield two distinct but equal objects for one sid while a caller still
holds the older one. Eager materialization reuses live *materialized* nested
objects but not lazily fetched ones (the exact-type guard skips a proxy).
Internal cache maintenance — a failed write, dedup compensation after a save —
may re-materialize a later fetch. Strict `is` identity across arbitrary call
sequences is **not** promised, and never truly was: these cache clears already
qualified the older "very same object" wording.

**Lifetime.** A lazy row's deferred reads open a *fresh* connection outside the
originating transaction, so a record that must outlive its transaction,
connection, or engine should be fetched with `eager=True`. Accessing a lazy row
whose originating transaction rolled back raises `ExpiredLazyRecordError`
(naming the class and sid) — including on a field that was read before the
rollback, and including a child sequence whose deferred read executed inside the
rolled-back transaction. Committed-transaction rows and rows fetched outside any
transaction are unaffected. Engine disposal does **not** invalidate proxies: the
pool silently reconnects for file-backed databases, so the lifetime rule is
correctness discipline, not an enforced guard.

**Memory and cost.** A single live lazy row pins not just its own chunk (up to
500 parent rows plus any child blocks already read) but the transitive closure
of chunks and hydrators reached through its shared hydration context —
reference targets are pinned wholesale when first read, so one held record can
retain a broad slice of the graph until the cyclic garbage collector reclaims
it (proxies sit in reference cycles with their pinned chunk, so `gc.collect()`
is what frees them). Reading a field is a descriptor call plus the liveness
guard, so a repeated read of an already-decoded field costs a few hundred
nanoseconds rather than a plain-attribute access — bind a field to a local in
hot loops.

**Append-only framing.** The public store API is append-only, so rows a caller
fetched are not deleted or mutated in normal use. Under the lazy default, two
abnormal-deletion cases are honest caveats rather than guarded errors: abnormal
external deletion of a *referenced* row surfaces at attribute access as
`StaleResultError` naming the referenced class and sid, while abnormally deleted
*child* rows are indistinguishable from a legitimately empty sequence (child
rows carry no tombstones) and cannot raise. `KeyError` remains the at-call-time
contract for an absent parent sid, in both modes. A reference *field* memoizes
its target proxy without recording a per-field rollback token (unlike a child
sequence, which does): correctness still holds because the target's own chunk
carries the token and raises `ExpiredLazyRecordError` when the target's fields
are touched.

**Other behaviors.** A lazy row exposes stored/codec values without re-running
`__post_init__` (record authors keep `__post_init__` idempotent with respect to
stored representations); `eager=True` runs it. `dataclasses.replace(row, ...)`
returns a plain instance of the row class and does run `__post_init__`. Lazy
rows reject `copy.copy`, `copy.deepcopy`, and pickling (materialize with
`eager=True` first). Reference cycles are tolerated lazily — each hop is a fresh
proxy — whereas `eager=True` on a cyclic graph raises `SchemaError`. Storable
records must not declare `@dataclass(order=True)` — ordering comparisons
between a lazy row and a materialized instance raise `TypeError` (the generated
`__lt__` requires the exact class) — and none do in the workspace today.
