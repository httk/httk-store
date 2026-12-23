# Bulk ingestion

For SQLite, DuckDB, and PostgreSQL, `store.bulk_ingest()` is a faster path than
a `save()` loop for **building a store from scratch or appending a large
increment** to one. It returns a
`httk.store.backend.sql.bulk.BulkIngest` context manager that mirrors `save()` but buffers
encoded rows with pre-assigned sids and appends them in batches inside one
transaction, instead of one statement round-trip and an in-database
deduplication protocol per record. It is a near drop-in for the save loop:

```python
# Per-record save loop
with store.transaction():
    for structure in structures:
        store.save(structure)
```

```python
# Bulk-ingest drop-in
with store.bulk_ingest() as bulk:
    for structure in structures:
        bulk.save(structure)
```

Reach for it when the increment is large; for a handful of records the ordinary
`save()` path is simpler and the round-trips it saves are negligible.

On DuckDB each table's rows go in as one `INSERT … SELECT unnest(...)` per
10,000-row chunk, every column bound as one array parameter, because DuckDB
runs an `executemany` as one prepared execution per row. Batches that the array
form cannot store identically, binary (`Large()` chunk) tables, and chunks
averaging more than 4,096 characters of text per row keep `executemany`, as every other
backend does.

ClickHouse bulk ingestion is fresh-store-only and always uses the deferred
finalizer (`finalize="parity"` raises `RuntimeError`). It stages rows as
Parquet, so it needs the `httk-store[clickhouse,parallel]` extras. It is
nontransactional: it provides no rollback or exact restoration, its marker
residue fails closed, and the default recovery is drop-and-reingest (see
[ClickHouse bulk-fenced writes](db-recovery.md#clickhouse-bulk-fenced-writes)).

**`NaN` floats.** Bulk ingest stores `NaN` exactly as `save()` does. On
PostgreSQL the deferred and parallel paths stage rows through SQLite shards,
which cannot represent `NaN`; the workers record every `NaN` cell, in scalar
and list-of-floats (child) fields alike, and the load restores it. A SQLite
store cannot hold `NaN` at all, so every SQLite ingest path raises `ValueError`
naming the table and column, like `save()`.

## Contract

**Exclusive write ownership.** While a `bulk_ingest()` context is open the
store's ordinary write path belongs to it: `save()`, `ensure_tables()`, and
`transaction()` on the same `httk.store.backend.sql.SqlStore` raise `RuntimeError`, and a
second `bulk_ingest()` context on the same store is refused. Reads from an
already-open store remain available; a new open is rejected while an
empty-store ingest marker is present.

**SQLite/DuckDB transaction and restoration.** On SQLite and DuckDB, the whole
ingest runs in a single transaction that commits only on clean exit. Any exception — a metadata
conflict, a uniqueness violation, or one you raise inside the block — rolls the
transaction back, drops every table the context created, restores any index it
dropped, removes its staging tables, and clears the store's identity caches,
leaving the store exactly as it was before the context opened. For an
empty-store ingest, cleanup verifies that only the metadata table remains and
then clears its marker, so retrying is safe. A hard crash can leave the marker
behind; subsequent opens reject that store and require dropping and re-ingesting
it.

These transaction and restoration guarantees do not apply to ClickHouse. Its
nontransactional ingest uses the marker as a fail-closed recovery gate; an
interrupted marker defaults to drop-and-re-ingest.

**Deduplication and uniqueness are post-conditions, not per-row checks.** Within
the stream, records deduplicate set-wise in memory by the class's
`StorageInfo.dedup` policy (content identity by default, `by_value`, or `none`),
exactly as `save()` would. Global uniqueness against what is already stored is
enforced at the boundaries rather than per row: on a physically empty store the
record tables are created index-less and their separable indexes (content-id
uniqueness, `Indexed`/`Unique`, composite, and child parent-sid) are built once
the stream completes — building the unique index *is* the verification, and a
duplicate aborts the ingest. On a populated store each flushed chunk is staged
into an ordinary `bulkstage_<table>` table and resolved set-wise against the
target: a content-id anti-join, a `by_value` whole-parent-column anti-join with
null-safe equality, and a sid remap that rewrites every still-buffered reference
to the deduplicated existing sid.

Serial parity finalization synchronizes durable entry identity ownership only
for rows appended by that ingest. It keeps one allocated sid range per backing
table; deduplicated rows create no new claims. New claims still enforce public
and immutable identity uniqueness against all existing family owners. Parallel
and deferred initial builds, and explicit ownership upgrades, validate every
surviving entry row.

**Validation is opt-in.** Like `save()`, an ingest runs no record
`__httk_validate__` classmethod unless asked to: `bulk_ingest(validate=True)`
runs it for every encoded record instance in the serial, deferred and parallel
paths alike, and `validate=None`, the default, follows the store's
`validate_records` setting. With validation on, each distinct object is
validated once per chunk (per worker chunk with `workers>1`); with it off,
nothing is validated or memoized.

**Returned sids are provisional.** `bulk.save()` returns an integer sid like
`save()`, but it is provisional while the context is open: a record that
deduplicates against a row the store already held is remapped to that existing
sid at flush. After the context exits cleanly,
`httk.store.backend.sql.bulk.BulkIngest.resolved_sid` maps any returned sid — provisional
or final — to its durable stored sid. It keys on the bare sid value, so resolve
a returned sid against the type it was saved as (sids are allocated per table,
and one value can recur across tables).

**Nested entry promotion.** `bulk.save(envelope, promote=StructureRecord)`
makes every nested `StructureRecord` occurrence a top-level entry while keeping
the envelope as the returned root. Pass an iterable of classes to promote more
than one record type. Each class must be reachable from the envelope's stored
schema; projection, role marking, and entry dispatch all remain inside the same
worker task.

**Weak links.** `bulk.save(obj, links={"notes": [...], "tags": ...})` adds
weak links from the saved record's lineage, mapping each declared link name to
one target or an iterable of targets, like `save(links=...)`. The targets need
not be stored first: the ingest saves each one as a top-level entry,
deduplicated like any other save, so an equal target the store already holds
resolves to its existing row. At each flush the link rows follow `link()`: a
pair that is already live is left alone, a retracted pair is revived under its
old lineage, and a new pair founds a fresh one. The same pair given again, in
the same chunk or a later one, adds no row. Each target counts as one save
towards `chunk_size` and the `on_progress` record total. An undeclared link name
raises `httk.store.backend.schema.SchemaError` and a target of the wrong type
raises `TypeError`, both at the `save()` call and before anything is buffered; a
failing target save records none of that call's links. Under
`finalize="deferred"` (including `"auto"` when it selects deferred) or
`workers>1` the links are resolved the same way, but once, after finalization,
from the values `save()` returned: those ingests start from an empty store, so
every link row is new. They therefore need the default `track_sids=True`; a
`links` mapping with at least one target in such an ingest opened with
`track_sids=False` is validated and then raises `ValueError`. The serial parity
path links with either setting.

```python
import datetime

from httk.core import Run, RunEntry
from httk.core.curation import Note, Tag
from httk.store import EntryIdScheme
from httk.store.backend.sql import Backend, SqlStore

store = SqlStore(
    Backend.sqlite(), entry_records={RunEntry: Run}, entry_ids=EntryIdScheme("example.org", "1")
)
note = Note(datetime.datetime(2026, 11, 25, tzinfo=datetime.UTC), "importer 1.0", "Dropped a stray loop.")
with store.bulk_ingest(finalize="parity") as bulk:
    bulk.save(Run(source_id="job-1"), links={"notes": note, "tags": Tag("source", "cod")})
    bulk.save(Run(source_id="job-2"), links={"notes": [note]})  # the same Note row, a second link
```

**`verify_metadata`** (default `True`, a plain `bool`) controls whether a
content-id hit compares its identity-excluded metadata against the first
in-memory occurrence — or against the stored row for a hit against existing
data — reproducing `save()` and raising
`httk.store.store_common.EntryMetadataConflictError` on a conflict. Pass
`verify_metadata=False` to skip the comparison when the stream is
known-consistent. A field marked `KeepStored` (for example the `url` and `name`
of `FileRecord`) is never compared, here or in `save()`: the first non-null
value wins. A stored value is kept and a differing incoming value is ignored,
but a stored NULL is filled in place from a non-null incoming value. The fill
updates identity-excluded metadata only, so it creates no new revision and the
content id is unchanged. This is how a lost file (`url=None`) gets its location
back when the same bytes are saved again from a real path. On the serial
`finalize="parity"` path the fill applies within a batch (the first non-null
occurrence wins) and against an already-stored row. The `finalize="deferred"`
and `workers>1` paths keep the first occurrence's values as stored, NULLs
included, and `verify_metadata=False` skips the fill along with the comparison;
a later `save()` of the same bytes fills such a row.

**`index_strategy`** (`"auto"`, `"keep"`, or `"rebuild"`, default `"auto"`)
governs only how an *existing* table's separable indexes are handled during an
append: `"keep"` appends through them, `"rebuild"` drops and recreates them at
the end (where the unique-index creation re-verifies global uniqueness), and
`"auto"` chooses per table by the staged-to-existing row ratio. On DuckDB, which
reserves a dropped index's name until commit, a `"rebuild"` decision instead
keeps the indexes in place — relying on their incremental maintenance — and
verifies content-id uniqueness with a duplicate scan at finalize; the final
indexes are identical either way.
A `workers>1` merge loads every worker's occurrences before collapsing
duplicates, so it drops a pre-created (necessarily empty) table's indexes for
the load and recreates them afterwards under every strategy.

**`finalize`** (`"auto"`, `"parity"`, or `"deferred"`, default `"auto"`)
chooses the finalization profile. `"deferred"` is an explicit fresh-store
profile at any worker count; `"parity"` is the historical in-database path.
`"auto"` selects deferred only for a physically empty, supported serial ingest;
it selects parity for every other case, including `workers>1`. At current batch
scales the parallel in-database merge is faster, while serial deferred gains
about 36%.

**Nested conflict paths differ by prefix.** Because the bulk encoder resolves
referenced and child records eagerly and only discovers their existing-row hits
at flush, an `httk.store.store_common.EntryMetadataConflictError` reached through
a `descend` field (a non-skipped reference whose target itself carries skipped
metadata) is reported at the descendant record's own path (`"Leaf.note"`) rather
than the ancestor field path `save()` would use (`"Root.primary.note"`). The
exception type, message template, and roll-back are identical; only the path
prefix differs.

**`chunk_size`** (default `100_000`) is the number of top-level `save()` calls
buffered before a flush. Buffered rows and the in-memory dedup indexes are held
until the next flush, so peak memory scales with the chunk size and each
record's fan-out into child and reference rows: lower it for very wide records
or a tight memory budget, raise it to amortize the staging round-trips over more
rows. Each weak-link target passed through `links=` counts as one save. The
deferred and parallel ingests keep every requested link pair in memory until
finalization. Identity
caches are deliberately not populated by bulk ingestion.

**`on_progress`** is an optional `(records_buffered_total, rows_flushed_total)`
callback invoked after each flush, for progress reporting over a long build;
each weak-link target counts as a buffered record.

## Performance

Bulk ingestion gains most on flat records with little fan-out: measured against
the per-record `save()` loop it is roughly **30x** faster on DuckDB and **13x**
on SQLite for flat rows, easing to about **5x** (DuckDB) and **4x** (SQLite) for
structure-shaped records whose child and reference tables dominate the row
count. These figures come from single-threaded runs against a tmpfs database, so
the per-record baseline they improve on is already I/O-favorable; both the
speed-up and the absolute throughput will differ on slower storage.

**Many small DuckDB commits.** An incremental build that commits one
`bulk_ingest()` per batch slows down on DuckDB when a table carries large text
columns: each automatic checkpoint (triggered once the WAL exceeds
`checkpoint_threshold`, 16 MiB by default) rewrites the columns of the table's
last, partially filled row group, so the cost per commit grows with the rows in
that row group (up to 122,880). Open such stores with a large threshold and an
explicit memory limit, since un-checkpointed data stays in DuckDB's buffer pool
and spills to its temporary directory:

```python
store = DuckdbStore("build.duckdb", checkpoint_threshold="16GB", memory_limit="8GB")
```

`reclaim_space("full")` still rewrites such a store under DuckDB's default
threshold: its copy is a single commit, which a large threshold would keep in
memory, every index included, instead of checkpointing it into the new file.

**Very large values.** DuckDB reads and rewrites a column 2048 rows at a time
and keeps all of that vector's values in memory at once, so a run of
consecutive rows with multi-megabyte text can exhaust memory, and a checkpoint
over it fails with "failed to pin block". Declare such fields
`Annotated[str, Large()]` (or `bytes`; see
[Declaring a storable class](db-records.md#declaring-a-storable-class)): the
value is stored zlib-compressed in chunk rows of at most 64 KiB, which bounds a
vector to 2048 × 64 KiB = 128 MiB per column and thread whatever the input.
A bulk ingest still buffers the compressed chunks of a whole `chunk_size` of
records before it flushes, so lower `chunk_size` for records dominated by
`Large` values.

## Parallel ingestion

For the *offline build* of a store from a large stream, `bulk_ingest(workers=N)`
with `N > 1` encodes the stream in a pool of forked worker processes and merges
their per-table shards set-wise. Encoding — the bottleneck for structure-shaped
records — runs across cores; the merge (loading shards, collapsing cross-worker
duplicates, renumbering to compact sids, and building the indexes) runs once in
the main process inside the ingest's single transaction.

```python
with store.bulk_ingest(workers=12) as bulk:
    bulk.save(layout_record)
    for material in materials:
        bulk.save(material)
```

On DuckDB workers hand rows off as Parquet shards, so parallel mode there needs
`pyarrow`; install it with the combined extra:

```console
$ pip install "httk-store[duckdb,parallel]"
```

SQLite workers write one native shard database each and need no extra dependency.
On DuckDB each worker opens its own shard database, so cap DuckDB's memory and
threads per process with the `HTTK_DUCKDB_MEMORY_LIMIT` and
`HTTK_DUCKDB_THREADS` environment variables (see
[DuckDB resources](db.md#duckdb-resources)).

**Empty target only.** Parallel mode is for building a fresh store, not for
appending: opening `workers>1` on a store that already holds application rows is
refused (use `workers=1` for incremental appends). On DuckDB the restriction is
stronger — *any* pre-existing application table is refused, because the merge
renumbers and deletes rows in place and DuckDB will not do that through a live
foreign-key constraint.

**Physical schema is foreign-key free.** SQLite and DuckDB use the same FK-free
physical DDL for serial and parallel builds. Logical reference, ownership,
child-element, and dispatch edges remain available to the storage algorithms,
while column types, keys, checks, and indexes are unchanged.

**Provisional tokens.** Because a worker encodes each object asynchronously, the
sid is not known when `save` returns; in parallel mode `save` returns an opaque
token instead. After the context exits cleanly,
`httk.store.backend.sql.bulk.BulkIngest.resolved_sid` maps each returned token to its
durable stored sid, exactly as it maps a provisional sid on the serial path. A
lost task (an unpicklable object, or a worker that crashed or was killed) aborts
the ingest rather than committing a partial store, and `on_progress` is rejected
up front because per-flush counts are not observable across processes.

**Identity-excluded metadata restriction.** The merge verifies identity-excluded
(`IdentitySkip`) metadata with a grouped column scan rather than by reconstructing
every duplicate record. That covers scalar skip columns and skipped references to
content-addressed or by_value records, and it reports a conflict against the
schema field. A few shapes fall outside it and are rejected up front (naming
`workers=1`): an identity-excluded child *sequence*, an identity-excluded
reference to — or `descend` into — a non-deduplicated (`dedup="none"`) record,
and a self-referential identity-excluded reference. Opening with
`verify_metadata=False` lifts the restriction.

**Measured speed-up.** Building the ~9,000-material altermagnets store into a
file-backed DuckDB database, parallel mode reaches about **6.6x** at 24 workers
when replicas share substructure (the realistic case, where the merge collapses
many cross-worker duplicates) and about **11x** at 24 workers with distinct roots
and shared atomic descendants (each material and its structure distinct, their
cells/sites/species still shared, so the merge collapses much less). The encode
phase scales with the worker count; the merge is a small fixed fraction of the total.
The benefit is real only for large builds — the pool fork, the shard round-trip,
and the merge are pure overhead on a small stream — so `workers` defaults to `1`.
Reproduce with `benchmarks/bench50_parallel.py`.
