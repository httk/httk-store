# Entry families and schema layout

## Vocabulary

An entry family is a logical key such as `StructureEntry`.
A record is a durable frozen-dataclass representation; a family may have several.
Backend/View is the representation pattern: a backend owns data, and a view presents it.
A content id identifies the record's content across stores; a SID is only a local row id.

Every database starts with a persisted, versioned layout declaration. Passing
`entry_records={}` says that this is a private/custom-record store with no
queryable entry families. An entry store instead maps each registered logical
family to the exact durable Record representation or representations it may
contain:

```python
store = SqlStore(
    db,
    entry_records={StructureEntry: UnitcellStructureRecord},
)
```

Applications may keep a private entry family out of global plugin discovery.
Supply its stable persistence names and classes directly with
`EntryFamilyDeclaration` and `EntryRecordDeclaration`:

```python
from httk.store import EntryFamilyDeclaration, EntryRecordDeclaration

private_entries = EntryFamilyDeclaration(
    name="my-application-publications",
    family=PublicationEntry,
    records=(
        EntryRecordDeclaration(
            name="my-application-publication",
            record=PublicationRecord,
        ),
    ),
)
store = SqlStore(db, entry_families=(private_entries,))
```

This is a store-local binding, not a registry operation. The store persists
the stable names and optional entry-definition IRIs but never persists or
imports arbitrary Python paths. Consequently, every reopen of a store with
application-owned declarations must supply the same `entry_families` value.
Omitting it raises `EntryLayoutBindingError`. Installed reusable modules should
continue to use registry-backed `entry_records`, which permits automatic
resolution on `SqlStore(db)`.
Both arguments may be supplied together when one store combines reusable
module families with application-private families; name or class collisions
are rejected while constructing the combined layout.

A single record is queried directly. A tuple of two or more records creates
a small family dispatch table, while the representation-specific data remains
in its normalized Record tables. Saving an exact configured record (including
saving a naturally bound domain object) makes it discoverable through
`fetch_entry(StructureEntry, content_id)`; that method returns the actual
concrete Record.

Later registry-backed `SqlStore(db)` calls trust the persisted declaration for
which classes and families are stored. Beyond the declaration, reopen also
verifies a per-table *schema fingerprint*: the resolved on-disk layout and
content identity of every declared class and its referenced classes — the
logical `identity_name`, dedup, indexes, links, and each field's role, codec,
columns, child tables, identity participation, and list-vs-tuple container. A
fingerprint JSON document has a `tables` mapping plus `entry_id_tables`, the
physical backing-table names of families with an entry definition id. A
record class whose stored shape or identity changed since creation — a gained or
retyped field, a new codec, a changed index, a `list`↔`tuple` swap, an added
`IdentitySkip`, a changed `identity_name` — is rejected up front with
`StorageLayoutUpgradeRequiredError`, whose diff names the offending tables
(`{"schema": {table: {"expected", "actual"}}}`) rather than failing later at use
(or, worse, silently breaking `content_id` deduplication). A code move or rename
is safe only when the record pins an explicit `identity_name` (every shipped
httk record does); without a pin the qualified class name *is* the content
identity, so the move changes `content_id` and the store correctly refuses to
open. Tables are still created lazily on the first write; reads never issue DDL.
Old, unversioned, or incompatible layouts raise
`StorageLayoutUpgradeRequiredError`; this redesign does not migrate old stores,
so rebuild them explicitly — with one exception below.

The internal `Run.source_id` field is served under its wire name `_httk_source_id`
on the `_httk_runs` entry type. That prefixing is not hand-written at the serving
edge: it is produced by `EntryTypeDefinition.served_form()`, the single wire-naming
authority, which prefixes the internal `runs`/`source_id` names when the definition
is served. `_httk_source_id` is a nullable, queryable, sortable string containing
the identifier assigned by the system that executed the run (for example, an
httk-workflow `<workspace_id>:<job_id>`), and it participates in the run's content
identity. Adding it therefore changes the
`core_run` schema fingerprint and requires rebuilding existing stores; it is not
an additive `upgrade=True` change.

### Physical names

The store derives every physical name from the record layout: tables, child
and link tables, columns, bookkeeping columns such as `<table>_sid`,
`<field>_index`, `<field>_present` and `<field>_exact`, sid sequences,
dispatch columns and staging tables. A derived name of at most 63 UTF-8 bytes,
the portable identifier limit (PostgreSQL truncates longer ones), is used
verbatim. A longer name is shortened deterministically: it keeps its
bookkeeping suffix and replaces the tail of its body with `_` and the first 8
hex digits of the SHA-256 of the full name, so long names that share a prefix
stay distinct. Two layout objects that still end up with the same name are
rejected when the layout is built. Index and constraint names are shortened
the same way. A stored field name is never shortened: one longer than 63 UTF-8
bytes raises `SchemaError`. Served OPTIMADE property names, filters and search
DSL paths always use the logical field names, never the shortened physical
ones.

### Applying a purely additive change with `upgrade=True`

When the *only* difference is additive, the reopen is applied instead of
rejected by passing `SqlStore(db, ..., upgrade=True)`. Additive means: new
tables, plus new fields that are each **non-child, non-derived, marked
`IdentitySkip` or `IdentitySkipWhenNone`, and whose columns are all nullable** —
with every pre-existing table attribute and field byte-identical. The identity
marker is the key requirement: a field that participates in content identity
would change the `content_id` of byte-identical pre-existing rows, silently
diverging dedup, dispatch, and federation identity, so such an added field is
rejected (the error names the field and tells you to mark it `IdentitySkip` or
`IdentitySkipWhenNone`, or rebuild). An `IdentitySkipWhenNone` field leaves the
canonical form only while it is `None`, which every pre-existing row reads back,
so it is equally additive; the fingerprint records it as `"when_none"`, so
switching a field between the two markers is a non-additive change. A nullable
reference to another storable class qualifies too, for example
`source_file: Annotated[FileRecord | None, IdentitySkipWhenNone()] = None`: the
upgrade adds the nullable `source_file_sid` column and creates the referenced
table if it does not exist yet. Added child (list/tuple),
derived (`stored_property`), non-nullable, removed, or retyped fields, changed
table attributes, and any protocol difference all still raise; `upgrade=True`
never widens or drops. The one additive *declaration* change is appending
record kinds to an existing family or adding a family; see
[Adding record kinds or families to an existing store](db-revisions.md#adding-record-kinds-or-families-to-an-existing-store)
for its append-only rule, entry-id numbering offset, crash safety and stale-writer
guard.

The apply creates every not-yet-created declared table whole (so a pre-existing
row that references a *new* table no longer reads as absent), adds each new
nullable column to the tables that already exist via `ALTER TABLE ... ADD
COLUMN` (plus any declared single-column index), then re-stamps the stored
fingerprint last. Old rows read back with the new fields as `None`, and their
`content_id` is unchanged. Every step is idempotent — already-present columns
are skipped and the index create is `IF NOT EXISTS` — and the re-stamp runs only
after all other verification passes, so a store interrupted mid-upgrade (SQLite
DDL escapes the open transaction) heals cleanly when you retry the same
`upgrade=True` open. When `upgrade` is left `False` and the difference is exactly
additive, the raised error carries a `hint` pointing at `upgrade=True`. Additive
upgrade is not offered on the ClickHouse bulk-fenced backend.

Because an added `IdentitySkip` field is identity-excluded metadata,
the store's metadata-agreement check means the new field can only carry a
non-`None` value on content first saved *after* the upgrade. Re-saving content
that already exists in order to populate the new field on it raises
`EntryMetadataConflictError` (the existing, correct guard against silently
mutating stored metadata), so plan to backfill by rebuilding rather than by
re-saving old content. An added `IdentitySkipWhenNone` field is identity when set: saving
old content with the field set yields a new `content_id` and therefore a new
row, while the pre-existing row stays as it was.
