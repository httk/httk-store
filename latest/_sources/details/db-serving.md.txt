# Serving through OPTIMADE

The example uses the `StructureRecord` and `Author` classes and `store` from
[Declaring, storing, and fetching records](db-records.md).

`StoreEntryProvider` bridges a store to the `httk.core.EntryProvider`
contract: it auto-generates an OPTIMADE entry-type definition per served class
from its schema (every schema-derived property named with a registered
database-specific prefix, `_httk_` by default), yields JSON-able records, and
declares relationships for reference fields — and for exposed weak links (see
[Weak links](db-relationships.md#weak-links)) — whose target class is also served. It also serves
the run family's `StrongLink` provenance edges (see
[Strong links](db-relationships.md#strong-links-provenance-edges)): the forward keys on the run
records, and the derived reverse keys on every served target family:

```python
from httk.store.backend.sql import StoreEntryProvider

provider = StoreEntryProvider(store, {"structures": StructureRecord, "authors": Author})
```

Handing the provider to *httk-serve*'s `adapter_from_providers` serves the
database as an OPTIMADE API. *httk-store* does not depend on *httk-serve*: the
provider handoff uses the httk-core contract, while *httk-serve* also consumes
*httk-store*'s neutral query and store APIs. Fields with no OPTIMADE value
representation (`bytes`, custom codecs) are not served, and rationals are
served as their nearest floats. The provider is also registered (as
`store-db-store`) for discovery through the `httk.core` registry.

Each served record also exposes its lineage identity as the integer property
`_httk_logical_id` (see [Record replacement and lineages](db-revisions.md#record-replacement-and-lineages)),
filterable like any other served field. Pass `only_latest=True` to
`StoreEntryProvider` to serve only the latest row of each lineage.

For a runnable end-to-end example, see
[Serving a database as an OPTIMADE API](https://docs.httk.org/httk-serve/dev/main/examples/serve_as_optimade.html)
in *httk-serve*. Serving integration tests live there too, so *httk-store*
can be developed and released without installing its downstream consumer.

## Exporting a dataset

`httk store export STORE-FILE OUT.ZIP` (or `httk.store.export_dataset(store,
out)` from Python) writes a zip archive holding a consistent snapshot of a
SQLite store, taken with SQLite's backup API, beside every OPTIMADE entry-type
and property definition its declared families serve, and a `manifest.json`
recording the store's SHA-256 digest and its family declaration. A reader can
therefore interpret the data without the Python packages that wrote it:

```console
$ httk store export results.sqlite results-dataset.zip
exported dataset to /path/to/results-dataset.zip
```

DuckDB stores are refused, because a safe single-file snapshot of them is not
implemented. Two differing definitions under one definition id, or a family
with no entry-type definition, raise an error instead of being exported.
Property definitions are compared and exported without their
`x-optimade-requirements`, which refine a property per entry type.
