"""Generated *httk-analyse* records with long derived physical names, stored end to end."""

import pytest
from httk.analyse import property_records as analyse

from httk.store import EntryIdScheme
from httk.store.backend.sql import SqlStore


def test_generated_analyse_records_with_long_child_tables(store_factory) -> None:
    """The records ``httk collect --into`` stores: generated child tables up to 93 characters before bounding."""
    from httk.core import DataRecordEntry, RunEdge, TotalEnergyRecord

    heat = analyse.HeatCapacityConstantPressureStandardErrorRecord
    conductivity = analyse.ThermalConductivityTensorStandardErrorRecord
    declaration = {DataRecordEntry: (TotalEnergyRecord, heat, conductivity)}
    store = store_factory(entry_records=declaration, entry_ids=EntryIdScheme("httk.test", "1"))
    source = store.fetch(TotalEnergyRecord, store.save(TotalEnergyRecord(-1.0)), eager=True)
    edge = (RunEdge("source", "_httk_records", source.id),)
    records = (heat(0.25, product_of=edge), conductivity(tuple(float(i) for i in range(9)), product_of=edge))
    for record in records:
        assert store.fetch(type(record), store.save(record), eager=True) == record

    # Deferred bulk ingest into a fresh store: its temporary stage/map relations
    # collided after PostgreSQL's truncation before they were bounded.
    fresh = store_factory(entry_records=declaration, entry_ids=EntryIdScheme("httk.test", "1"))
    if not isinstance(fresh, SqlStore):
        pytest.skip("bulk_ingest is SQL-only")
    tensors = [conductivity(tuple(float(i + j) for i in range(9))) for j in range(3)]
    with fresh.bulk_ingest(finalize="deferred") as bulk:
        for record in (*tensors, tensors[0]):
            bulk.save(record)
    searcher = fresh.searcher()
    variable = searcher.variable(conductivity)
    stored = sorted(row[0].thermal_conductivity_tensor_standard_error for row in searcher.results(r=variable))
    assert stored == sorted(record.thermal_conductivity_tensor_standard_error for record in tensors)
    assert fresh.fsck(known_types=(conductivity,), exclusive=True).violations == ()
