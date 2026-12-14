"""Generated core and *httk-analyse* record kinds keep every derived physical name within 63 characters."""

from httk.analyse import property_records as analyse

from httk.store.backend.schema import _bounded_identifier, resolve_schema
from httk.store.backend.sql.layout import normalize_entry_records
from httk.store.backend.sql.mapping import _stable_identifier, backing_dispatch_column_name


def test_generated_core_and_analyse_kinds_are_bounded():
    from httk.core import property_records as core
    from httk.core.data_records import (
        AverageTotalEnergyRecord,
        DataRecord,
        DataRecordEntry,
        DerivedDataRecord,
        TotalEnergyRecord,
    )

    kinds = (
        DataRecord,
        DerivedDataRecord,
        TotalEnergyRecord,
        AverageTotalEnergyRecord,
        *core.RECORD_KINDS.values(),
        *analyse.RECORD_KINDS.values(),
        *analyse.DERIVED_RECORD_KINDS.values(),
    )
    layout = normalize_entry_records({DataRecordEntry: kinds})
    # The other families are the implicit standard-link targets.
    (family,) = (family for family in layout.families if family.family is DataRecordEntry)
    stable = [_stable_identifier("backing", name) for name in family.record_names]
    dispatch_columns = [backing_dispatch_column_name(name) for name in family.record_names]
    assert all(len(name) <= 63 and name.endswith("_sid") for name in dispatch_columns)
    assert len(set(dispatch_columns)) == len(dispatch_columns)
    # The dispatch bound is exercised: some backing columns were over-long before it.
    assert any(len(body) + len("_sid") > 63 for body in stable)
    shortened = 0
    for kind in kinds:
        schema = resolve_schema(kind)
        names = [schema.table_name, *(link.table_name for link in schema.links)]
        for spec in schema.fields:
            names.extend(column.name for column in spec.columns)
            if spec.child is not None:
                names.append(spec.child.table_name)
                names.extend(column.name for column in spec.child.element_columns)
                composed = f"{schema.table_name}_{spec.field}"
                if len(composed) > 63:
                    assert spec.child.table_name == _bounded_identifier(composed) != composed
                    shortened += 1
        assert all(len(name) <= 63 for name in names), kind
    # The bound is exercised: several generated child tables were over-long before it.
    assert shortened > 0
