"""A built-in species row is a shared link target that carries its constituents as ``Inline()`` rows.

Nov 28 2026: built-in Inline fields. ``SpeciesRecord`` stays the element table behind a
structure's ``species`` (one row shared by every structure with the same species) while its own
``constituents`` became child rows with the constituent columns (no constituent element table).
"""

from fractions import Fraction
from typing import Any

import pytest
import sqlalchemy
from httk.core.storage import content_id

from httk.store import EntryIdScheme
from httk.store.backend.sql import SqlStore

pytest.importorskip("httk.atomistic")

_HALF = Fraction(1, 2)
_NA = [[0, 0, 0], [0, _HALF, _HALF], [_HALF, 0, _HALF], [_HALF, _HALF, 0]]
_CL = [[_HALF, _HALF, _HALF], [_HALF, 0, 0], [0, _HALF, 0], [0, 0, _HALF]]


def _structures() -> list[Any]:
    from httk.atomistic import Species, UnitcellStructure

    cl = Species("Cl", ("Cl",), (1,))
    mixed = Species("NaK", ("Na", "K"), (_HALF, _HALF))
    return [
        UnitcellStructure([[a, 0, 0], [0, a, 0], [0, 0, a]], _NA + _CL, (mixed, cl), ["NaK"] * 4 + ["Cl"] * 4)
        for a in (Fraction(563, 100), Fraction(570, 100))
    ]


def test_species_link_target_with_inline_constituents_round_trips(store_factory: Any) -> None:
    from httk.atomistic import StructureEntry, UnitcellStructureRecord, UnitcellStructureView

    store = store_factory(
        entry_records={StructureEntry: UnitcellStructureRecord}, entry_ids=EntryIdScheme("httk.test", "1")
    )
    structures = _structures()
    sids = [store.save(structure) for structure in structures]
    for sid, structure in zip(sids, structures, strict=True):
        for eager in (False, True):
            fetched = UnitcellStructureView(store.fetch(UnitcellStructureRecord, sid, eager=eager))
            assert fetched == structure
            assert content_id(fetched) == content_id(structure)
    if isinstance(store, SqlStore):
        names = set(sqlalchemy.inspect(store._database.engine).get_table_names())
        assert "atomistic_species_constituent_record" not in names
        with store._read_connection() as connection:
            species = store._table("atomistic_species_record")
            constituents = store._table("atomistic_species_record_constituents")
            assert connection.execute(sqlalchemy.select(sqlalchemy.func.count()).select_from(species)).scalar() == 2
            rows = connection.execute(
                sqlalchemy.select(constituents.c["chemical_symbol"]).order_by(
                    constituents.c["atomistic_species_record_sid"], constituents.c["constituents_index"]
                )
            ).scalars()
            assert sorted(rows) == ["Cl", "K", "Na"]  # shared species rows: constituents stored once
