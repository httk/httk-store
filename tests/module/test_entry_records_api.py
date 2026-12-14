"""Coverage for the compact decorated-record SQL store declaration."""

import hashlib
from dataclasses import dataclass
from typing import Annotated

import pytest
from httk.atomistic import UnitcellStructureRecord
from httk.core import DataEntryRecord, DataRecord, FileRecord, Property, Run, entry_record, register_entry_record

from httk.store import EntryIdScheme, SqliteStore
from httk.store.backend.sql import optimade_filter_searcher
from httk.store.storage_layout import declaration_json, normalize_entry_types, schema_fingerprint_json

# Every layout declaring an entry record gains the standard-link target families.
_LINK_TARGETS = {
    "external_database_entries": ("core-external-database-entry",),
    "notes": ("core-note",),
    "references": ("core-reference-record",),
    "tags": ("core-tag",),
}


@entry_record("test.result")
class Result(DataEntryRecord):
    formation_energy: Annotated[float, Property(description="Formation energy", unit="eV")]


@entry_record("test.result_with_structure")
class ResultWithStructure(DataEntryRecord):
    formation_energy: Annotated[float, Property(description="Formation energy", unit="eV")]
    structure: UnitcellStructureRecord


@entry_record("test.alpha")
class Alpha(DataEntryRecord):
    value: Annotated[float, Property(description="Alpha value")]


@entry_record("test.beta")
class Beta(DataEntryRecord):
    score: Annotated[int, Property(description="Beta score")]


@dataclass(frozen=True)
class PrivateEnvelope:
    structure: UnitcellStructureRecord


@dataclass(frozen=True)
class UnservedRegistered:
    payload: UnitcellStructureRecord


register_entry_record(
    name="test-unserved-registered",
    record=f"{__name__}:UnservedRegistered",
    definition_id="https://schemas.optimade.org/defs/v1.3/entrytypes/optimade/calculations",
)


@entry_record("test.enveloped")
class Enveloped(DataEntryRecord):
    payload: PrivateEnvelope


@entry_record("test.unserved_envelope")
class UnservedEnvelope(DataEntryRecord):
    payload: UnservedRegistered


@entry_record("test.alpha")
class DuplicateName(DataEntryRecord):
    other: Annotated[str, Property(description="Duplicate name")]


def test_records_declaration_saves_reopens_and_discovers_properties(tmp_path) -> None:
    path = tmp_path / "results.sqlite"
    store = SqliteStore(path, records=[Result], entry_ids=EntryIdScheme("test", "1"))
    sid = store.save(Result(formation_energy=-1.25))
    store.close()

    reopened = SqliteStore(path, records=[Result])
    result = reopened.fetch(Result, sid)
    assert result.formation_energy == -1.25
    assert reopened.layout.declaration == {"__httk_records": ("test.result",), **_LINK_TARGETS}
    matches = optimade_filter_searcher(reopened, Result, "_httk_custom_formation_energy < 0").results()
    assert [row[0].formation_energy for row in matches] == [-1.25]
    reopened.close()


def test_records_declaration_includes_registered_references() -> None:
    store = SqliteStore(None, records=[ResultWithStructure], entry_ids=EntryIdScheme("test", "1"))
    assert store.layout.declaration == {
        "__httk_records": ("test.result_with_structure",),
        "files": ("core-file",),
        "structures": ("atomistic-unitcell-structure",),
        **_LINK_TARGETS,
    }
    store.close()


def test_records_declaration_traverses_private_nested_records() -> None:
    store = SqliteStore(None, records=[Enveloped], entry_ids=EntryIdScheme("test", "1"))
    assert "structures" in store.layout.declaration
    store.close()


def test_records_declaration_traverses_registered_records_without_families() -> None:
    store = SqliteStore(None, records=[UnservedEnvelope], entry_ids=EntryIdScheme("test", "1"))
    assert "structures" in store.layout.declaration
    assert "test-unserved-registered" not in store.layout.declaration
    store.close()


def test_multiple_decorated_records_keep_one_merged_definition(tmp_path) -> None:
    store = SqliteStore(tmp_path / "multiple.sqlite", records=[Alpha, Beta], entry_ids=EntryIdScheme("test", "1"))
    family = next(layout.family for layout in store.entry_layout if layout.name == "__httk_records")
    definition = family.entry_type_definition()
    assert {"_httk_custom_value", "_httk_custom_score"} <= set(definition.properties)
    layout = next(layout for layout in store.entry_layout if layout.name == "__httk_records")
    assert {record.__httk_entry_name__ for record in layout.records} == {"test.alpha", "test.beta"}
    alpha_sid = store.save(Alpha(value=-1.0))
    beta_sid = store.save(Beta(score=7))
    store.close()
    reopened = SqliteStore(tmp_path / "multiple.sqlite", records=[Alpha, Beta])
    assert reopened.fetch(Alpha, alpha_sid).value == -1.0
    assert reopened.fetch(Beta, beta_sid).score == 7
    reopened.close()


def test_multiple_decorated_records_reject_duplicate_stable_names() -> None:
    with pytest.raises(ValueError, match="record name"):
        SqliteStore(None, records=[Alpha, DuplicateName])


def test_records_declaration_is_mutually_exclusive_with_explicit_layout() -> None:
    with pytest.raises(TypeError, match="mutually exclusive"):
        SqliteStore(None, records=[Result], entry_records={})


def test_records_declaration_accepts_registered_core_records() -> None:
    store = SqliteStore(None, records=[ResultWithStructure, Run, FileRecord], entry_ids=EntryIdScheme("test", "1"))
    assert store.layout.declaration == {
        "__httk_records": ("test.result_with_structure",),
        "files": ("core-file",),
        "runs": ("core-run",),
        "structures": ("atomistic-unitcell-structure",),
        **_LINK_TARGETS,
    }
    store.close()


def test_records_declaration_listing_referenced_record_does_not_duplicate() -> None:
    store = SqliteStore(
        None, records=[ResultWithStructure, UnitcellStructureRecord], entry_ids=EntryIdScheme("test", "1")
    )
    assert list(store.layout.declaration).count("structures") == 1
    store.close()


def test_records_declaration_rejects_unregistered_undecorated_class() -> None:
    @dataclass(frozen=True)
    class Plain:
        value: int

    with pytest.raises(ValueError, match="entry_record.*register_entry_record"):
        SqliteStore(None, records=[Plain])


def test_records_declaration_rejects_two_families_serving_one_entry_type() -> None:
    with pytest.raises(ValueError, match="both serve entry type 'records'"):
        SqliteStore(None, records=[Result, DataRecord])


def test_decorated_only_records_layout_is_unchanged() -> None:
    layouts = {
        # FileRecord.url became nullable (lost files), via the structure source_file.
        # Re-pinned 2026-10-22: the `references` weak link on the unitcell structure
        # and FileRecord tables (only their `links` entries changed).
        # Re-pinned November 5, 2026 (all three): plain floats lost their `_exact` column
        # (storage protocol "3"): formation_energy, Alpha.value and, via the structure,
        # SpeciesConstituentRecord.mass. Restoring the old float codec columns alone
        # reproduces the previous eb908fc1a6719b56 / 6f112d9b5ed9c225 / 1329a570deae655b;
        # NumericUnitcellStructureRecord is not part of these layouts.
        # Re-pinned November 13, 2026 (FU7): the unit-cell structure gained its bond network
        # reference and two bond-source references (additive: new nullable columns and tables).
        # Re-pinned November 23, 2026: FileRecord gained the indexed `content_sha256` column
        # (httk-core da6b815), reached via the structure source_file; dropping that field alone
        # reproduces the previous 4ab72ae883b05698.
        # Re-pinned November 25, 2026 (additive: a new nullable column and a new table): the unit-cell
        # structure gained the `bonds_dimensions_mask` column (httk-atomistic 0e4b936, alone
        # 1f5cf5b9cc629370) and its bond network the nullable `torsions` reference to the new
        # BondTorsionsRecord table plus a torsions-source reference (httk-atomistic 40d0659).
        # Re-pinned November 25, 2026 (all three): every entry record gains the four standard weak
        # links (references, notes, tags, external) and the layouts the four link-target families.
        # Resolving only the previously declared `references` links (FileRecord, unit-cell structure)
        # and no target families reproduces 167cf05b3e5f3727 / 84a01b57df46e5e0 / 0e5c3dbfcf40770e.
        # Re-pinned November 25, 2026 (all three): the implicit notes family's `author` column became
        # `source`; the previous pins were be68932b14a19368 / 1885909d7e27a4ec / ed9cdf0772454f31.
        # Re-pinned November 26, 2026 (all three): the implicit external_database_entries family's
        # `database` column was split into `database_provider` and a nullable `database`, and its
        # index widened; the previous pins were 73e25798f4f226fe / 580468d366fd860d / f36d7e38afbc1f7c.
        # Re-pinned November 28, 2026: FileRecord `media_type` left content identity, became
        # nullable (default None) and KeepStored (not additive: a rebuild is required); the previous
        # pin was 76722073d607b085.
        # Re-pinned Nov 28 2026 (all three): built-in Inline fields (run edges, product_of, reference
        # persons, composition amounts, species constituents, ...); the previous pins were
        # 7630a5aac300b4cb / 6107bd8dc03568e3 / 5f628e53c1502008.
        (ResultWithStructure,): "651703e6d636cd58",
        (Result,): "af8ff19869230464",
        (Alpha, Beta): "969db781cb6f7ca0",
    }
    for records, digest in layouts.items():
        layout = normalize_entry_types(list(records))
        text = declaration_json(layout) + schema_fingerprint_json(layout)
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == digest


@entry_record("test.with_detail")
class WithDetail(DataEntryRecord):
    detail: DataRecord


def test_records_declaration_allows_referenced_colliding_family() -> None:
    store = SqliteStore(None, records=[WithDetail], entry_ids=EntryIdScheme("test", "1"))
    assert {"__httk_records", "records"} <= set(store.layout.declaration)
    store.close()


@entry_record("test.nullable_props")
class NullableProps(DataEntryRecord):
    energy: Annotated[float | None, Property(description="Nullable energy")] = None
    source: Annotated[str, Property(description="Source path")] = ""
    flag: Annotated[bool, Property(description="A flag")] = False


def test_is_known_and_is_unknown_filters_on_decorated_properties() -> None:
    store = SqliteStore(None, records=[NullableProps], entry_ids=EntryIdScheme("test", "1"))
    store.save(NullableProps(energy=1.5, source="a", flag=True))
    store.save(NullableProps(energy=None, source="b", flag=False))
    plan = store.stored_property_plan(store.entry_layout[0].family)

    def sources(filter_string: str) -> set[str]:
        return {row[0].source for searcher in plan.filter_searchers(filter_string) for row in searcher.results()}

    assert sources("_httk_custom_energy IS UNKNOWN") == {"b"}
    assert sources("_httk_custom_energy IS KNOWN") == {"a"}
    assert sources("NOT _httk_custom_energy IS KNOWN") == {"b"}
    assert sources("_httk_custom_source IS KNOWN") == {"a", "b"}
    assert sources("_httk_custom_flag IS KNOWN") == {"a", "b"}
    store.close()
