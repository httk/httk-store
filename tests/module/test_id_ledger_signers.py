"""Id-ledger signers: explicit key refs, the keyless default, refusals and the historical signer."""

import logging
import shutil
from pathlib import Path

import pytest
from conftest import TESTS_DIR
from httk.core.crypto import ED25519, generate_private_key
from httk.core.identity import add_identity, identity_ring, rekey_identity
from httk.core.project import initialize_project, sealing
from httk.core.project.sealing import SealKey

from httk.store import IdLedger, IdLedgerError, IdLedgerSignerError

_BASES = {"structures": "anyt.am.structure", "refs": "anyt.am.ref"}
_SERIES = "a"
_LEGACY = TESTS_DIR / "data" / "legacy_formats" / "legacy_ledger_v1.sqlite"
_LEGACY_FINGERPRINT = "sha256:03396219237f75a64f12aeb7f39723abf400b160c364980a765dac24aeba2464"


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTK_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HTTK_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)


def _alice() -> str:
    """Configure the default identity ``alice`` with an Ed25519 key and return its fingerprint."""

    add_identity("alice", "Alice", "alice@example.org", algorithm=ED25519)
    return _default_fingerprint("alice")


def _default_fingerprint(short: str) -> str:
    (key,) = [key for key in identity_ring(short) if key.default]
    return key.fingerprint


def _seed_file(path: Path) -> str:
    """Write a fresh Ed25519 seed file and return its key's fingerprint."""

    key = generate_private_key(ED25519)
    path.write_text(key.text, encoding="ascii")
    return key.public_key.fingerprint


def _logged_signers(caplog: pytest.LogCaptureFixture) -> str:
    return next(record.getMessage() for record in caplog.records if "audit record" in record.getMessage())


def _no_leftovers(path: Path) -> None:
    assert not path.exists()
    assert not path.with_name(path.name + ".lock").exists()


# -- the keyless default -----------------------------------------------------


def test_open_without_signers_is_keyless(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    fingerprint = _alice()
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity"]) as ledger:
        assert ledger.signer_fingerprints == (fingerprint,)
    before = path.read_bytes()
    with IdLedger.open(path) as ledger:  # the configured identity is never used implicitly
        assert ledger.signer_fingerprints == ()
    assert path.read_bytes() == before
    ledger = IdLedger.open(path)
    ledger.assign("k1", "structures")
    with pytest.raises(sealing.SealError, match="no signing key"):
        ledger.close()
    assert path.with_name(path.name + ".lock").exists()  # held for a retry, as before
    path.with_name(path.name + ".lock").unlink()
    assert path.read_bytes() == before


def test_create_needs_signers_or_keys(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    _alice()
    with pytest.raises(TypeError, match="needs signers="):
        IdLedger.create(path, bases=_BASES, series=_SERIES)
    _no_leftovers(path)


# -- resolving refs ----------------------------------------------------------


def test_identity_ref_signs_with_the_default_identity(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "ids.sqlite"
    fingerprint = _alice()
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity"]) as ledger:
        ledger.assign("k1", "structures")
    with caplog.at_level(logging.INFO, logger="httk.store.id_ledger"), IdLedger.open(path, read_only=True):
        pass
    assert fingerprint in _logged_signers(caplog)
    IdLedger.open(path, read_only=True, trusted_keys=[fingerprint]).close()


def test_identity_selector_refs(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    alice = _alice()
    add_identity("bob", "Bob", "bob@example.org", algorithm=ED25519)
    bob = _default_fingerprint("bob")
    refs = ["identity:bob", f"identity:alice#{ED25519}", f"identity:alice#{alice[:19]}"]
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=refs) as ledger:
        assert ledger.signer_fingerprints == (bob, alice, alice)
    IdLedger.open(path, read_only=True, trusted_keys=[alice, bob]).close()


def test_project_ref_defaults_to_the_ledger_directory(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    initialize_project(project, name="ledger project", algorithm=ED25519)
    project_key = sealing.resolve_signing_keys(["project"], project_root=project).keys[0][1]
    expected = sealing.signing_key(project_key).public_key.fingerprint
    inside = project / "ids" / "ids.sqlite"
    inside.parent.mkdir()
    with IdLedger.create(inside, bases=_BASES, series=_SERIES, signers=["project"]) as ledger:
        assert ledger.signer_fingerprints == (expected,)
    outside = tmp_path / "elsewhere" / "ids.sqlite"
    outside.parent.mkdir()
    with pytest.raises(IdLedgerError, match="'project'"):
        IdLedger.create(outside, bases=_BASES, series=_SERIES, signers=["project"])
    _no_leftovers(outside)
    with IdLedger.create(outside, bases=_BASES, series=_SERIES, signers=["project"], project_root=project) as ledger:
        assert ledger.signer_fingerprints == (expected,)


def test_a_project_rekey_between_open_and_close_refuses_the_segment_of_the_former_pin(tmp_path: Path) -> None:
    from httk.core.project.rekey import rekey_project

    project = tmp_path / "project"
    project.mkdir()
    initialize_project(project, name="ledger project", algorithm=ED25519)
    path = project / "ids.sqlite"
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["project"]) as ledger:
        ledger.assign("k1", "structures")
    before = path.read_bytes()
    ledger = IdLedger.open(path, signers=["project"])
    resolved = IdLedger.open(
        path, read_only=True, keys=sealing.resolve_signing_keys(["project"], project_root=project).keys
    )
    ledger.assign("k2", "structures")
    rekey_project(project, algorithm=ED25519)
    with pytest.raises(IdLedgerSignerError, match=r"may no longer sign here.*delete the lock .*and rerun"):
        ledger.close()
    assert path.read_bytes() == before  # nothing was written, and the lock is kept as for any failed close
    lock = path.with_name(path.name + ".lock")
    assert lock.exists()
    lock.unlink()
    # Reopened, the project ref resolves to the current pin, which signs.
    with IdLedger.open(path, signers=["project"]) as ledger:
        assert ledger.signer_fingerprints != resolved.signer_fingerprints
        ledger.assign("k2", "structures")
    resolved.close()


def test_file_ref_and_order(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    alice = _alice()
    seed = tmp_path / "builder.seed"
    builder = _seed_file(seed)
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=[str(seed), "identity"]) as ledger:
        assert ledger.signer_fingerprints == (builder, alice)
    with IdLedger.open(path, signers=[str(seed)]) as ledger:
        ledger.assign("k1", "structures")
        assert ledger.signer_fingerprints == (builder,)
    IdLedger.open(path, read_only=True, trusted_keys=[builder]).close()  # the identity signed only segment 1
    with pytest.raises(IdLedgerError, match="untrusted"):
        IdLedger.open(path, read_only=True, trusted_keys=[alice])


def test_a_relative_seed_ref_names_the_file_beside_the_ledger_not_in_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger_dir = tmp_path / "ledger"
    elsewhere = tmp_path / "elsewhere"
    ledger_dir.mkdir()
    elsewhere.mkdir()
    beside = _seed_file(ledger_dir / "ops.seed")
    decoy = _seed_file(elsewhere / "ops.seed")
    assert beside != decoy
    monkeypatch.chdir(elsewhere)
    with IdLedger.create(ledger_dir / "ids.sqlite", bases=_BASES, series=_SERIES, signers=["ops.seed"]) as ledger:
        assert ledger.signer_fingerprints == (beside,)
    with IdLedger.open(
        ledger_dir / "ids.sqlite",
        signers=["ops.seed"],
        project_root=elsewhere,
    ) as ledger:
        assert ledger.signer_fingerprints == (decoy,)
    monkeypatch.setenv("HOME", str(elsewhere))
    with IdLedger.open(ledger_dir / "ids.sqlite", signers=["~/ops.seed"]) as ledger:
        assert ledger.signer_fingerprints == (decoy,)


def test_keys_fingerprints_match_signers(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    key: SealKey = ("identity", bytes(range(32)))
    with IdLedger.create(path, bases=_BASES, series=_SERIES, keys=[key]) as ledger:
        assert ledger.signer_fingerprints == (sealing.signing_key(key[1]).public_key.fingerprint,)


# -- refusals ----------------------------------------------------------------


def test_signers_and_keys_are_mutually_exclusive(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    _alice()
    key: SealKey = ("identity", bytes(range(32)))
    with pytest.raises(TypeError, match="mutually exclusive"):
        IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity"], keys=[key])
    _no_leftovers(path)
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity"]):
        pass
    with pytest.raises(TypeError, match="mutually exclusive"):
        IdLedger.open(path, signers=["identity"], keys=())
    with pytest.raises(TypeError, match="project_root= only applies"):
        IdLedger.open(path, keys=[key], project_root=tmp_path)
    with pytest.raises(TypeError, match="single string"):
        IdLedger.open(path, signers="identity")
    with pytest.raises(IdLedgerError, match="names no key"):
        IdLedger.open(path, signers=[])
    assert not path.with_name(path.name + ".lock").exists()


def test_partial_resolution_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    _alice()
    missing = tmp_path / "missing.seed"
    with pytest.raises(IdLedgerSignerError, match=r"do not all resolve.*missing\.seed") as raised:
        IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity", str(missing)])
    assert "'identity'" not in str(raised.value).partition(": ")[2]  # only the refused ref is named
    _no_leftovers(path)
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity"]):
        pass
    before = path.read_bytes()
    for refs in (["identity", "project"], ["identity:nobody"], [f"identity:alice#{'sha256:' + '0' * 8}"]):
        with pytest.raises(IdLedgerError, match="do not all resolve"):
            IdLedger.open(path, signers=refs)
        assert not path.with_name(path.name + ".lock").exists()
    assert path.read_bytes() == before


def test_identity_ref_without_a_configured_identity_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    with pytest.raises(IdLedgerError, match="'identity'"):
        IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity"])
    _no_leftovers(path)


# -- rotation keeps history --------------------------------------------------


def test_rotated_identity_keeps_the_historical_signer(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "ids.sqlite"
    _alice()
    with IdLedger.create(path, bases=_BASES, series=_SERIES, signers=["identity"]) as ledger:
        first = ledger.signer_fingerprints
        ledger.assign("k1", "structures")
    rekey_identity("alice", algorithm=ED25519)
    second = (_default_fingerprint("alice"),)
    assert second != first
    with caplog.at_level(logging.INFO, logger="httk.store.id_ledger"):
        ledger = IdLedger.open(path, signers=["identity"])
    assert first[0] in _logged_signers(caplog)
    assert second[0] not in _logged_signers(caplog)
    assert ledger.signer_fingerprints == second
    with ledger:
        ledger.assign("k2", "structures")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="httk.store.id_ledger"):
        IdLedger.open(path, read_only=True, trusted_keys=[*first, *second]).close()
        IdLedger.open(path, read_only=True).close()
    logged = _logged_signers(caplog)
    assert logged.index(first[0]) < logged.index(second[0])
    with pytest.raises(IdLedgerError, match="untrusted"):
        IdLedger.open(path, read_only=True, trusted_keys=list(second))
    # The older key stays selectable from the ring by its fingerprint.
    with IdLedger.open(path, read_only=True, signers=[f"identity:alice#{first[0]}"]) as ledger:
        assert ledger.signer_fingerprints == first


# -- an httk-core without the key-ref resolver -------------------------------


def test_older_core_guard_is_lazy_for_keyless_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    legacy = tmp_path / "legacy.sqlite"
    shutil.copyfile(_LEGACY, legacy)
    monkeypatch.delattr(sealing, "resolve_signing_keys")
    with IdLedger.open(legacy, read_only=True, trusted_keys=[_LEGACY_FINGERPRINT]) as ledger:
        assert ledger.signer_fingerprints == ()
        assert ledger.lookup("src:1") == "anyt.am.structure-a-1"
    with pytest.raises(IdLedgerError, match="httk-core is too old for this httk-store.*resolve_signing_keys"):
        IdLedger.open(legacy, signers=["identity"])
    assert not legacy.with_name(legacy.name + ".lock").exists()
    ledger = IdLedger.open(legacy, read_only=True, keys=[("identity", bytes(range(64, 96)))])
    with pytest.raises(IdLedgerError, match="httk-core is too old"):
        _ = ledger.signer_fingerprints
