"""Id-ledger format versions: the legacy v1 fixture, v2 appends, composite keys, UNVERIFIABLE, version refusals."""

import base64
import hashlib
import json
import logging
import shutil
import sqlite3
from pathlib import Path

import pytest
from conftest import TESTS_DIR
from httk.core import crypto
from httk.core._json import json_bytes
from httk.core.crypto import ED25519, MLDSA87_ED448_SHAKE256, PrivateKey, ed25519_verify, generate_private_key
from httk.core.project import sealing
from httk.core.project.sealing import SealKey, build_seal_body

from httk.store import IdLedger, IdLedgerError
from httk.store import id_ledger as id_ledger_module
from httk.store.id_ledger import LEDGER_KIND

_LEGACY = TESTS_DIR / "data" / "legacy_formats" / "legacy_ledger_v1.sqlite"
_LEGACY_SHA256 = "86b5b3e9aac9f8b303b628782577af7b2d5435a498176508f344e6974148e267"
_LEGACY_KEY: SealKey = ("identity", bytes(range(64, 96)))
_LEGACY_PUBLIC = "ed25519:JUO5L/EJVRFHatyDadtt3JM2ZaEZeN2hQE7hBmypVZ0="
_LEGACY_FINGERPRINT = "sha256:03396219237f75a64f12aeb7f39723abf400b160c364980a765dac24aeba2464"
_LEGACY_BINDINGS = {
    "ref:1": "anyt.am.ref-a-1",
    "src:1": "anyt.am.structure-a-1",
    "src:1-dup": "anyt.am.structure-a-3",
    "src:2": "anyt.am.structure-a-2",
}
_OTHER_KEY: SealKey = ("project", bytes(range(96, 128)))
_BASES = {"structures": "anyt.am.structure", "refs": "anyt.am.ref"}
_V2_DIGESTS = '{"1":"sha256","2":"shake256"}'

requires_composite = pytest.mark.skipif(
    not crypto.signature_algorithm_available(MLDSA87_ED448_SHAKE256), reason="no ML-DSA-87 + Ed448 backend"
)


def _legacy_copy(tmp_path: Path) -> Path:
    path = tmp_path / "ids.sqlite"
    shutil.copyfile(_LEGACY, path)
    return path


def _rows(path: Path, sql: str) -> list[tuple[object, ...]]:
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


def _execute(path: Path, sql: str, parameters: tuple[object, ...] = ()) -> None:
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        connection.execute(sql, parameters)
    finally:
        connection.close()


def _meta(path: Path) -> dict[str, str]:
    return {str(key): str(value) for key, value in _rows(path, "SELECT key, value FROM meta")}


def _segments(path: Path) -> list[tuple[object, ...]]:
    return _rows(path, "SELECT * FROM segments ORDER BY segment")


def _fingerprint(key: SealKey) -> str:
    return sealing.signing_key(key[1]).public_key.fingerprint


def _composite_key(role: str = "identity") -> SealKey:
    return (role, generate_private_key(MLDSA87_ED448_SHAKE256))


def _ids(ledger: IdLedger) -> dict[str, str]:
    return {key: binding.id for key, binding in ledger.bindings().items()}


# -- the legacy v1 fixture ---------------------------------------------------


def test_legacy_fixture_is_the_pristine_bytes() -> None:
    assert hashlib.sha256(_LEGACY.read_bytes()).hexdigest() == _LEGACY_SHA256
    assert _meta(_LEGACY)["ledger_format_version"] == "1"
    assert "body_digests" not in _meta(_LEGACY)
    subjects = [json.loads(str(row[4])) for row in _segments(_LEGACY)]
    assert [subject["ledger_format_version"] for subject in subjects] == [1, 1, 1]


def test_legacy_v1_ledger_verifies_unchanged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = _legacy_copy(tmp_path)
    with IdLedger.open(path, trusted_keys=[_LEGACY_FINGERPRINT], read_only=True) as ledger:
        assert _ids(ledger) == _LEGACY_BINDINGS
    with IdLedger.open(path, trusted_keys=[_LEGACY_PUBLIC], keys=[_LEGACY_KEY]) as ledger:
        assert ledger.assign("src:2", "structures") == "anyt.am.structure-a-2"  # idempotent: no write
    with caplog.at_level(logging.INFO, logger="httk.store.id_ledger"):
        IdLedger.open(path, read_only=True).close()
    assert any(_LEGACY_FINGERPRINT in record.getMessage() for record in caplog.records)
    assert path.read_bytes() == _LEGACY.read_bytes()
    with pytest.raises(IdLedgerError, match="untrusted"):
        IdLedger.open(path, trusted_keys=[_fingerprint(_OTHER_KEY)], read_only=True)


def test_legacy_v1_ledger_detects_tampering(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    _execute(path, "UPDATE records SET key = 'src:9' WHERE seq = 2")
    with pytest.raises(IdLedgerError, match="does not verify"):
        IdLedger.open(path, read_only=True)


# -- appending v2 to a v1 container ------------------------------------------


def test_v2_append_to_legacy_bumps_meta_and_keeps_v1_segments(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    v1_segments = _segments(path)
    v1_records = _rows(path, "SELECT * FROM records ORDER BY seq")
    with IdLedger.open(path, keys=[_LEGACY_KEY, _OTHER_KEY]) as ledger:
        assert ledger.assign("src:3", "structures") == "anyt.am.structure-a-4"
    assert _meta(path)["ledger_format_version"] == "2"
    assert _meta(path)["body_digests"] == _V2_DIGESTS
    segments = _segments(path)
    assert segments[:3] == v1_segments  # byte-identical history
    assert _rows(path, "SELECT * FROM records ORDER BY seq")[:5] == v1_records
    subject = json.loads(str(segments[3][4]))
    assert subject["ledger_format_version"] == 2
    assert len(str(segments[3][5])) == 128  # the SHAKE256/64 body digest, in the body_sha256 column
    signatures = json.loads(str(segments[3][6]))
    assert [(item["role"], item["key"]) for item in signatures] == [
        ("identity", _LEGACY_PUBLIC),
        ("project", sealing.signing_key(_OTHER_KEY[1]).public_key.text),
    ]
    with IdLedger.open(path, trusted_keys=[_LEGACY_FINGERPRINT], keys=[_LEGACY_KEY]) as ledger:
        assert ledger.lookup("src:3") == "anyt.am.structure-a-4"
        ledger.assign("src:4", "structures")  # a second v2 segment: no further meta change
    assert _meta(path)["ledger_format_version"] == "2"
    with IdLedger.open(path, trusted_keys=[_LEGACY_FINGERPRINT], read_only=True) as ledger:
        assert _ids(ledger) == {**_LEGACY_BINDINGS, "src:3": "anyt.am.structure-a-4", "src:4": "anyt.am.structure-a-5"}


def test_v2_append_failure_rolls_back_the_meta_bump(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _legacy_copy(tmp_path)
    connect = sqlite3.connect

    class _FailingSegmentInsert:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self._connection = connection

        def execute(self, sql: str, parameters: tuple[object, ...] = ()) -> sqlite3.Cursor:
            if sql.startswith("INSERT INTO segments"):
                raise sqlite3.OperationalError("disk I/O error (injected)")
            return self._connection.execute(sql, parameters)

        def close(self) -> None:
            self._connection.close()

    ledger = IdLedger.open(path, keys=[_LEGACY_KEY])
    ledger.assign("src:3", "structures")
    monkeypatch.setattr(id_ledger_module.sqlite3, "connect", lambda *a, **k: _FailingSegmentInsert(connect(*a, **k)))
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        ledger.close()
    monkeypatch.undo()
    assert path.read_bytes() == _LEGACY.read_bytes()  # closing the failed connection rolled the bump back
    ledger.close()  # the retry writes the v2 segment and the bump together
    assert _meta(path)["ledger_format_version"] == "2"
    assert IdLedger.open(path, trusted_keys=[_LEGACY_FINGERPRINT], read_only=True).lookup("src:3")


def test_v2_ledger_pins_its_signed_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ed25519 is deterministic: a writer and reader that changed the v2 message consistently would fail here.
    path = _legacy_copy(tmp_path)
    monkeypatch.setattr(sealing, "_utc_now", lambda: "2026-12-19T00:00:00Z")
    with IdLedger.open(path, keys=[_LEGACY_KEY]) as ledger:
        ledger.assign("src:3", "structures")
    segment = _segments(path)[3]
    subject = json.loads(str(segment[4]))
    body = {
        "format": "httk-seal",
        "format_version": 2,
        "kind": "httk-idledger-segment",
        "subject": subject,
        "created_at": "2026-12-19T00:00:00Z",
        "records": [{"key": "src:3", "family": "structures", "id": "anyt.am.structure-a-4"}],
        "signers": [{"role": "identity", "key": _LEGACY_PUBLIC}],
    }
    digest = hashlib.shake_256(b"httk-seal-v2\0" + json_bytes(body)).digest(64)
    pinned = (
        "5db62c4500ca46b325f466b70ca2ff8f8db41e86c64e6b06f4daf4d96623d93a"
        "be3808ec56b92bd5254e888a176bf967871f78b56fcddb7d959d7345a36ab047"
    )
    assert segment[5] == digest.hex() == pinned
    (signature,) = json.loads(str(segment[6]))
    assert signature == {
        "role": "identity",
        "key": _LEGACY_PUBLIC,
        "fingerprint": _LEGACY_FINGERPRINT,
        "signature": "K6EWsUtZClN5zVj5CFBksAftoKfMjTTtX2e8PxQGMt9zNPYhgDBJEKvJjylRJAr0BNY/Wskbr8da3xkcAGcpDA==",
    }
    public = base64.b64decode(_LEGACY_PUBLIC.partition(":")[2])
    assert ed25519_verify(public, b"httk-seal-v2\0" + digest, base64.b64decode(signature["signature"]))


# -- composite and mixed signers ---------------------------------------------


@requires_composite
def test_fresh_ledger_with_a_composite_key(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    key = _composite_key()
    with IdLedger.create(path, bases=_BASES, series="a", keys=[key]) as ledger:
        minted = ledger.assign("k1", "structures")
    assert _meta(path)["ledger_format_version"] == "2"
    signatures = json.loads(str(_segments(path)[0][6]))
    assert signatures[0]["key"].startswith(f"{MLDSA87_ED448_SHAKE256}:")
    with IdLedger.open(path, trusted_keys=[_fingerprint(key)], keys=[key]) as ledger:
        assert ledger.lookup("k1") == minted
        ledger.assign("k2", "structures")
    assert IdLedger.open(path, trusted_keys=[_fingerprint(key)], read_only=True).lookup("k2")
    with pytest.raises(IdLedgerError, match="untrusted"):
        IdLedger.open(path, trusted_keys=[_fingerprint(_OTHER_KEY)], read_only=True)


@requires_composite
def test_mixed_ed25519_and_composite_signers(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "ids.sqlite"
    composite = _composite_key("project")
    with IdLedger.create(path, bases=_BASES, series="a", keys=[_LEGACY_KEY, composite]) as ledger:
        ledger.assign("src:3", "structures")
    for anchor in (_LEGACY_FINGERPRINT, _fingerprint(composite)):  # either bound signer is a trusted signer
        assert IdLedger.open(path, trusted_keys=[anchor], read_only=True).lookup("src:3")
    with caplog.at_level(logging.INFO, logger="httk.store.id_ledger"):
        IdLedger.open(path, read_only=True).close()
    audit = next(record.getMessage() for record in caplog.records if "audit record" in record.getMessage())
    assert _LEGACY_FINGERPRINT in audit and _fingerprint(composite) in audit
    # Stripping the composite signature leaves the Ed25519 one over a body that bound both signers.
    signatures = json.loads(str(_segments(path)[1][6]))
    _execute(path, "UPDATE segments SET signatures = ? WHERE segment = 2", (json_bytes(signatures[:1]).decode(),))
    with pytest.raises(IdLedgerError, match="does not verify"):
        IdLedger.open(path, read_only=True)


@requires_composite
def test_composite_segments_append_to_the_legacy_container(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    composite = _composite_key("project")
    with IdLedger.open(path, keys=[composite]) as ledger:
        ledger.assign("src:3", "structures")
    with pytest.raises(IdLedgerError, match="segment 1 is signed by an untrusted key"):
        IdLedger.open(path, trusted_keys=[_fingerprint(composite)], read_only=True)  # history keeps its signer
    anchors = [_LEGACY_FINGERPRINT, _fingerprint(composite)]
    assert IdLedger.open(path, trusted_keys=anchors, read_only=True).lookup("src:3") == "anyt.am.structure-a-4"


# -- UNVERIFIABLE ------------------------------------------------------------


@requires_composite
def test_missing_composite_backend_is_unverifiable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = _legacy_copy(tmp_path)
    composite = _composite_key()
    with IdLedger.open(path, keys=[composite]) as ledger:
        ledger.assign("src:3", "structures")
    anchors = [_LEGACY_FINGERPRINT, _fingerprint(composite)]
    monkeypatch.setattr(crypto, "_composite_backend_available", lambda: False)
    with caplog.at_level(logging.WARNING, logger="httk.store.id_ledger"):
        assert IdLedger.open(path, read_only=True).lookup("src:3") == "anyt.am.structure-a-4"
    warning = next(record.getMessage() for record in caplog.records if "cannot check" in record.getMessage())
    assert "segment 4" in warning and anchors[1] in warning and "cryptography" in warning
    with pytest.raises(IdLedgerError, match="segment 4 signature cannot be checked here"):
        IdLedger.open(path, trusted_keys=anchors, read_only=True)
    # The digest and partition checks still run without the backend.
    _execute(path, "UPDATE records SET key = 'src:9' WHERE seq = 6")
    with pytest.raises(IdLedgerError, match="does not verify"):
        IdLedger.open(path, read_only=True)


def _future_algorithm_segment(path: Path) -> None:
    """Append a v2 segment signed by an Ed25519 key and a key of an algorithm this httk does not know."""

    subject = json.loads(str(_segments(path)[2][4]))
    subject.update(segment=4, first_record=6, record_count=0, ledger_format_version=2)
    future = {"role": "project", "key": "future-alg:AAAA", "fingerprint": "sha256:" + "ab" * 32, "signature": "AAAA"}
    ed25519 = sealing.signing_key(_LEGACY_KEY[1])
    body = build_seal_body(LEDGER_KIND, subject, [], format_version=2, keys=[_LEGACY_KEY])
    body["signers"] = [{"role": "identity", "key": ed25519.public_key.text}, {"role": "project", "key": future["key"]}]
    digest = hashlib.shake_256(b"httk-seal-v2\0" + json_bytes(body)).digest(64)
    signatures = [
        {
            "role": "identity",
            "key": ed25519.public_key.text,
            "fingerprint": _LEGACY_FINGERPRINT,
            "signature": base64.b64encode(ed25519.sign(b"httk-seal-v2\0" + digest)).decode(),
        },
        future,
    ]
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        connection.execute("BEGIN")
        connection.execute("UPDATE meta SET value = '2' WHERE key = 'ledger_format_version'")
        connection.execute("INSERT INTO meta(key, value) VALUES ('body_digests', ?)", (_V2_DIGESTS,))
        connection.execute(
            "INSERT INTO segments VALUES (4, 6, 0, ?, ?, ?, ?)",
            (body["created_at"], json_bytes(subject).decode(), digest.hex(), json_bytes(signatures).decode()),
        )
        connection.execute("COMMIT")
    finally:
        connection.close()


def test_unknown_signature_algorithm_is_unverifiable(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = _legacy_copy(tmp_path)
    _future_algorithm_segment(path)
    with caplog.at_level(logging.WARNING, logger="httk.store.id_ledger"):
        assert _ids(IdLedger.open(path, read_only=True)) == _LEGACY_BINDINGS
    warning = next(record.getMessage() for record in caplog.records if "cannot check" in record.getMessage())
    assert "future-alg" in warning and "not supported by this httk" in warning
    assert _LEGACY_FINGERPRINT in warning
    with pytest.raises(IdLedgerError, match="cannot be checked here"):
        IdLedger.open(path, trusted_keys=[_LEGACY_FINGERPRINT], read_only=True)


# -- tampering and versions --------------------------------------------------


def test_tampered_v2_segment_raises(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    with IdLedger.open(path, keys=[_LEGACY_KEY]) as ledger:
        ledger.assign("src:3", "structures")
    pristine = path.read_bytes()
    _execute(path, "UPDATE records SET id = 'anyt.am.structure-a-9' WHERE seq = 6")
    with pytest.raises(IdLedgerError, match="does not verify"):
        IdLedger.open(path, read_only=True)
    path.write_bytes(pristine)
    signatures = json.loads(str(_segments(path)[3][6]))
    added = sealing.sign_seal_body({"signers": sealing.seal_signers([_OTHER_KEY])}, [_OTHER_KEY], format_version=2)[1]
    _execute(path, "UPDATE segments SET signatures = ? WHERE segment = 4", (json_bytes(signatures + added).decode(),))
    with pytest.raises(IdLedgerError, match="does not verify"):
        IdLedger.open(path, read_only=True)


def test_v2_segment_in_a_rolled_back_v1_container_is_refused(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    with IdLedger.open(path, keys=[_LEGACY_KEY]) as ledger:
        ledger.assign("src:3", "structures")
    _execute(path, "UPDATE meta SET value = '1' WHERE key = 'ledger_format_version'")
    _execute(path, "DELETE FROM meta WHERE key = 'body_digests'")
    with pytest.raises(IdLedgerError, match="never exceed the container"):
        IdLedger.open(path, read_only=True)


def test_v2_container_without_v2_segment_is_refused(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    _execute(path, "UPDATE meta SET value = '2' WHERE key = 'ledger_format_version'")
    _execute(path, "INSERT INTO meta(key, value) VALUES ('body_digests', ?)", (_V2_DIGESTS,))
    with pytest.raises(IdLedgerError, match="without a version 2 segment"):
        IdLedger.open(path, read_only=True)


def test_unknown_container_version_names_the_remedy(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    _execute(path, "UPDATE meta SET value = '3' WHERE key = 'ledger_format_version'")
    with pytest.raises(IdLedgerError) as excinfo:
        IdLedger.open(path, read_only=True)
    assert str(excinfo.value) == (
        f"{path} is an httk-idledger-sqlite version 3 document; this httk reads versions 1-2. "
        "It was probably written by a newer httk; upgrade httk to read it."
    )


def test_unknown_segment_version_names_the_remedy(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    subject = json.loads(str(_segments(path)[1][4]))
    subject["ledger_format_version"] = 3
    _execute(path, "UPDATE segments SET subject = ? WHERE segment = 2", (json_bytes(subject).decode(),))
    with pytest.raises(IdLedgerError, match=r"segment 2 is an httk-idledger-segment version 3 document; .*newer httk"):
        IdLedger.open(path, read_only=True)


# -- an httk-core without the v2 seal API ------------------------------------


def test_too_old_httk_core_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v2 = _legacy_copy(tmp_path)
    with IdLedger.open(v2, keys=[_LEGACY_KEY]) as ledger:
        ledger.assign("src:3", "structures")
    legacy = tmp_path / "legacy.sqlite"
    shutil.copyfile(_LEGACY, legacy)
    monkeypatch.delattr(sealing, "seal_signers")
    with pytest.raises(IdLedgerError, match="httk-core is too old for this httk-store.*upgrade httk-core"):
        IdLedger.create(tmp_path / "new.sqlite", bases=_BASES, series="a", keys=[_LEGACY_KEY])
    assert not (tmp_path / "new.sqlite").exists()
    with pytest.raises(IdLedgerError, match="httk-core is too old"):
        IdLedger.open(v2, read_only=True)
    assert IdLedger.open(v2, read_only=True, verify=False).lookup("src:3")
    ledger = IdLedger.open(legacy, keys=[_LEGACY_KEY])  # the frozen v1 path still verifies
    ledger.assign("src:3", "structures")
    with pytest.raises(IdLedgerError, match="httk-core is too old"):
        ledger.close()
    assert legacy.read_bytes() == _LEGACY.read_bytes()


def test_private_key_values_sign_like_raw_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A SealKey may carry a PrivateKey of any algorithm; an Ed25519 one signs exactly like its raw seed.
    monkeypatch.setattr(sealing, "_utc_now", lambda: "2026-12-19T00:00:00Z")
    written = []
    for name, key in (("seed", _LEGACY_KEY), ("private", ("identity", PrivateKey(ED25519, _LEGACY_KEY[1])))):
        path = tmp_path / f"{name}.sqlite"
        shutil.copyfile(_LEGACY, path)
        with IdLedger.open(path, keys=[key]) as ledger:
            ledger.assign("src:3", "structures")
        written.append(_segments(path))
    assert written[0] == written[1]
