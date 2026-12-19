# Legacy id-ledger golden fixture

`legacy_ledger_v1.sqlite` was produced on December 18 2026 by *httk-store*
`242b654` with *httk-core* `a258488`, the last commits before post-quantum
signatures, from pristine worktrees of those commits. It pins the version 1
container and segments that code wrote, so every later *httk-store* must keep
verifying it unchanged and append version 2 segments to it without touching
its version 1 segments (`tests/module/test_id_ledger_formats.py`).

- Signing key: role `identity`, the fixed **test-only** Ed25519 seed
  `bytes(range(64, 96))`, public key
  `ed25519:JUO5L/EJVRFHatyDadtt3JM2ZaEZeN2hQE7hBmypVZ0=`, fingerprint
  `sha256:03396219237f75a64f12aeb7f39723abf400b160c364980a765dac24aeba2464`.
- Ledger uuid `0000000000004000800000000000000a`, series `a`, bases
  `{"structures": "anyt.am.structure", "refs": "anyt.am.ref"}`.
- Segment 1 (`2026-12-18T00:00:00Z`): the empty creation segment.
- Segment 2 (`2026-12-18T00:00:01Z`): `src:1`, `src:2` (structures), `ref:1`
  (refs), and `src:1-dup` aliased to `src:1`'s id.
- Segment 3 (`2026-12-18T00:00:02Z`): `src:1-dup` superseded by a fresh
  assignment (a regrouping split).

The generator created the ledger with `IdLedger.create`, then made the two
appending sessions with `IdLedger.open`, with `uuid.uuid4` and the seal clock
replaced by the fixed values above.
