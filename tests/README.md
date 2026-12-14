# Tests

```
tests/
  conftest.py, *_support.py, clickhouse/, data/, fixtures/   shared support (TESTS_DIR, REPO_ROOT, store_factory, ...)
  module/        tests needing only the httk distributions this repository declares
  integration/   tests needing further httk-* distributions
```

Tests may depend only on the httk distributions this repository declares, directly or
through its `dev`/`ci` extras; for *httk-store* that is *httk-store*, *httk-core* and
*httk-atomistic*. Tests needing more (*httk-analyse*, *httk-serve*, ...) go in
`tests/integration/` and import those distributions unconditionally, without `importorskip`.
New integration tests of combined modules go in the module they test.

- `make test`: the module tests, normal profile (`make ci` runs them fail-fast, as GitHub CI does).
- `make test-extended`: adds the tests marked `extended`, at `HTTK_TEST_PROFILE=extended` depth; not run by `make ci` (the database jobs in `.github/workflows/ci.yaml` run the extended profile against live servers).
- `make test-integration`: the integration tests; needs the sibling modules installed.
- `make ci-all`: `make ci`, then the integration tests.

Database arms skip unless their `HTTK_TEST_*_URI` variables are set (see `clickhouse/README.md`).
`tools/check_test_layout.py` enforces the layout; `make lint` runs it.
