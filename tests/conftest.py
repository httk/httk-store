"""Session-wide setup shared by this repository's tests.

``tests/module/test_examples.py`` runs each example script in a *subprocess* whose
working directory is a fresh temporary one, so an example that writes files
cannot pollute the checkout. That interacts badly with one thing: Python
resolves a **relative** ``PYTHONPATH`` entry against each process's own working
directory, not against the directory pytest was started in.

It matters whenever a repository is tested straight from a source checkout
rather than from an install — the sibling httk repositories are developed that
way, with invocations such as ``PYTHONPATH=src:../httk-store/src pytest``. Left
alone, those relative entries would resolve against the temporary directory in
the child process and point at nothing, so every example would fail to import
its own package: a false failure that says nothing about the example.

Absolutizing the inherited entries once, up front, makes them mean what the
caller meant — in this process and in every subprocess it spawns. It is a no-op
when ``PYTHONPATH`` is unset (the installed case, including CI) or when its
entries are already absolute.
"""

import os
import uuid
from pathlib import Path

import pytest

#: The ``tests/`` directory and the repository root, for tests that read repository files.
TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent


def clickhouse_test_uri() -> str:
    """Return the configured ClickHouse URI or skip with the setup pointer."""
    uri = os.environ.get("HTTK_TEST_CLICKHOUSE_URI")
    if not uri:
        pytest.skip(
            "HTTK_TEST_CLICKHOUSE_URI is not set; run `make clickhouse-dev-server` and see tests/clickhouse/README.md"
        )
    return uri


# DuckDB's default memory_limit is ~80% of system RAM PER INSTANCE; across
# parallel pytest workers that multiplies into machine-wide OOM. Divide a fixed
# suite-wide budget across the xdist workers (each worker process sees the
# worker count in PYTEST_XDIST_WORKER_COUNT), clamped so a serial run still
# gets full single-test performance. An explicitly exported
# HTTK_DUCKDB_MEMORY_LIMIT always wins.
def _duckdb_test_memory_limit() -> str:
    budget_mb = int(os.environ.get("HTTK_DUCKDB_TEST_MEMORY_BUDGET_MB", "4096"))
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    return f"{max(512, min(4096, budget_mb // max(1, workers)))}MB"


os.environ.setdefault("HTTK_DUCKDB_MEMORY_LIMIT", _duckdb_test_memory_limit())
# Likewise DuckDB starts one worker thread per CPU per instance; the tiny test
# databases gain nothing from that, and across xdist workers it multiplies into
# thousands of threads against task limits. An exported value always wins.
os.environ.setdefault("HTTK_DUCKDB_THREADS", "2")


def _small_duckdb_default_connection() -> None:
    # duckdb_engine reads DuckDB's reserved keywords through the process-wide default
    # connection, which takes no config: on DuckDB 2 that is about 140 threads in every
    # test process. Give each one a small default connection before any engine exists.
    try:
        import duckdb
    except ImportError:
        return
    install = getattr(duckdb, "set_default_connection", None)  # DuckDB 1.1 and later
    if install is None:
        return
    config: dict[str, object] = {"threads": 1}
    if int(duckdb.__version__.split(".")[0]) >= 2:
        config["async_threads"] = 1
    install(duckdb.connect(config=config))


_small_duckdb_default_connection()

from httk.store.backend.sql import Backend, SqlStore


@pytest.fixture(autouse=True)
def _fail_loudly_for_abandoned_bulk_contexts(monkeypatch):
    """Clean up and fail a test that abandoned a successfully entered bulk context.

    Backend disposal must still wait for a legitimate long finalizer.  A test
    that bypasses ``__exit__`` is different: release its local ownership before
    fixture teardown so the failure is reported instead of turning into a
    deadlock in ``Backend.dispose()``.
    """
    from httk.store.backend.sql.bulk import BulkIngest

    entered: list[BulkIngest] = []
    original_enter = BulkIngest.__enter__

    def tracked_enter(bulk: BulkIngest):
        result = original_enter(bulk)
        entered.append(bulk)
        return result

    monkeypatch.setattr(BulkIngest, "__enter__", tracked_enter)
    yield
    abandoned = [
        bulk
        for bulk in entered
        if bulk._store._bulk_active or bulk._bulk_lifecycle_guard is not None or bulk._bulk_lock_held
    ]
    cleanup_errors: list[BaseException] = []
    for bulk in abandoned:
        try:
            if bulk._entered and not bulk._closed:
                bulk.__exit__(RuntimeError, RuntimeError("test abandoned bulk context"), None)
        except BaseException as error:
            cleanup_errors.append(error)
        finally:
            bulk._release_connection(bulk._connection)
            bulk._connection = None
            bulk._close_workers()
            bulk._release_bulk_ownership()
            bulk._store._release_bulk_context()
    if abandoned:
        detail = ", ".join(type(bulk._store).__name__ for bulk in abandoned)
        if cleanup_errors:
            detail += f" (cleanup errors: {cleanup_errors!r})"
        raise AssertionError("test left claimed bulk_ingest context(s): " + detail)


_PYTHONPATH = os.environ.get("PYTHONPATH")
if _PYTHONPATH:
    os.environ["PYTHONPATH"] = os.pathsep.join(
        os.path.abspath(entry) if entry else entry for entry in _PYTHONPATH.split(os.pathsep)
    )


@pytest.fixture(scope="session")
def mongo_test_client():
    """Reuse one live-client pool while each test still receives a new database.

    A ``MongoClient`` owns topology-monitor and pool allocations. Closing one
    after every parametrized test releases its sockets but not necessarily the
    worker allocator's RSS high-water mark; the neutral behavior suite alone
    used to create dozens. A session client is safe here because databases are
    unique and are dropped after each test.
    """
    uri = os.environ.get("HTTK_TEST_MONGODB_URI")
    if not uri:
        pytest.skip("HTTK_TEST_MONGODB_URI is not set")
    from pymongo import MongoClient

    client = MongoClient(
        uri,
        w="majority",
        journal=True,
        readConcernLevel="majority",
        serverSelectionTimeoutMS=1000,
    )
    try:
        client.admin.command("ping")
    except Exception as error:
        client.close()
        pytest.skip(f"MongoDB test server is unreachable: {error}")
    try:
        yield client
    finally:
        client.close()


@pytest.fixture(params=["sqlite", "duckdb", "mongo", "postgresql"])
def store_backend(request):
    """Select each backend supported by the neutral store behavior suite."""
    if request.param == "duckdb":
        pytest.importorskip("duckdb_engine")
    if request.param == "mongo":
        yield request.param, request.getfixturevalue("mongo_test_client")
        return
    if request.param == "postgresql":
        from postgres_support import postgres_admin_uri

        postgres_admin_uri()  # skip early when no admin URI is configured
    yield request.param, None


class _StoreFactory:
    """Callable factory returning real stores plus a same-database reopen path."""

    def __init__(self, backend, mongo_client, databases):
        self._backend = backend
        self._mongo_client = mongo_client
        self._databases = databases
        self._postgres_isolated = []
        self._stores = {}

    def __call__(self, *, entry_records=None, entry_ids=None, transactions="never", validate_records=False):
        if self._backend == "sqlite":
            database = Backend.sqlite()
            declaration = entry_records if entry_records is not None else {}
            store = SqlStore(
                database, entry_records=declaration, entry_ids=entry_ids, validate_records=validate_records
            )
        elif self._backend == "duckdb":
            database = Backend.duckdb()
            declaration = entry_records if entry_records is not None else {}
            store = SqlStore(
                database, entry_records=declaration, entry_ids=entry_ids, validate_records=validate_records
            )
        elif self._backend == "postgresql":
            from postgres_support import IsolatedPostgresDatabase

            isolated = IsolatedPostgresDatabase()
            self._postgres_isolated.append(isolated)
            database = Backend.postgresql(isolated.uri)
            declaration = entry_records if entry_records is not None else {}
            store = SqlStore(
                database, entry_records=declaration, entry_ids=entry_ids, validate_records=validate_records
            )
        else:
            from httk.store.backend.mongo import MongoDatabase, MongoStore

            name = f"httk_behavior_{uuid.uuid4().hex}"
            assert self._mongo_client is not None
            database = MongoDatabase(self._mongo_client, name, transactions=transactions)
            declaration = entry_records if entry_records is not None else {}
            store = MongoStore(
                database, entry_records=declaration, entry_ids=entry_ids, validate_records=validate_records
            )
        self._databases.append(database)
        self._stores[id(store)] = (store, database, declaration, transactions)
        return store

    def reopen(self, store):
        """Return a fresh real store over the database used by ``store``."""
        try:
            original, database, declaration, transactions = self._stores[id(store)]
        except KeyError as error:
            raise ValueError("store was not created by this store_factory") from error
        if original is not store:
            raise ValueError("store was not created by this store_factory")
        if self._backend == "mongo":
            from httk.store.backend.mongo import MongoDatabase, MongoStore

            assert self._mongo_client is not None
            mongo_database = MongoDatabase(self._mongo_client, database.database.name, transactions=transactions)
            self._databases.append(mongo_database)
            return MongoStore(
                mongo_database,
                entry_records=declaration,
                entry_ids=getattr(original, "_entry_ids", None),
                validate_records=original.validate_records,
            )
        if self._backend == "postgresql":
            reopened = Backend.postgresql(database.engine.url)
            self._databases.append(reopened)
            return SqlStore(reopened, entry_records=declaration, validate_records=original.validate_records)
        return SqlStore(database, entry_records=declaration, validate_records=original.validate_records)


@pytest.fixture
def store_factory(store_backend):
    """Build fresh stores on fresh in-memory databases and dispose them at teardown."""
    backend, mongo_client = store_backend
    databases = []
    factory = _StoreFactory(backend, mongo_client, databases)

    try:
        yield factory
    finally:
        for database in databases:
            if factory._backend == "mongo":
                database.client.drop_database(database.database.name)
            else:
                database.dispose()
        # Pools disposed above; now drop each Postgres database (WITH FORCE).
        for isolated in factory._postgres_isolated:
            isolated.drop()


@pytest.fixture
def mongo_test_database(mongo_test_client):
    """Yield a fresh live MongoDB database when the test URI is configured."""
    from httk.store.backend.mongo import MongoDatabase

    name = f"httk_test_{uuid.uuid4().hex}"
    database = MongoDatabase(mongo_test_client, name)
    try:
        yield database
    finally:
        database.client.drop_database(name)


def time_limit(seconds: float, ceiling: float | None = None) -> float:
    """Return the wall-clock limit for work expected to take well under *seconds*.

    Local runs keep the limit as written, so a slowdown shows first where it is cheapest to
    investigate. Remote CI (``CI`` set, as GitHub Actions does) shares a few CPUs between many
    test workers, so it multiplies the limit by 10; ``HTTK_TEST_TIME_SCALE`` overrides the factor.
    *ceiling* caps the scaled limit below the slow path the test rules out when that path is a
    fixed time, such as a timeout in the code, so a scaled limit never accepts it.
    """
    raw = os.environ.get("HTTK_TEST_TIME_SCALE", "").strip()
    if raw:
        scale = float(raw)
        if not 0 < scale < float("inf"):
            raise ValueError(f"HTTK_TEST_TIME_SCALE must be a positive number, not {raw!r}")
    else:
        scale = 1.0 if os.environ.get("CI", "").strip().lower() in ("", "0", "false") else 10.0
    scaled = seconds * scale
    return scaled if ceiling is None else min(scaled, ceiling)
