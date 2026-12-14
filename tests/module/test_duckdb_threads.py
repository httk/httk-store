"""DuckDB connection settings: ``threads`` caps (parameter and ``HTTK_DUCKDB_THREADS`` fallback) and ``checkpoint_threshold``."""

import pytest
import sqlalchemy

pytest.importorskip("duckdb_engine")

from httk.store.backend.sql import Backend
from httk.store.backend.sql.stores import DuckdbStore


def _threads(store: DuckdbStore) -> int:
    with store._database.engine.connect() as connection:  # pyright: ignore[reportPrivateUsage]
        return int(connection.execute(sqlalchemy.text("SELECT current_setting('threads')")).scalar_one())


def test_threads_parameter_caps_duckdb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HTTK_DUCKDB_THREADS", raising=False)
    with DuckdbStore(threads=2, entry_records={}) as store:
        assert _threads(store) == 2


def test_threads_cap_bounds_the_os_threads_of_an_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    # DuckDB 2.0 also starts async_threads (4 per CPU by default): the cap must cover them.
    import duckdb

    monkeypatch.delenv("HTTK_DUCKDB_THREADS", raising=False)
    with DuckdbStore(threads=2, entry_records={}) as store:
        assert _threads(store) == 2
        if int(duckdb.__version__.split(".")[0]) >= 2:
            with store._database.engine.connect() as connection:  # pyright: ignore[reportPrivateUsage]
                setting = connection.execute(sqlalchemy.text("SELECT current_setting('async_threads')"))
                assert int(setting.scalar_one()) == 2


def test_threads_environment_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTK_DUCKDB_THREADS", "2")
    with DuckdbStore(entry_records={}) as store:
        assert _threads(store) == 2
    with DuckdbStore(threads=3, entry_records={}) as store:
        assert _threads(store) == 3


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5"])
def test_invalid_threads_environment_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("HTTK_DUCKDB_THREADS", value)
    with pytest.raises(ValueError, match="HTTK_DUCKDB_THREADS"):
        Backend.duckdb()


def test_invalid_threads_parameter_refused() -> None:
    with pytest.raises(ValueError, match="threads"):
        Backend.duckdb(threads=0)


def test_checkpoint_threshold_reaches_connection() -> None:
    def threshold(store: DuckdbStore) -> str:
        with store._database.engine.connect() as connection:  # pyright: ignore[reportPrivateUsage]
            return str(
                connection.execute(sqlalchemy.text("SELECT current_setting('checkpoint_threshold')")).scalar_one()
            )

    with DuckdbStore(entry_records={}) as store:
        assert threshold(store) == "16.0 MiB"
    with DuckdbStore(checkpoint_threshold="1GB", entry_records={}) as store:
        assert threshold(store) == "953.6 MiB"
