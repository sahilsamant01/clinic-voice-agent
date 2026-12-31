"""Shared test setup (D-047): tests never touch the real bookings.

data/ holds real callers' names and phone numbers (git-ignored for that
reason). Every test gets its own bookings file and latency log in its temp
folder, and opening a SQLite file under data/ fails the test at once.
"""
import sqlite3
from pathlib import Path

import pytest

DATA = (Path(__file__).resolve().parents[1] / "data").resolve()
_connect = sqlite3.connect


def _in_data(path) -> bool:
    if not isinstance(path, (str, Path)) or str(path) in ("", ":memory:") or str(path).startswith("file:"):
        return False
    return Path(path).resolve().is_relative_to(DATA)


def _guarded_connect(path, *args, **kwargs):
    if _in_data(path):
        # Checked before connecting, so nothing is created or changed there.
        raise RuntimeError(f"a test opened the real bookings folder: {path} (D-047)")
    return _connect(path, *args, **kwargs)


sqlite3.connect = _guarded_connect


@pytest.fixture(autouse=True)
def _own_files(tmp_path, monkeypatch):
    """This test's own bookings and latency log. A test that sets these
    itself still wins: its setenv runs after this one."""
    from clinic_voice.config import get_settings
    monkeypatch.setenv("BOOKINGS_PATH", str(tmp_path / "bookings.db"))
    monkeypatch.setenv("LATENCY_LOG_PATH", str(tmp_path / "latency.jsonl"))
    get_settings.cache_clear()   # never another test's paths
    yield
    get_settings.cache_clear()
