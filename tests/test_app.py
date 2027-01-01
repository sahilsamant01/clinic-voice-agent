import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from clinic_voice.app import app
from clinic_voice.config import Settings


@pytest.fixture
def fake_keys(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test-value")
    monkeypatch.setenv("GROQ_API_KEY", "gq-test-value")


def test_health_returns_ok_and_nothing_else(fake_keys):
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_key_fails_at_startup(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gq-test-value")
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)  # ignore the real .env for this test
    assert "deepgram_api_key" in str(exc.value)


def test_keys_are_masked_when_printed(fake_keys):
    settings = Settings(_env_file=None)
    assert "dg-test-value" not in repr(settings)
    assert "dg-test-value" not in str(settings)
    assert settings.deepgram_api_key.get_secret_value() == "dg-test-value"


def test_empty_key_fails_at_startup(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "gq-test-value")
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)
    assert "deepgram_api_key" in str(exc.value)


def test_demo_bookings_can_be_turned_off(fake_keys, tmp_path, monkeypatch):
    # D-046 step 4: the scripted eval starts with an empty calendar;
    # every other start keeps the demo bookings.
    from clinic_voice.appointments import Appointments
    from clinic_voice.config import get_settings
    monkeypatch.setenv("LATENCY_LOG_PATH", str(tmp_path / "l.jsonl"))
    for flag, seeded in (("false", False), (None, True)):
        db = tmp_path / f"{flag}.db"
        monkeypatch.setenv("BOOKINGS_PATH", str(db))
        if flag:
            monkeypatch.setenv("DEMO_BOOKINGS", flag)
        else:
            monkeypatch.delenv("DEMO_BOOKINGS", raising=False)
        get_settings.cache_clear()
        with TestClient(app):
            pass
        count = Appointments(db)._db.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
        assert (count > 0) == seeded, (flag, count)
    get_settings.cache_clear()


def test_a_test_cannot_open_the_real_bookings_folder(tmp_path):
    # D-047: the alarm fires before connecting, so nothing is created there.
    import sqlite3
    from pathlib import Path
    data = Path(__file__).resolve().parents[1] / "data"
    with pytest.raises(RuntimeError, match="real bookings folder"):
        sqlite3.connect(data / "never.db")
    with pytest.raises(RuntimeError, match="real bookings folder"):
        sqlite3.connect("data/never.db")   # a relative path, as the app's default is
    assert not (data / "never.db").exists()
    sqlite3.connect(tmp_path / "fine.db").close()   # anywhere else is fine
    sqlite3.connect(":memory:").close()


def test_each_test_gets_its_own_files(fake_keys, tmp_path):
    # D-047: the app's settings point into this test's temp folder.
    from clinic_voice.config import get_settings
    s = get_settings()
    assert s.bookings_path == tmp_path / "bookings.db"
    assert s.latency_log_path == tmp_path / "latency.jsonl"


def test_the_finished_wait_must_outlast_the_early_text_request(fake_keys):
    # D-054: the words are asked for at early_finalize_ms; a shorter wait
    # would end every turn before they could count.
    with pytest.raises(ValidationError, match="turn_done_ms"):
        Settings(_env_file=None, turn_done_ms=100, early_finalize_ms=100)
    s = Settings(_env_file=None, turn_done_ms=101, early_finalize_ms=100)
    assert (s.turn_done_ms, s.turn_more_ms, s.turn_spell_ms) == (101, 900, 500)
    assert Settings(_env_file=None).turn_done_ms == 350


def test_the_spelling_wait_is_its_own_setting(fake_keys, monkeypatch):
    # D-055: set on its own, it changes nothing else.
    monkeypatch.setenv("TURN_SPELL_MS", "700")
    s = Settings(_env_file=None)
    assert (s.turn_spell_ms, s.turn_more_ms, s.turn_done_ms, s.turn_silence_ms) == (700, 900, 350, 500)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, turn_spell_ms=0)
