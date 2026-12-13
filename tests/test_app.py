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
