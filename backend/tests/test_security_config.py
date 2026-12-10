import pytest

from app import _allowed_origin_from_environment, _jwt_secret_from_environment, app


@pytest.mark.parametrize('value', [
    '',
    'short-secret',
    'default-dev-key',
    'change-me-to-a-long-random-string',
    'replace-with-a-random-secret-that-is-long-enough',
])
def test_jwt_configuration_rejects_missing_or_placeholder_secrets(monkeypatch, value):
    monkeypatch.setenv('JWT_SECRET_KEY', value)
    with pytest.raises(RuntimeError, match='unique random value'):
        _jwt_secret_from_environment()


def test_jwt_configuration_accepts_a_long_secret(monkeypatch):
    secret = 'a' * 40
    monkeypatch.setenv('JWT_SECRET_KEY', secret)
    assert _jwt_secret_from_environment() == secret


def test_cors_defaults_to_local_frontend_and_app_uses_test_secret(monkeypatch):
    monkeypatch.delenv('ALLOWED_ORIGIN', raising=False)
    assert _allowed_origin_from_environment() == 'http://localhost:5173'
    assert app.config['JWT_SECRET_KEY'] == 'pytest-only-jwt-secret-key-0123456789abcdef'


def test_cors_respects_explicit_frontend_origin(monkeypatch):
    monkeypatch.setenv('ALLOWED_ORIGIN', 'https://career-connect.example')
    assert _allowed_origin_from_environment() == 'https://career-connect.example'
