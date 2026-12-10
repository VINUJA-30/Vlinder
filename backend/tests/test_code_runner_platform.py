import pytest

import code_runner
import coding
from helpers import register


def test_sandbox_fails_closed_without_isolation_primitives(monkeypatch):
    monkeypatch.setattr(code_runner, 'resource', None)

    def unexpected_execution(*_args, **_kwargs):
        raise AssertionError('unsupported platforms must not launch code')

    monkeypatch.setattr(code_runner, '_execute', unexpected_execution)
    monkeypatch.setattr(code_runner.tempfile, 'mkdtemp', unexpected_execution)

    with pytest.raises(code_runner.SandboxUnavailable, match='run the backend on Linux'):
        code_runner.Sandbox('python', 'print("must not execute")')

    assert not any(item['available'] for item in code_runner.language_availability().values())


def test_coding_api_reports_503_when_secure_execution_is_unavailable(
        client, monkeypatch):
    headers = register(client, email='unsupported-sandbox@example.com')
    monkeypatch.setattr(code_runner, 'resource', None)

    response = client.post('/api/rounds/coding/run', headers=headers, json={
        'problem_key': coding.PROBLEMS[0]['key'],
        'language': 'python',
        'code': 'print(1)',
    })

    assert response.status_code == 503
    assert 'run the backend on Linux' in response.get_json()['error']
