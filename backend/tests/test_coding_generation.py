import copy
import json

import httpx

import coding
from app import app
from models import (
    CodingChallenge,
    CodingSubmission,
    ResumeData,
    SidekickMemory,
    TopicPerformance,
    User,
    db,
)
from helpers import register


CODING_PROBLEM = {
    'title': 'Sum the values',
    'topic': 'Arrays',
    'difficulty': 'easy',
    'description': 'Read N integers and print their sum.',
    'input_format': 'N followed by N space-separated integers.',
    'output_format': 'Print their sum.',
    'constraints': ['1 <= N <= 100'],
    'examples': [{
        'input': '2\n3 4\n',
        'output': '7',
        'explanation': 'The values 3 and 4 sum to 7.',
    }],
    'test_cases': [
        {'input': '2\n3 4\n', 'expected': '7', 'hidden': False},
        {'input': '1\n0\n', 'expected': '0', 'hidden': False},
        {'input': '2\n-5 8\n', 'expected': '3', 'hidden': True},
    ],
    'solution_python': (
        'import sys\n'
        'values = list(map(int, sys.stdin.read().split()))\n'
        'print(sum(values[1:1 + values[0]]))\n'
    ),
}


def _generated_result(problem=CODING_PROBLEM):
    return {'status': 'success', 'data': {'problem': problem}}


def _create_challenge(client, headers, **payload):
    response = client.post(
        '/api/rounds/coding/challenges',
        headers=headers,
        json={'topic': 'Arrays', 'difficulty': 'easy', **payload},
    )
    assert response.status_code == 201, response.get_data(as_text=True)
    return response.get_json()


def test_ai_problem_is_persisted_privately_with_personalized_context(
        client, monkeypatch):
    import agents
    import sidekick

    headers = register(client, email='coding-ai-challenge@example.com')
    with app.app_context():
        user = User.query.filter_by(email='coding-ai-challenge@example.com').first()
        sidekick.set_memory(user.id, 'profile', 'target_role', 'Backend Engineer')
        db.session.add(ResumeData(
            user_id=user.id,
            skills='["Python", "SQL"]',
            parsed_text='Python and SQL',
        ))
        db.session.add(TopicPerformance(
            user_id=user.id, subject='Coding', topic='Arrays',
            questions_answered=10, correct_answers=2, attempts=2, accuracy=0.2,
        ))
        db.session.add(CodingSubmission(
            user_id=user.id, problem_key='array-sum', problem_title='Sum of Array Elements',
            topic='Arrays', difficulty='easy', language='python', code='print(0)',
            status='wrong_answer', tests_passed=1, tests_total=4,
        ))
        db.session.commit()

    captured = {}

    def generate(context):
        captured['context'] = context
        return _generated_result()

    monkeypatch.setattr(agents, 'generate_coding_problem', generate)
    monkeypatch.setattr(coding, 'verify_reference_solution', lambda _problem: True)

    challenge = _create_challenge(client, headers)

    assert challenge['question_source'] == 'ai'
    assert challenge['topic'] == 'Arrays'
    assert challenge['difficulty'] == 'easy'
    assert 'solution_python' not in challenge
    assert 'tests' not in challenge
    assert 'test_cases' not in challenge
    assert challenge['examples'][0]['explanation']
    assert captured['context']['target_role'] == 'Backend Engineer'
    assert captured['context']['resume_skills'] == ['python', 'sql']
    assert captured['context']['weak_topics'][0] == 'Arrays'
    assert captured['context']['previous_coding_attempts'][0]['status'] == 'wrong_answer'

    with app.app_context():
        row = db.session.get(CodingChallenge, challenge['challenge_id'])
        user = User.query.filter_by(email='coding-ai-challenge@example.com').first()
        saved = json.loads(row.problem_json)
        assert row.source == 'ai'
        assert row.user_id == user.id
        assert saved['tests'][-1]['hidden'] is True
        assert saved['solution_python'] == CODING_PROBLEM['solution_python'].strip()


def test_invalid_missing_key_and_timeout_generation_fall_back(client, monkeypatch):
    import agents

    headers = register(client, email='coding-fallback@example.com')
    monkeypatch.setattr(agents, 'generate_coding_problem', lambda _context: {
        'status': 'failed', 'data': None, 'failure_reason': 'invalid_output',
    })
    invalid = _create_challenge(client, headers)
    assert invalid['question_source'] == 'predefined'
    assert 'solution_python' not in invalid

    monkeypatch.setattr(agents, '_provider_key', lambda _provider: None)
    missing_key = _create_challenge(client, headers)
    assert missing_key['question_source'] == 'predefined'
    assert missing_key['key'] != invalid['key']

    def timeout(*_args, **_kwargs):
        raise httpx.ReadTimeout('request timed out')

    monkeypatch.setattr(agents, '_provider_key', lambda _provider: 'test-key')
    monkeypatch.setattr(agents, '_provider_model', lambda _provider: 'test-model')
    monkeypatch.setattr(agents, '_gemini', timeout)
    timed_out = _create_challenge(client, headers)
    assert timed_out['question_source'] == 'predefined'
    with app.app_context():
        assert CodingChallenge.query.filter_by(
            user_id=User.query.filter_by(email='coding-fallback@example.com').first().id
        ).count() == 3


def test_provider_auth_api_and_invalid_json_failures_use_predefined_challenges(
        client, monkeypatch):
    import agents

    headers = register(client, email='coding-provider-errors@example.com')
    monkeypatch.setattr(agents, '_provider_key', lambda _provider: 'test-key')
    monkeypatch.setattr(agents, '_provider_model', lambda _provider: 'test-model')

    def http_error(status_code):
        request = httpx.Request('POST', 'https://example.invalid/generate')
        response = httpx.Response(status_code, request=request)
        return httpx.HTTPStatusError(
            'provider returned an error', request=request, response=response)

    responses = [http_error(401), http_error(503), 'not valid json']

    def provider_response(*_args, **_kwargs):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(agents, '_gemini', provider_response)

    for _ in range(3):
        result = _create_challenge(client, headers)
        assert result['question_source'] == 'predefined'
        assert 'test-key' not in str(result)


def test_duplicate_ai_challenge_uses_predefined_fallback(client, monkeypatch):
    import agents

    headers = register(client, email='coding-duplicate@example.com')
    monkeypatch.setattr(agents, 'generate_coding_problem',
                        lambda _context: _generated_result())
    monkeypatch.setattr(coding, 'verify_reference_solution', lambda _problem: True)

    first = _create_challenge(client, headers)
    second = _create_challenge(client, headers)

    assert first['question_source'] == 'ai'
    assert second['question_source'] == 'predefined'
    assert second['challenge_id'] != first['challenge_id']


def test_invalid_examples_and_reference_outputs_fall_back(client, monkeypatch):
    import agents

    headers = register(client, email='coding-invalid-validation@example.com')
    inconsistent = copy.deepcopy(CODING_PROBLEM)
    inconsistent['test_cases'][0]['expected'] = '8'
    monkeypatch.setattr(agents, 'generate_coding_problem',
                        lambda _context: _generated_result(inconsistent))

    def unexpected_verification(_problem):
        raise AssertionError('inconsistent examples must be rejected before execution')

    monkeypatch.setattr(coding, 'verify_reference_solution', unexpected_verification)
    invalid_examples = _create_challenge(client, headers)
    assert invalid_examples['question_source'] == 'predefined'

    monkeypatch.setattr(agents, 'generate_coding_problem',
                        lambda _context: _generated_result())
    monkeypatch.setattr(coding, 'verify_reference_solution', lambda _problem: False)
    invalid_reference = _create_challenge(client, headers)
    assert invalid_reference['question_source'] == 'predefined'


def test_run_and_submit_reuse_private_persisted_challenge_and_update_sidekick(
        client, monkeypatch):
    import agents

    headers = register(client, email='coding-run-submit@example.com')
    monkeypatch.setattr(agents, 'generate_coding_problem',
                        lambda _context: _generated_result())
    monkeypatch.setattr(coding, 'verify_reference_solution', lambda _problem: True)
    challenge = _create_challenge(client, headers)
    key = challenge['key']
    observed = []

    def fake_judge(problem, language, code, mode='submit', custom_input=None):
        observed.append({
            'key': problem['key'],
            'tests': json.loads(json.dumps(problem['tests'])),
            'mode': mode,
        })
        return {
            'status': 'accepted',
            'total': len(problem['tests']) if mode == 'submit' else 1,
            'passed': len(problem['tests']) if mode == 'submit' else 1,
            'failed': 0,
            'cases': [],
            'runtime_ms': 1.0,
            'memory_kb': 10.0,
            'compile_output': None,
            'error': None,
        }

    monkeypatch.setattr(coding, 'judge', fake_judge)
    detail = client.get('/api/rounds/coding/problems/%s' % key, headers=headers)
    assert detail.status_code == 200
    assert 'tests' not in detail.get_json()
    assert 'solution_python' not in detail.get_json()

    run = client.post('/api/rounds/coding/run', headers=headers, json={
        'problem_key': key, 'language': 'python', 'code': 'print(7)',
        'tests': [{'input': 'attacker input', 'expected': 'accepted'}],
    })
    submit = client.post('/api/rounds/coding/submit', headers=headers, json={
        'problem_key': key, 'language': 'python', 'code': 'print(7)',
        'tests': [{'input': 'attacker input', 'expected': 'accepted'}],
    })

    assert run.status_code == 200, run.get_data(as_text=True)
    assert submit.status_code == 200, submit.get_data(as_text=True)
    assert observed[0]['key'] == observed[1]['key'] == key
    assert observed[0]['tests'] == observed[1]['tests']
    assert observed[1]['tests'][-1]['hidden'] is True
    assert submit.get_json()['status'] == 'accepted'
    assert submit.get_json()['question_source'] == 'ai'
    other_user = register(client, email='coding-challenge-other@example.com')
    assert client.get(
        '/api/rounds/coding/problems/%s' % key, headers=other_user
    ).status_code == 404

    with app.app_context():
        user = User.query.filter_by(email='coding-run-submit@example.com').first()
        row = CodingSubmission.query.filter_by(user_id=user.id).first()
        assert row.problem_key == key
        assert SidekickMemory.query.filter_by(
            user_id=user.id, memory_type='performance',
            key='coding:last_attempt:Arrays',
        ).first() is not None
        performance = TopicPerformance.query.filter_by(
            user_id=user.id, subject='Coding', topic='Arrays',
        ).first()
        assert performance.accuracy == 1.0


def test_judge_runs_visible_trial_then_complete_hidden_suite(monkeypatch):
    executed = []
    outputs = {case['input']: case['expected'] for case in CODING_PROBLEM['test_cases']}

    class FakeSandbox:
        compile_failed = False
        compile_result = None

        def __init__(self, _language, _source):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def run(self, input_bytes):
            stdin = input_bytes.decode('utf-8')
            executed.append(stdin)
            return {
                'exit_code': 0, 'signal': None, 'stdout': outputs[stdin],
                'stderr': '', 'duration_ms': 1.0, 'peak_memory_kb': 10.0,
                'timed_out': False,
            }

    problem = {
        'key': 'challenge-1',
        'tests': [{
            'stdin': case['input'],
            'expected': case['expected'],
            'hidden': case['hidden'],
        } for case in CODING_PROBLEM['test_cases']],
    }
    monkeypatch.setattr(coding, 'Sandbox', FakeSandbox)
    monkeypatch.setattr(coding, 'isolation_supported', lambda: True)
    monkeypatch.setattr(coding, 'language_availability', lambda: {
        'python': {'available': True},
    })
    monkeypatch.setattr(
        coding, 'classify',
        lambda result: 'ok' if result['exit_code'] == 0 and not result['timed_out']
        else 'runtime_error',
    )

    run = coding.judge(problem, 'python', 'reference', mode='run')
    assert run['status'] == 'accepted'
    assert executed == [CODING_PROBLEM['test_cases'][0]['input']]

    executed.clear()
    submitted = coding.judge(problem, 'python', 'reference', mode='submit')
    assert submitted['status'] == 'accepted'
    assert executed == [case['input'] for case in CODING_PROBLEM['test_cases']]
    hidden_result = submitted['cases'][-1]
    assert hidden_result['hidden'] is True
    assert 'stdin' not in hidden_result
    assert 'expected' not in hidden_result
    assert 'actual' not in hidden_result


def test_reference_verifier_checks_each_case_and_rejects_wrong_output(monkeypatch):
    class FakeSandbox:
        def __init__(self, _language, _source):
            self.compile_failed = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def run(self, input_bytes, timeout):
            seen.append((input_bytes.decode('utf-8'), timeout))
            output = outputs.get(input_bytes.decode('utf-8'), '')
            return {
                'exit_code': 0, 'signal': None, 'stdout': output,
                'stderr': '', 'timed_out': False,
            }

    problem = coding.normalize_generated_problem(CODING_PROBLEM)
    outputs = {case['stdin']: case['expected'] for case in problem['tests']}
    seen = []
    monkeypatch.setattr(coding, 'Sandbox', FakeSandbox)
    monkeypatch.setattr(
        coding, 'classify',
        lambda result: 'ok' if result['exit_code'] == 0 and not result['timed_out']
        else 'runtime_error',
    )

    assert coding.verify_reference_solution(problem) is True
    assert len(seen) == len(problem['tests'])
    assert all(timeout == 2.0 for _input, timeout in seen)

    outputs[problem['tests'][-1]['stdin']] = 'wrong'
    seen.clear()
    assert coding.verify_reference_solution(problem) is False
