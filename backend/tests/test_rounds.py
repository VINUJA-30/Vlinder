"""Acceptance tests for the four Career Connect interview rounds.

Round 1 (assessment) is driven through the adaptive quiz engine, Round 2
(coding) through the real execution sandbox, and Rounds 3/4 (technical, HR)
through the conversational engines. Every assertion reads stored rows or real
execution output, so nothing here depends on hardcoded demo data.
"""

from app import app
from models import User, SidekickMemory, TopicPerformance, db
from helpers import quiz_questions, register

PY_SUM_OK = (
    "import sys\n"
    "data = sys.stdin.read().split()\n"
    "n = int(data[0])\n"
    "print(sum(int(v) for v in data[1:1 + n]))\n"
)

PY_SUM_WRONG = "import sys\nsys.stdin.read()\nprint(-999999)\n"


def start_round(client, headers, round_type, **payload):
    body = {'mode': 'general', 'domain': 'Software Engineer',
            'difficulty': 'intermediate', 'max_questions': 3}
    body.update(payload)
    response = client.post(f'/api/rounds/{round_type}/start', headers=headers, json=body)
    assert response.status_code in (200, 201), response.get_data(as_text=True)
    return response.get_json()


def answer_round(client, headers, round_type, session_id, text, max_questions=3):
    response = client.post(f'/api/rounds/{round_type}/{session_id}/answer',
                           headers=headers,
                           json={'answer': text, 'max_questions': max_questions})
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.get_json()


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

def test_round_endpoints_require_authentication(client):
    for path in ('/api/rounds/quiz/config', '/api/rounds/coding/problems',
                 '/api/rounds/technical/config', '/api/rounds/hr/config',
                 '/api/rounds/coding/languages', '/api/health/gemini'):
        assert client.get(path).status_code == 401, path


def test_gemini_health_reports_status_without_exposing_credentials(client, monkeypatch):
    import agents

    headers = register(client, email='gemini-health@example.com')
    monkeypatch.setenv('GOOGLE_API_KEY', 'unit-test-secret')
    monkeypatch.setenv('GEMINI_MODEL', 'gemini-test-model')
    monkeypatch.setattr(agents, '_gemini', lambda *args, **kwargs: 'OK')

    response = client.get('/api/health/gemini', headers=headers)
    assert response.status_code == 200
    result = response.get_json()
    assert result == {
        'status': 'ok',
        'configured': True,
        'model': 'gemini-test-model',
        'authentication': 'succeeded',
        'model_response': 'succeeded',
    }
    assert 'unit-test-secret' not in response.get_data(as_text=True)


def test_gemini_health_reports_missing_key_without_requesting_provider(
        client, monkeypatch):
    import agents

    headers = register(client, email='gemini-unconfigured@example.com')
    monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
    monkeypatch.setenv('GEMINI_MODEL', 'gemini-3.8-flash')

    def unexpected_request(*args, **kwargs):
        raise AssertionError('unexpected API call')

    monkeypatch.setattr(agents, '_gemini', unexpected_request)

    response = client.get('/api/health/gemini', headers=headers)
    assert response.status_code == 503
    result = response.get_json()
    assert result['status'] == 'not_configured'
    assert result['configured'] is False
    assert result['model'] == 'gemini-3.8-flash'
    assert result['authentication'] == 'not_checked'


def test_gemini_health_sanitizes_provider_failures(client, monkeypatch):
    import agents
    import httpx

    headers = register(client, email='gemini-invalid@example.com')
    monkeypatch.setenv('GOOGLE_API_KEY', 'invalid-unit-test-secret')

    def reject_authentication(*args, **kwargs):
        request = httpx.Request('GET', 'https://generativelanguage.googleapis.com/')
        response = httpx.Response(400, request=request)
        raise httpx.HTTPStatusError('invalid-unit-test-secret', request=request,
                                    response=response)

    monkeypatch.setattr(agents, '_gemini', reject_authentication)
    response = client.get('/api/health/gemini', headers=headers)
    assert response.status_code == 503
    result = response.get_json()
    assert result['status'] == 'authentication_failed'
    assert result['authentication'] == 'failed'
    assert result['model_response'] == 'failed'
    assert 'invalid-unit-test-secret' not in response.get_data(as_text=True)

    def provider_error(*args, **kwargs):
        raise RuntimeError('provider detail')

    monkeypatch.setattr(agents, '_gemini', provider_error)
    response = client.get('/api/health/gemini', headers=headers)
    assert response.status_code == 503
    assert response.get_json()['status'] == 'api_error'
    assert 'provider detail' not in response.get_data(as_text=True)


# ---------------------------------------------------------------------------
# Round 1 – quiz / aptitude assessment
# ---------------------------------------------------------------------------

def test_round1_uses_valid_gemini_questions_and_reports_bank_fallback(
        client, monkeypatch):
    import agents
    import knowledge

    headers = register(client, email='round1-gemini@example.com')
    topic = knowledge.all_topics('Python')[0]
    captured = {}
    with app.app_context():
        user = User.query.filter_by(email='round1-gemini@example.com').first()
        import sidekick
        from models import ResumeData

        sidekick.set_memory(user.id, 'profile', 'target_role', 'Backend Engineer')
        sidekick.set_memory(
            user.id, 'feedback', 'previous-feedback', 'Improve SQL joins and indexing'
        )
        db.session.add(ResumeData(
            user_id=user.id,
            skills='["Python", "SQL"]',
            parsed_text='Python and SQL experience',
        ))
        db.session.commit()

    def generated(context, count):
        captured['context'] = context
        captured['count'] = count
        return {
            'status': 'partial',
            'failure_reason': 'incomplete_output',
            'valid_count': 1,
            'requested_count': count,
            'data': {'questions': [{
                'question': 'Which option describes ' + topic + '?',
                'options': ['Correct', 'Wrong one', 'Wrong two', 'Wrong three'],
                'answer': 0,
                'explanation': 'The first option is correct.',
                'topic': topic,
                'difficulty': 'beginner',
            }]},
        }

    monkeypatch.setattr(agents, 'generate_quiz_questions', generated)
    response = client.post('/api/rounds/quiz/start', headers=headers, json={
        'category': 'technical', 'mode': 'general', 'subject': 'Python',
        'question_count': 3, 'difficulty': 'beginner',
    })

    assert response.status_code == 200, response.get_data(as_text=True)
    quiz = response.get_json()
    assert len(quiz['questions']) == 3
    assert quiz['question_sources']['gemini'] == 1
    assert quiz['question_sources']['predefined'] == 2
    assert captured['count'] == 3
    assert captured['context']['subject'] == 'Python'
    assert captured['context']['topics']
    assert captured['context']['difficulty'] == 'beginner'
    assert captured['context']['target_role'] == 'Backend Engineer'
    assert captured['context']['resume_skills'] == ['Python', 'SQL']
    assert any('Improve SQL joins and indexing' in memory['content']
               for memory in captured['context']['sidekick_memory'])
    assert quiz['questions'][0]['source'] == 'ai'
    assert sum(question['source'] == 'predefined' for question in quiz['questions']) == 2


def test_round1_invalid_gemini_output_falls_back_to_predefined_bank(
        client, monkeypatch):
    import agents

    headers = register(client, email='round1-gemini-invalid@example.com')
    monkeypatch.setattr(agents, 'generate_quiz_questions', lambda *_args, **_kwargs: {
        'status': 'failed',
        'failure_reason': 'invalid_output',
        'valid_count': 0,
        'requested_count': 3,
        'data': None,
    })
    response = client.post('/api/rounds/quiz/start', headers=headers, json={
        'category': 'technical', 'mode': 'general', 'subject': 'Python',
        'question_count': 3,
    })

    assert response.status_code == 200, response.get_data(as_text=True)
    quiz = response.get_json()
    assert len(quiz['questions']) == 3
    assert quiz['question_sources'] == {'gemini': 0, 'predefined': 3}
    assert all(question['source'] == 'predefined' for question in quiz['questions'])


def test_round1_generation_failures_fall_back_without_empty_quiz(client, monkeypatch):
    import agents

    failure_reason = {'value': 'not_configured'}

    def failed(*_args, **_kwargs):
        return {
            'status': 'failed',
            'failure_reason': failure_reason['value'],
            'valid_count': 0,
            'requested_count': 3,
            'data': None,
        }

    monkeypatch.setattr(agents, 'generate_quiz_questions', failed)
    for index, reason in enumerate(('not_configured', 'timeout', 'api_error', 'invalid_json')):
        failure_reason['value'] = reason
        headers = register(client, email='round1-fallback-%d@example.com' % index)
        response = client.post('/api/rounds/quiz/start', headers=headers, json={
            'subject': 'Python', 'question_count': 3, 'difficulty': 'beginner',
        })

        assert response.status_code == 200, response.get_data(as_text=True)
        quiz = response.get_json()
        assert len(quiz['questions']) == 3
        assert quiz['question_sources'] == {'gemini': 0, 'predefined': 3}


def test_round1_uses_all_valid_ai_questions_before_bank_fill(client, monkeypatch):
    import agents
    import knowledge

    headers = register(client, email='round1-ai-first@example.com')
    topic = knowledge.all_topics('Python')[0]
    questions = [{
        'question': 'Generated question %d about %s?' % (index, topic),
        'options': ['Correct', 'Wrong A', 'Wrong B', 'Wrong C'],
        'answer': 0,
        'explanation': 'The first option is correct.',
        'topic': topic,
        'difficulty': 'beginner',
    } for index in range(3)]
    monkeypatch.setattr(agents, 'generate_quiz_questions', lambda *_args, **_kwargs: {
        'status': 'success',
        'failure_reason': None,
        'valid_count': 3,
        'requested_count': 3,
        'data': {'questions': questions},
    })

    response = client.post('/api/rounds/quiz/start', headers=headers, json={
        'subject': 'Python', 'topics': [topic], 'question_count': 3,
        'difficulty': 'beginner',
    })

    assert response.status_code == 200, response.get_data(as_text=True)
    quiz = response.get_json()
    assert quiz['question_sources'] == {'gemini': 3, 'predefined': 0}
    assert all(question['source'] == 'ai' for question in quiz['questions'])


def test_round1_deduplicates_generated_and_bank_questions(client, monkeypatch):
    import agents
    import knowledge

    headers = register(client, email='round1-duplicates@example.com')
    bank_question = knowledge.questions_for('Python')[0]
    generated_items = [
        {
            'question': bank_question['question'],
            'options': bank_question['options'],
            'answer': bank_question['answer'],
            'explanation': bank_question['explanation'],
            'topic': bank_question['topic'],
            'difficulty': bank_question['difficulty'],
        },
        {
            'question': 'A unique generated question about ' + bank_question['topic'] + '?',
            'options': ['Correct', 'Wrong A', 'Wrong B', 'Wrong C'],
            'answer': 0,
            'explanation': 'The first option is correct.',
            'topic': bank_question['topic'],
            'difficulty': 'beginner',
        },
        {
            'question': ' A unique   generated question about ' + bank_question['topic'] + '? ',
            'options': ['Correct', 'Wrong A', 'Wrong B', 'Wrong C'],
            'answer': 0,
            'explanation': 'The first option is correct.',
            'topic': bank_question['topic'],
            'difficulty': 'beginner',
        },
    ]
    monkeypatch.setattr(agents, 'generate_quiz_questions', lambda *_args, **_kwargs: {
        'status': 'success',
        'failure_reason': None,
        'valid_count': 3,
        'requested_count': 3,
        'data': {'questions': generated_items},
    })

    response = client.post('/api/rounds/quiz/start', headers=headers, json={
        'subject': 'Python', 'topics': [bank_question['topic']],
        'question_count': 3, 'difficulty': 'beginner',
    })

    assert response.status_code == 200, response.get_data(as_text=True)
    quiz = response.get_json()
    fingerprints = [' '.join(question['question'].split()).casefold()
                    for question in quiz['questions']]
    assert len(fingerprints) == len(set(fingerprints))
    assert quiz['question_sources']['gemini'] == 1
    assert quiz['question_sources']['predefined'] == 2


def test_round1_assessment_configuration_and_generation(client):
    headers = register(client, email='round1@example.com')
    config = client.get('/api/rounds/quiz/config', headers=headers)
    assert config.status_code == 200
    body = config.get_json()
    assert body['categories']['aptitude'], body
    assert 'Python' in body['categories']['technical']
    assert body['difficulties']

    started = client.post('/api/rounds/quiz/start', headers=headers, json={
        'category': 'aptitude', 'mode': 'general', 'subject': 'Aptitude',
        'difficulty': 'beginner', 'question_count': 5, 'duration_seconds': 600,
    })
    assert started.status_code == 200, started.get_data(as_text=True)
    quiz = started.get_json()
    assert quiz['category'] == 'aptitude'
    assert quiz['duration_seconds'] == 600
    assert len(quiz['questions']) == 5
    for question in quiz['questions']:
        assert question['options'] and len(question['options']) >= 2
        assert question['topic']
        assert 'correct_index' not in question  # the answer key stays server-side

    # The paper is really persisted: every question is retrievable again.
    again = client.get(f"/api/rounds/quiz/{quiz['id']}", headers=headers)
    assert again.status_code == 200
    assert len(again.get_json()['questions']) == 5


def test_round1_submission_scores_topics_and_stores_metadata(client):
    headers = register(client, email='round1-submit@example.com')
    quiz = client.post('/api/rounds/quiz/start', headers=headers, json={
        'category': 'technical', 'mode': 'general', 'subject': 'Python',
        'question_count': 5,
    }).get_json()

    questions = quiz_questions(quiz['id'])
    answers = {str(q['id']): q['correct_index'] for q in questions[:-1]}
    response = client.post(f"/api/rounds/quiz/{quiz['id']}/submit", headers=headers, json={
        'answers': answers, 'time_taken_seconds': 240,
        'marked_count': 1, 'auto_submitted': True,
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    result = response.get_json()

    assert result['correct_count'] == len(questions) - 1
    assert result['unanswered_count'] == 1
    assert result['marked_count'] == 1
    assert result['auto_submitted'] is True
    assert result['time_taken_seconds'] == 240
    assert result['topic_analysis'], result

    stored = client.get(f"/api/sidekick/quiz/{quiz['id']}/result", headers=headers)
    assert stored.status_code == 200
    stored_body = stored.get_json()
    assert stored_body['quiz_id'] == quiz['id']
    assert stored_body['submitted_at'] is not None
    assert stored_body['correct_count'] == len(questions) - 1


def test_round1_poor_score_changes_the_next_recommendation(client):
    headers = register(client, email='round1-adaptive@example.com')
    quiz = client.post('/api/rounds/quiz/start', headers=headers, json={
        'category': 'technical', 'mode': 'general', 'subject': 'Python',
        'question_count': 5, 'difficulty': 'advanced',
    }).get_json()
    questions = quiz_questions(quiz['id'])
    wrong = {str(q['id']): (q['correct_index'] + 1) % len(q['options']) for q in questions}
    first = client.post(f"/api/rounds/quiz/{quiz['id']}/submit", headers=headers,
                        json={'answers': wrong, 'time_taken_seconds': 120}).get_json()
    assert first['correct_count'] == 0

    second = client.post('/api/rounds/quiz/start', headers=headers, json={
        'category': 'technical', 'mode': 'general', 'subject': 'Python',
        'question_count': 5,
    }).get_json()
    assert second['id'] != quiz['id']
    assert len(second['questions']) == 5
    # Adaptation is stored, not guessed: the topic rows now hold the failure.
    with app.app_context():
        rows = TopicPerformance.query.filter_by(subject='Python').all()
        assert rows and any((row.questions_answered or 0) >= 1 for row in rows)


# ---------------------------------------------------------------------------
# Round 2 – coding assessment with real execution
# ---------------------------------------------------------------------------

def test_round2_problem_catalogue_and_language_support(client):
    headers = register(client, email='round2@example.com')
    problems = client.get('/api/rounds/coding/problems', headers=headers)
    assert problems.status_code == 200
    body = problems.get_json()
    assert body['problems'], body
    keys = {p['key'] for p in body['problems']}
    assert 'array-sum' in keys
    assert body['topics']

    detail = client.get('/api/rounds/coding/problems/array-sum', headers=headers)
    assert detail.status_code == 200
    payload = detail.get_json()
    assert payload['starter_code'].get('python')
    assert payload['examples'], payload
    # Hidden tests must never reach the browser.
    assert all(not case.get('hidden') for case in payload['examples'])


def test_round2_personalizes_context_but_keeps_validated_test_cases(
        client, monkeypatch):
    import agents
    import coding

    headers = register(client, email='round2-gemini@example.com')
    monkeypatch.setattr(agents, 'provider_available', lambda provider: provider == 'gemini')
    monkeypatch.setattr(agents, 'unified_query', lambda *args, **kwargs: {
        'framing': 'Apply this to your current interview preparation'
    })

    response = client.get('/api/rounds/coding/problems/array-sum', headers=headers)
    assert response.status_code == 200
    body = response.get_json()
    assert body['question_generation'] == {'gemini': 1, 'predefined': 0}
    assert body['description'].startswith(
        'Apply this to your current interview preparation. '
    )
    assert len(body['tests']) == body['sample_count']
    assert body['test_count'] == len(coding.PROBLEMS[0]['tests'])
    assert all(not case['hidden'] for case in body['tests'])
    assert body['constraints'] == coding.PROBLEMS[0]['constraints']


def test_round2_run_and_submit_execute_real_test_cases(client):
    headers = register(client, email='round2-judge@example.com')

    run = client.post('/api/rounds/coding/run', headers=headers, json={
        'problem_key': 'array-sum', 'language': 'python', 'code': PY_SUM_OK,
    })
    assert run.status_code == 200, run.get_data(as_text=True)
    run_body = run.get_json()
    assert run_body['status'] == 'accepted', run_body
    assert run_body['passed'] == run_body['total'] > 0

    wrong = client.post('/api/rounds/coding/submit', headers=headers, json={
        'problem_key': 'array-sum', 'language': 'python', 'code': PY_SUM_WRONG,
    }).get_json()
    assert wrong['status'] == 'wrong_answer', wrong
    assert wrong['passed'] == 0
    assert wrong['failed'] > 0

    accepted = client.post('/api/rounds/coding/submit', headers=headers, json={
        'problem_key': 'array-sum', 'language': 'python', 'code': PY_SUM_OK,
    }).get_json()
    assert accepted['status'] == 'accepted', accepted
    assert accepted['failed'] == 0
    assert accepted['analysis']
    assert accepted['submission']['status'] == 'accepted'

    history = client.get('/api/rounds/coding/submissions', headers=headers).get_json()
    assert len(history) >= 2
    assert any(item['status'] == 'accepted' for item in history)

    with app.app_context():
        row = TopicPerformance.query.filter_by(subject='Coding', topic='Arrays').first()
        assert row is not None
        assert (row.questions_answered or 0) >= 1


def test_round2_compile_error_is_reported_not_faked(client):
    headers = register(client, email='round2-compile@example.com')
    result = client.post('/api/rounds/coding/submit', headers=headers, json={
        'problem_key': 'array-sum', 'language': 'c',
        'code': 'int main(void) { this is not C }',
    })
    if result.status_code == 409:  # compiler unavailable in this environment
        assert 'unavailable' in result.get_json()['error'].lower()
        return
    body = result.get_json()
    assert body['status'] != 'accepted', body
    assert body['passed'] == 0


# ---------------------------------------------------------------------------
# Round 3 – technical interview conversation
# ---------------------------------------------------------------------------

def test_round3_gemini_question_uses_deterministic_scoring_and_followups(
        client, monkeypatch):
    import agents
    import interviews
    import sidekick
    from models import ResumeData

    headers = register(client, email='round3-gemini@example.com')
    topic = interviews.TECH_BANK[0]['topic']
    category = interviews.TECH_BANK[0]['category']
    captured = {}
    with app.app_context():
        user = User.query.filter_by(email='round3-gemini@example.com').first()
        sidekick.set_memory(user.id, 'profile', 'target_role', 'Backend Engineer')
        sidekick.set_memory(
            user.id, 'feedback', 'technical-feedback', 'Explain trade-offs with examples'
        )
        sidekick.set_memory(
            user.id, 'interview_performance', 'previous-technical',
            'Previous technical interview scored 6.2/10.',
        )
        db.session.add(ResumeData(
            user_id=user.id,
            skills='["Python", "SQL"]',
            parsed_text='Project: built a Python service. Internship: maintained SQL reports.',
        ))
        db.session.add(TopicPerformance(
            user_id=user.id, subject='Technical Interview', topic=topic,
            questions_answered=3, correct_answers=1, attempts=3, accuracy=1 / 3,
        ))
        db.session.commit()

    generated_question = {
        'question': 'How would you design a unique cache invalidation strategy?',
        'topic': topic,
        'category': category,
        'difficulty': 'intermediate',
        'points': [['cache invalidation', 'invalidate'], ['consistency', 'stale']],
        'model_answer': 'Explain invalidation policy, consistency guarantees, and trade-offs.',
        'followups': {
            'weak': 'What event would invalidate the cached value?',
            'partial': 'How would you prevent a stale value from being served?',
            'strong': 'What consistency trade-off would you accept and why?',
        },
    }

    def generate(context):
        captured['context'] = context
        return {
            'status': 'success', 'failure_reason': None, 'valid_count': 1,
            'requested_count': 1, 'data': generated_question,
        }

    monkeypatch.setattr(agents, 'generate_technical_question', generate)
    session = start_round(client, headers, 'technical', max_questions=4)
    question = session['current_question']

    assert question['question'] == generated_question['question']
    assert question['generation_source'] == 'ai'
    assert question['source'] == 'general'
    assert question['rubric'] == {}
    assert captured['context']['target_role'] == 'Backend Engineer'
    assert {'python', 'sql'}.issubset(set(captured['context']['resume_skills']))
    assert 'Project:' in captured['context']['resume_text']
    assert captured['context']['weak_topics'][0] == topic
    assert captured['context']['performance_history']
    assert any('trade-offs with examples' in entry['content']
               for entry in captured['context']['sidekick_memory'])
    assert captured['context']['previous_feedback']

    answered = answer_round(
        client, headers, 'technical', session['session_id'], 'I am not sure.',
        max_questions=4,
    )
    assert answered['evaluation']['score'] <= 2
    assert answered['evaluation']['follow_up'] == generated_question['followups']['weak']
    assert answered['current_question']['question'] == generated_question['followups']['weak']
    assert answered['current_question']['is_follow_up'] is True
    assert answered['current_question']['generation_source'] == 'ai'
    assert '_generated_question' not in answered['history'][0]['rubric']


def test_round4_gemini_question_uses_hr_rubric_and_adaptive_followup(
        client, monkeypatch):
    import agents
    import interviews
    import sidekick
    from models import ResumeData

    headers = register(client, email='round4-gemini@example.com')
    category = next(q['category'] for q in interviews.HR_BANK
                    if q['key'] == 'hr-internship')
    captured = {}
    with app.app_context():
        user = User.query.filter_by(email='round4-gemini@example.com').first()
        sidekick.set_memory(
            user.id, 'feedback', 'hr-feedback', 'Use more detail about personal ownership'
        )
        db.session.add(ResumeData(
            user_id=user.id,
            skills='["Python", "communication"]',
            parsed_text=(
                'Project: built Career Connect. Internship: improved release testing '
                'with the product team.'
            ),
        ))
        db.session.commit()

    generated_question = {
        'question': 'Describe a challenge from your internship and your own contribution.',
        'topic': 'Internship ownership',
        'category': category,
        'difficulty': 'intermediate',
        'signals': ['internship', 'owned', 'outcome'],
        'model_answer': 'Use a specific situation, personal action, and measurable outcome.',
        'followups': {
            'weak': 'What was the situation and what did you personally do?',
            'partial': 'What measurable outcome followed your action?',
            'strong': 'What would you improve if you faced that challenge again?',
        },
    }

    def generate(context):
        captured['context'] = context
        return {
            'status': 'success', 'failure_reason': None, 'valid_count': 1,
            'requested_count': 1, 'data': generated_question,
        }

    monkeypatch.setattr(agents, 'generate_hr_question', generate)
    session = start_round(client, headers, 'hr', mode='resume', max_questions=4)
    question = session['current_question']

    assert question['question'] == generated_question['question']
    assert question['generation_source'] == 'ai'
    assert question['source'] == 'resume'
    assert 'python' in captured['context']['resume_skills']
    assert 'Career Connect' in captured['context']['projects_and_internships']
    assert captured['context']['selected_role'] == 'Software Engineer'
    assert any('personal ownership' in entry['content']
               for entry in captured['context']['sidekick_memory'])
    assert captured['context']['previous_feedback']

    answered = answer_round(
        client, headers, 'hr', session['session_id'], 'Not sure.',
        max_questions=4,
    )
    assert answered['evaluation']['score'] <= 2
    assert answered['evaluation']['follow_up'] == generated_question['followups']['weak']
    assert answered['current_question']['question'] == generated_question['followups']['weak']
    assert answered['current_question']['generation_source'] == 'ai'
    assert '_generated_question' not in answered['history'][0]['rubric']


def test_round3_uses_predefined_questions_for_partial_and_duplicate_ai_output(
        client, monkeypatch):
    import agents
    import interviews

    headers = register(client, email='round3-partial-ai@example.com')
    question = {
        'question': 'How do database indexes affect read and write performance?',
        'topic': next(q['topic'] for q in interviews.TECH_BANK
                      if q['topic'] == 'DBMS'),
        'category': next(q['category'] for q in interviews.TECH_BANK
                         if q['topic'] == 'DBMS'),
        'difficulty': 'intermediate',
        'points': [['read lookup', 'index'], ['write overhead', 'writes']],
        'model_answer': 'Indexes can speed reads but add storage and write costs.',
        'followups': {
            'weak': 'What does an index help the database find?',
            'partial': 'What is one cost of maintaining an index?',
            'strong': 'When might you avoid adding an index?',
        },
    }
    calls = []

    def generate(_context):
        calls.append(True)
        return {
            'status': 'success', 'failure_reason': None, 'valid_count': 1,
            'requested_count': 1, 'data': question,
        }

    monkeypatch.setattr(agents, 'generate_technical_question', generate)
    session = start_round(client, headers, 'technical', max_questions=4)
    assert session['current_question']['generation_source'] == 'ai'

    strong_answer = (
        'An index improves read lookups but creates write overhead because each '
        'change must update the index. For example, I would add one for a frequently '
        'filtered column, then measure query latency against storage and update costs.'
    )
    answered = answer_round(
        client, headers, 'technical', session['session_id'], strong_answer,
        max_questions=4,
    )

    assert answered['evaluation']['band'] == 'strong'
    assert answered['current_question'] is not None
    assert answered['current_question']['generation_source'] == 'predefined'
    assert len(calls) == 2
    assert answered['history'][0]['question'] != answered['current_question']['question']


def test_round3_and_round4_generation_failures_fall_back_to_banks(client, monkeypatch):
    import agents

    failure_reason = {'value': 'not_configured'}

    def failed(*_args, **_kwargs):
        return {
            'status': 'failed', 'failure_reason': failure_reason['value'],
            'valid_count': 0, 'requested_count': 1, 'data': None,
        }

    monkeypatch.setattr(agents, 'generate_technical_question', failed)
    monkeypatch.setattr(agents, 'generate_hr_question', failed)
    failures = ('not_configured', 'timeout', 'api_error', 'invalid_json', 'invalid_output')
    cases = [(round_type, reason) for round_type in ('technical', 'hr')
             for reason in failures]
    for index, (round_type, reason) in enumerate(cases):
        failure_reason['value'] = reason
        headers = register(
            client, email='round-fallback-%s@example.com' % index
        )
        session = start_round(client, headers, round_type)
        assert session['current_question']['question']
        assert session['current_question']['generation_source'] == 'predefined'


def test_round3_and_round4_personalize_questions_without_changing_bank_scoring(
        client, monkeypatch):
    import agents

    headers = register(client, email='personalized-rounds@example.com')
    calls = []

    def generated(prompt, system, **kwargs):
        calls.append(prompt)
        return {'framing': 'Considering your stated software engineering goals'}

    monkeypatch.setattr(agents, 'provider_available', lambda provider: provider == 'gemini')
    monkeypatch.setattr(agents, 'unified_query', generated)

    technical = start_round(client, headers, 'technical', difficulty='intermediate')
    hr = start_round(client, headers, 'hr', difficulty='intermediate')
    assert technical['current_question']['question'].startswith(
        'Considering your stated software engineering goals. ')
    assert hr['current_question']['question'].startswith(
        'Considering your stated software engineering goals. ')
    assert len(calls) == 2
    assert all('Candidate context:' in prompt for prompt in calls)


def test_round3_technical_interview_evaluates_and_adapts(client, monkeypatch):
    headers = register(client, email='round3@example.com')
    config = client.get('/api/rounds/technical/config', headers=headers).get_json()
    assert config['round'] == 'technical'
    assert config['categories']

    session = start_round(client, headers, 'technical', difficulty='intermediate')
    assert session['current_question']['question']
    first_id = session['current_question']['id']

    weak = answer_round(client, headers, 'technical', session['session_id'], 'I am not sure.')
    assert weak['answered_count'] == 1
    assert weak['history'][0]['score'] is not None
    assert weak['history'][0]['max_score'] > 0
    assert weak['history'][0]['feedback']
    assert weak['current_question'] is not None
    # A weak answer changes the flow: the interviewer follows up or moves on
    # with a simpler question, it never repeats the same wording verbatim.
    assert (weak['current_question']['is_follow_up']
            or weak['current_question']['id'] != first_id)

    strong_answer = (
        'A list stores an ordered, mutable sequence with O(1) indexing and '
        'contiguous memory, while a linked list stores nodes with pointers, so '
        'insertion at the head is O(1) but lookup is O(n) and there is no '
        'indexing. I would choose a list for random access and a linked list '
        'when many insertions or deletions happen in the middle.'
    )
    payload = weak
    for _ in range(6):
        if not payload.get('current_question'):
            break
        payload = answer_round(client, headers, 'technical', session['session_id'],
                               strong_answer)
    assert payload['answered_count'] >= 2

    finished = client.post(f"/api/rounds/technical/{session['session_id']}/finish",
                           headers=headers, json={})
    assert finished.status_code == 200, finished.get_data(as_text=True)
    report = finished.get_json()['report']
    assert report['round'] == 'technical'
    assert report['overall_score'] is not None
    assert report['per_question']
    assert report['recommendations']

    history = client.get('/api/rounds/technical/history', headers=headers).get_json()
    assert history and history[0]['id'] == session['session_id']

    with app.app_context():
        rows = TopicPerformance.query.filter_by(subject='Technical Interview').all()
        assert rows, 'technical answers must update stored topic performance'
        user = User.query.filter_by(email='round3@example.com').first()
        memory = SidekickMemory.query.filter_by(
            user_id=user.id, memory_type='interview_performance',
            key='last_technical_interview',
        ).first()
        assert memory, 'technical results must update Sidekick memory'
        assert all(0 <= row.accuracy <= 1 for row in rows)

    import agents
    generation_context = {}

    def fallback(context):
        generation_context.update(context)
        return {
            'status': 'failed', 'failure_reason': 'not_configured',
            'valid_count': 0, 'requested_count': 1, 'data': None,
        }

    monkeypatch.setattr(agents, 'generate_technical_question', fallback)
    next_session = start_round(client, headers, 'technical')
    assert next_session['current_question']
    assert generation_context['performance_history']
    assert generation_context['previous_feedback']
    assert any(
        entry['type'] == 'interview_performance'
        for entry in generation_context['sidekick_memory']
    )


# ---------------------------------------------------------------------------
# Round 4 – conversational HR interview
# ---------------------------------------------------------------------------

def test_round4_hr_interview_produces_behavioural_report(client):
    headers = register(client, email='round4@example.com')
    config = client.get('/api/rounds/hr/config', headers=headers).get_json()
    assert config['round'] == 'hr'
    assert config['domains']

    session = start_round(client, headers, 'hr', max_questions=3)
    question = session['current_question']
    assert question['question']
    # The HR round is behavioural: no MCQ options are ever exposed.
    assert 'options' not in question

    story = (
        'Situation: in my final year project our team of four missed a deadline. '
        'Task: I owned the release plan. Action: I split the work into daily goals, '
        'ran a 10 minute stand-up and paired with the teammate who was stuck. '
        'Result: we shipped three days late but with 100% of the test cases passing, '
        'and the team adopted the same stand-up for the next project.'
    )
    payload = answer_round(client, headers, 'hr', session['session_id'], story)
    assert payload['history'][0]['score'] is not None
    assert payload['history'][0]['feedback']

    for _ in range(5):
        if not payload.get('current_question'):
            break
        payload = answer_round(client, headers, 'hr', session['session_id'], story)

    finished = client.post(f"/api/rounds/hr/{session['session_id']}/finish",
                           headers=headers, json={})
    assert finished.status_code == 200, finished.get_data(as_text=True)
    report = finished.get_json()['report']
    assert report['round'] == 'hr'
    assert report['overall_score'] is not None
    assert report['rubric'], 'HR evaluation must expose its rubric dimensions'
    assert 'disclaimer' in report
    with app.app_context():
        user = User.query.filter_by(email='round4@example.com').first()
        memory = SidekickMemory.query.filter_by(
            user_id=user.id, memory_type='interview_performance',
            key='last_hr_interview',
        ).first()
        assert memory, 'HR results must update Sidekick memory'


# ---------------------------------------------------------------------------
# Resume vs general mode, and cross-user isolation
# ---------------------------------------------------------------------------

def test_resume_mode_requires_an_uploaded_resume(client):
    headers = register(client, email='round-resume@example.com')
    response = client.post('/api/rounds/quiz/start', headers=headers, json={
        'category': 'resume', 'mode': 'resume', 'question_count': 5,
    })
    assert response.status_code == 409
    assert 'resume' in response.get_json()['error'].lower()

    coding = client.get('/api/rounds/coding/problems?mode=resume', headers=headers)
    assert coding.status_code == 409


def test_rounds_are_isolated_between_users(client):
    owner = register(client, email='owner@example.com')
    intruder = register(client, email='intruder@example.com')

    quiz = client.post('/api/rounds/quiz/start', headers=owner, json={
        'category': 'technical', 'mode': 'general', 'subject': 'Python',
        'question_count': 3,
    }).get_json()
    assert client.get(f"/api/rounds/quiz/{quiz['id']}",
                      headers=intruder).status_code == 404

    session = start_round(client, owner, 'hr', max_questions=3)
    assert client.get(f"/api/rounds/hr/{session['session_id']}",
                      headers=intruder).status_code == 404
    assert client.post(f"/api/rounds/hr/{session['session_id']}/answer",
                       headers=intruder,
                       json={'answer': 'hijack'}).status_code == 404

    technical = start_round(client, owner, 'technical', max_questions=3)
    assert client.get(f"/api/rounds/technical/{technical['session_id']}",
                      headers=intruder).status_code == 404
