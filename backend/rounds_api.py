"""REST API for the four Career Connect interview rounds.

Round 1 (assessment MCQs) reuses the existing adaptive quiz engine in
``sidekick``; Round 2 (coding) uses the real execution sandbox in ``coding``;
Rounds 3 and 4 (technical, HR) use the conversational engines in ``interviews``.
The routes stay thin: validate input, delegate, return the service payload, and
always scope every read/write to the JWT identity.
"""

import json
import logging
from datetime import datetime

from flask import Blueprint, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

import coding
import interviews
import knowledge
import knowledge_rounds
import sidekick
from code_runner import SandboxUnavailable, language_availability
from models import db, Quiz, CodingChallenge, CodingSubmission
from sidekick_api import _limited

log = logging.getLogger(__name__)

bp = Blueprint('rounds', __name__, url_prefix='/api/rounds')

DIFFICULTIES = ['beginner', 'intermediate', 'advanced', 'mixed']

# Maps resume technologies to the assessment subjects that exist in the bank.
RESUME_SUBJECT_MAP = {
    'python': 'Python', 'java': 'Java', 'sql': 'SQL', 'mysql': 'SQL',
    'postgresql': 'SQL', 'dbms': 'DBMS', 'mongodb': 'DBMS', 'oop': 'OOP',
    'data structures': 'Data Structures', 'algorithms': 'Algorithms',
    'operating systems': 'Operating Systems', 'linux': 'Operating Systems',
    'computer networks': 'Computer Networks',
    'machine learning': 'AI and Machine Learning',
    'deep learning': 'AI and Machine Learning',
    'nlp': 'AI and Machine Learning', 'tensorflow': 'AI and Machine Learning',
    'pytorch': 'AI and Machine Learning', 'pandas': 'AI and Machine Learning',
    'numpy': 'AI and Machine Learning', 'c': 'C Programming',
    'c++': 'C Programming', 'c#': 'C Programming',
}


def user_id():
    return int(get_jwt_identity())


def body():
    return request.get_json(silent=True) or {}


def fail(message, code=400):
    return jsonify({'error': message}), code


def _int(value, default, minimum, maximum):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def resume_subjects(uid):
    subjects = []
    for skill in interviews.resume_skills(uid):
        subject = RESUME_SUBJECT_MAP.get(skill)
        if subject and subject in knowledge.SUBJECTS and subject not in subjects:
            subjects.append(subject)
    return subjects


# --------------------------------------------------------------------------- #
# Round 1 - quiz / aptitude assessment
# --------------------------------------------------------------------------- #
@bp.route('/quiz/config', methods=['GET'])
@jwt_required()
def quiz_config():
    uid = user_id()
    subjects = [name for name in knowledge.SUBJECTS]
    return jsonify({
        'categories': {
            'aptitude': knowledge_rounds.APTITUDE_SUBJECTS,
            'technical': knowledge_rounds.TECHNICAL_SUBJECTS,
            'resume': resume_subjects(uid),
        },
        'subjects': subjects,
        'topics': {name: knowledge.all_topics(name) for name in subjects},
        'difficulties': DIFFICULTIES,
        'question_counts': [5, 10, 15, 20],
        'durations': [0, 300, 600, 900, 1200, 1800],
        'resume': {
            'available': interviews.has_resume(uid),
            'skills': interviews.resume_skills(uid),
            'subjects': resume_subjects(uid),
        },
        'weak_topics': sidekick.weak_topics(uid),
        'recommendation': sidekick.current_recommendation(uid),
    })


@bp.route('/quiz/start', methods=['POST'])
@jwt_required()
def quiz_start():
    uid = user_id()
    data = body()
    if _limited('quiz', uid):
        return fail('Too many quiz requests. Please wait a moment.', 429)

    category = str(data.get('category') or 'technical').lower()
    mode = str(data.get('mode') or ('resume' if category == 'resume' else 'general')).lower()
    if category not in ('aptitude', 'technical', 'resume', 'mixed'):
        return fail('category must be aptitude, technical, resume or mixed')
    if mode not in ('general', 'resume'):
        return fail('mode must be general or resume')
    if category == 'resume' or mode == 'resume':
        if not interviews.has_resume(uid):
            return fail('Resume-based mode needs an uploaded resume. Upload one first '
                        'or switch to General mode.', 409)
        mode = 'resume'

    count = _int(data.get('question_count'), 10, 3, 30)
    duration = _int(data.get('duration_seconds'), 0, 0, 3600)
    difficulty = str(data.get('difficulty') or '').lower()
    if difficulty and difficulty not in DIFFICULTIES:
        return fail('difficulty must be beginner, intermediate, advanced or mixed')
    difficulty = None if difficulty in ('', 'mixed') else difficulty
    subject = data.get('subject')
    topic = data.get('topic')

    reason_parts = []
    if mode == 'resume':
        candidates = resume_subjects(uid)
        if not candidates:
            return fail('Your resume does not mention a supported technology yet. '
                        'Add skills to the resume or switch to General mode.', 409)
        if subject not in candidates:
            subject = candidates[0]
        reason_parts.append('Questions follow the technologies detected on your resume '
                            '(%s).' % ', '.join(candidates[:4]))
    elif category == 'aptitude':
        subject = subject if subject in knowledge_rounds.APTITUDE_SUBJECTS else 'Aptitude'
    elif category == 'technical':
        if subject not in knowledge_rounds.TECHNICAL_SUBJECTS:
            subject = 'Python'
    else:  # mixed: pick the weakest subject that has evidence
        pool = list(knowledge_rounds.TECHNICAL_SUBJECTS) + list(knowledge_rounds.APTITUDE_SUBJECTS)
        if subject in pool:
            pool = [subject]
        rows = [r for r in sidekick.subject_performance(uid)
                if r.get('subject') in pool and (r.get('questions_answered') or 0) > 0]
        subject = min(rows, key=lambda r: r.get('accuracy') or 0)['subject'] if rows else 'Python'
        reason_parts.append('Mixed assessment: starting with %s because it currently has the '
                            'weakest stored accuracy in the selected set.' % subject)

    if subject not in knowledge.SUBJECTS:
        return fail('Unknown subject: %s' % subject)

    topics = None
    if topic:
        if topic not in knowledge.all_topics(subject):
            return fail('Unknown topic for %s: %s' % (subject, topic))
        topics = [topic]

    if reason_parts:
        reason_parts.append('Difficulty: %s.' % (difficulty or 'adaptive'))
    reason = ' '.join(reason_parts) or None

    try:
        quiz = sidekick.generate_quiz(uid, subject, question_count=count,
                                      difficulty=difficulty, topics=topics, reason=reason)
    except ValueError as exc:
        return fail(str(exc))

    row = Quiz.query.filter_by(id=quiz['id'], user_id=uid).first()
    if row is not None:
        row.category = category
        row.mode = mode
        row.duration_seconds = duration or None
        row.unanswered_count = 0
        row.marked_count = 0
        db.session.commit()

    quiz.update({
        'category': category,
        'mode': mode,
        'duration_seconds': duration or None,
        'resume_subjects': resume_subjects(uid) if mode == 'resume' else [],
        'server_time': datetime.utcnow().isoformat(),
    })
    return jsonify(quiz)


@bp.route('/quiz/<int:quiz_id>', methods=['GET'])
@jwt_required()
def quiz_get(quiz_id):
    uid = user_id()
    try:
        quiz = sidekick.quiz_payload(uid, quiz_id)
    except LookupError:
        return fail('Quiz not found', 404)
    row = Quiz.query.filter_by(id=quiz_id, user_id=uid).first()
    if row is not None:
        quiz['category'] = row.category
        quiz['mode'] = row.mode
        quiz['duration_seconds'] = row.duration_seconds
    return jsonify(quiz)


@bp.route('/quiz/<int:quiz_id>/submit', methods=['POST'])
@jwt_required()
def quiz_submit(quiz_id):
    uid = user_id()
    data = body()
    answers = data.get('answers') or {}
    if not isinstance(answers, dict):
        return fail('answers must be an object of question_id -> selected index')

    row = Quiz.query.filter_by(id=quiz_id, user_id=uid).first()
    if row is None:
        return fail('Quiz not found', 404)

    time_taken = data.get('time_taken_seconds')
    try:
        time_taken = int(time_taken) if time_taken is not None else None
    except (TypeError, ValueError):
        time_taken = None

    try:
        result = sidekick.submit_quiz(uid, quiz_id, answers, time_taken=time_taken)
    except LookupError:
        return fail('Quiz not found', 404)
    except ValueError as exc:
        return fail(str(exc))

    row = Quiz.query.filter_by(id=quiz_id, user_id=uid).first()
    if row is not None:
        row.unanswered_count = result.get('unanswered_count', 0)
        row.marked_count = _int(data.get('marked_count'), 0, 0, 100)
        row.auto_submitted = bool(data.get('auto_submitted'))
        db.session.commit()
        result['unanswered_count'] = row.unanswered_count
        result['marked_count'] = row.marked_count
        result['auto_submitted'] = row.auto_submitted
        result['category'] = row.category
        result['duration_seconds'] = row.duration_seconds

    result['recommendation'] = result.get('recommendation') or sidekick.current_recommendation(uid)
    return jsonify(result)


@bp.route('/quiz/history', methods=['GET'])
@jwt_required()
def quiz_history():
    uid = user_id()
    rows = (Quiz.query.filter_by(user_id=uid)
            .order_by(Quiz.created_at.desc()).limit(25).all())
    return jsonify([{
        'id': r.id,
        'subject': r.subject,
        'category': r.category,
        'mode': r.mode,
        'difficulty': r.difficulty,
        'status': r.status,
        'score': r.score,
        'max_score': r.max_score,
        'accuracy_pct': round((r.accuracy or 0) * 100, 1),
        'question_count': r.question_count,
        'time_taken_seconds': r.time_taken_seconds,
        'duration_seconds': r.duration_seconds,
        'created_at': r.created_at.isoformat() if r.created_at else None,
    } for r in rows])


# --------------------------------------------------------------------------- #
# Round 2 - coding assessment
# --------------------------------------------------------------------------- #
def _problem(key):
    for problem in coding.PROBLEMS:
        if problem['key'] == key:
            return problem
    return None


def _challenge_row(uid, key):
    if not isinstance(key, str) or not key.startswith('challenge-'):
        return None
    try:
        challenge_id = int(key[len('challenge-'):])
    except (TypeError, ValueError):
        return None
    return CodingChallenge.query.filter_by(id=challenge_id, user_id=uid).first()


def _coding_problem_for_user(uid, key):
    if isinstance(key, str) and key.startswith('challenge-'):
        row = _challenge_row(uid, key)
        return (coding.challenge_problem(row), row) if row else (None, None)
    return _problem(key), None


def _coding_generation_context(uid, topic, difficulty, allowed_topics):
    profile = sidekick.get_profile(uid)
    submissions = (CodingSubmission.query.filter_by(user_id=uid)
                   .order_by(CodingSubmission.created_at.desc())
                   .limit(10).all())
    weak_topics = sidekick.weak_topics(uid, 'Coding')
    recent_attempts = [{
        'problem': row.problem_title,
        'topic': row.topic,
        'difficulty': row.difficulty,
        'status': row.status,
        'tests_passed': row.tests_passed,
        'tests_total': row.tests_total,
    } for row in submissions]
    used_challenges = (CodingChallenge.query.filter_by(user_id=uid)
                       .order_by(CodingChallenge.created_at.desc())
                       .limit(20).all())
    if difficulty:
        selected_difficulty = difficulty
    elif submissions and submissions[0].difficulty:
        selected_difficulty = submissions[0].difficulty.lower()
        if selected_difficulty not in ('easy', 'medium', 'hard'):
            selected_difficulty = 'medium'
    else:
        selected_difficulty = 'medium'

    selected_topic = topic
    if not selected_topic and weak_topics:
        selected_topic = next(
            (row.get('topic') for row in weak_topics
             if row.get('topic') in allowed_topics),
            None,
        )

    context = {
        'topic': selected_topic,
        'allowed_topics': allowed_topics,
        'difficulty': selected_difficulty,
        'target_role': profile.get('target_role') or profile.get('career_goal'),
        'experience_level': profile.get('experience_level'),
        'resume_skills': interviews.resume_skills(uid)[:15],
        'weak_topics': [row.get('topic') for row in weak_topics[:8]],
        'previous_coding_attempts': recent_attempts,
        'previous_challenges': [{
            'title': row.title,
            'topic': row.topic,
            'difficulty': row.difficulty,
        } for row in used_challenges],
    }
    return context, selected_topic, selected_difficulty, weak_topics


def _fallback_coding_problem(uid, topic, difficulty, allowed_topics, weak_topics):
    previous = CodingChallenge.query.filter_by(user_id=uid).all()
    used_bank_keys = {row.bank_key for row in previous if row.bank_key}
    attempts = (CodingSubmission.query.filter_by(user_id=uid).all())
    attempt_counts = {}
    solved = set()
    for row in attempts:
        attempt_counts[row.problem_key] = attempt_counts.get(row.problem_key, 0) + 1
        if row.status == 'accepted':
            solved.add(row.problem_key)
    weak_names = {row.get('topic') for row in weak_topics}

    eligible = [problem for problem in coding.PROBLEMS
                if problem['topic'] in allowed_topics]
    tiers = []
    if topic and difficulty:
        tiers.append([p for p in eligible if p['topic'].casefold() == topic.casefold()
                      and p['difficulty'].lower() == difficulty])
    if topic:
        tiers.append([p for p in eligible if p['topic'].casefold() == topic.casefold()])
    if difficulty:
        tiers.append([p for p in eligible if p['difficulty'].lower() == difficulty])
    tiers.append(eligible)

    for candidates in tiers:
        unused = [p for p in candidates if p['key'] not in used_bank_keys]
        if not unused:
            continue
        unused.sort(key=lambda p: (
            0 if p['topic'] in weak_names else 1,
            attempt_counts.get(p['key'], 0),
            p['key'],
        ))
        return unused[0]

    for candidates in tiers:
        if not candidates:
            continue
        unsolved = [p for p in candidates if p['key'] not in solved]
        pool = unsolved or candidates
        pool.sort(key=lambda p: (
            0 if p['topic'] in weak_names else 1,
            attempt_counts.get(p['key'], 0),
            p['key'],
        ))
        return pool[0]
    return None


def _store_coding_challenge(uid, problem, source, bank_key=None):
    fingerprint = coding.problem_fingerprint(problem)
    row = CodingChallenge(
        user_id=uid,
        title=problem['title'],
        topic=problem['topic'],
        difficulty=problem['difficulty'],
        source=source,
        bank_key=bank_key,
        fingerprint=fingerprint,
        problem_json=json.dumps(problem, ensure_ascii=True),
        created_at=datetime.utcnow(),
    )
    db.session.add(row)
    db.session.commit()
    return row


def _coding_problem_framing(user_id, problem):
    """Personalize the prompt without changing its trusted statement or tests."""
    try:
        import agents
    except ImportError:
        return None
    if not agents.provider_available('gemini'):
        return None

    profile = sidekick.get_profile(user_id)
    context = {
        'target_role': profile.get('target_role') or profile.get('career_goal'),
        'experience_level': profile.get('experience_level'),
        'resume_skills': interviews.resume_skills(user_id)[:15],
        'weak_topics': [
            row['topic'] for row in sidekick.weak_topics(user_id, 'Coding')[:5]
        ],
        'difficulty': problem.get('difficulty'),
        'topic': problem.get('topic'),
    }
    system = (
        'Return JSON with one string field "framing". Write at most one short, factual '
        'lead-in sentence using only the supplied candidate context. Do not change the '
        'coding task, constraints, examples, or test cases. Do not invent candidate facts '
        'or include a question mark.'
    )
    prompt = 'Coding task: %s. Candidate context: %s' % (
        problem['description'], json.dumps(context)
    )
    try:
        result = agents.unified_query(
            prompt, system, is_json=True, providers=('gemini',)
        )
    except Exception:
        return None
    if not isinstance(result, dict):
        return None
    framing = result.get('framing')
    if (not isinstance(framing, str) or not framing.strip() or
            len(framing.strip()) > 180 or '?' in framing):
        return None
    return framing.strip().rstrip(' .') or None


def _submission_index(uid):
    rows = CodingSubmission.query.filter_by(user_id=uid).all()
    best = {}
    for row in rows:
        entry = best.setdefault(row.problem_key, {'attempts': 0, 'status': row.status})
        entry['attempts'] += 1
        if row.status == 'accepted':
            entry['status'] = 'accepted'
    return best


@bp.route('/coding/languages', methods=['GET'])
@jwt_required()
def coding_languages():
    return jsonify(language_availability())


@bp.route('/coding/challenges', methods=['POST'])
@jwt_required()
def coding_challenge_create():
    uid = user_id()
    data = body()
    if _limited('coding', uid):
        return fail('Too many coding requests. Please wait a moment.', 429)

    mode = str(data.get('mode') or 'general').lower()
    if mode not in ('general', 'resume'):
        return fail('mode must be general or resume')
    topic = data.get('topic')
    if topic is not None:
        if not isinstance(topic, str):
            return fail('topic must be a supported coding topic')
        topic = next((value for value in coding.TOPIC_TAGS
                      if value.casefold() == topic.strip().casefold()), None)
        if topic is None:
            return fail('topic must be a supported coding topic')

    difficulty = str(data.get('difficulty') or '').lower() or None
    if difficulty and difficulty not in ('easy', 'medium', 'hard'):
        return fail('difficulty must be easy, medium or hard')

    allowed_topics = list(coding.TOPIC_TAGS)
    if mode == 'resume':
        if not interviews.has_resume(uid):
            return fail('Resume-based mode needs an uploaded resume.', 409)
        resume_topics, _languages = coding.topics_from_skills(
            interviews.resume_skills(uid)
        )
        if not resume_topics:
            return fail('Your resume does not mention a supported coding topic.', 409)
        allowed_topics = [name for name in coding.TOPIC_TAGS if name in resume_topics]
        if topic and topic not in allowed_topics:
            return fail('The selected topic is not supported by your resume.', 409)

    context, selected_topic, selected_difficulty, weak_topics = (
        _coding_generation_context(uid, topic, difficulty, allowed_topics)
    )

    generated_problem = None
    try:
        import agents
        result = agents.generate_coding_problem(context)
        if isinstance(result, dict) and result.get('status') == 'success':
            data = result.get('data')
            raw_problem = data.get('problem') if isinstance(data, dict) else None
            generated_problem = coding.normalize_generated_problem(
                raw_problem, topic=selected_topic, difficulty=selected_difficulty
            )
    except Exception as exc:
        log.warning('Gemini coding challenge generation failed (%s).',
                    type(exc).__name__)

    source = 'ai'
    if generated_problem:
        duplicate = CodingChallenge.query.filter_by(
            user_id=uid,
            fingerprint=coding.problem_fingerprint(generated_problem),
        ).first()
        if duplicate or not coding.verify_reference_solution(generated_problem):
            generated_problem = None

    if generated_problem is None:
        source = 'predefined'
        fallback = _fallback_coding_problem(
            uid, selected_topic, selected_difficulty, allowed_topics, weak_topics
        )
        if fallback is None:
            return fail('No predefined coding problems are currently available.', 409)
        generated_problem = coding.bank_challenge_problem(fallback)
        bank_key = fallback['key']
    else:
        bank_key = None

    row = _store_coding_challenge(uid, generated_problem, source, bank_key=bank_key)
    payload = coding.public_challenge(row)
    payload['mode'] = mode
    payload['languages'] = language_availability()
    return jsonify(payload), 201


@bp.route('/coding/problems', methods=['GET'])
@jwt_required()
def coding_problems():
    uid = user_id()
    mode = (request.args.get('mode') or 'general').lower()
    topic = request.args.get('topic')
    difficulty = (request.args.get('difficulty') or '').lower()
    history = _submission_index(uid)

    problems = coding.problem_list()
    if mode == 'resume':
        if not interviews.has_resume(uid):
            return fail('Resume-based mode needs an uploaded resume.', 409)
        skills = interviews.resume_skills(uid)
        topics, _languages = coding.topics_from_skills(skills)
        if topics:
            problems = [p for p in problems if p['topic'] in topics]
        if not problems:
            return fail('No coding problems match the topics on your resume yet. '
                        'Switch to General mode.', 409)
    if topic:
        problems = [p for p in problems if p['topic'].lower() == topic.lower()]
    if difficulty in ('easy', 'medium', 'hard'):
        problems = [p for p in problems if p['difficulty'].lower() == difficulty]

    for problem in problems:
        entry = history.get(problem['key'])
        problem['attempts'] = entry['attempts'] if entry else 0
        problem['best_status'] = entry['status'] if entry else None
        problem['solved'] = bool(entry and entry['status'] == 'accepted')

    return jsonify({
        'mode': mode,
        'topics': coding.TOPIC_TAGS,
        'problems': problems,
        'recommended': coding.recommend_problems(uid, limit=3),
        'languages': language_availability(),
    })


@bp.route('/coding/problems/<key>', methods=['GET'])
@jwt_required()
def coding_problem_detail(key):
    uid = user_id()
    problem, challenge = _coding_problem_for_user(uid, key)
    if problem is None:
        return fail('Problem not found', 404)
    if challenge:
        payload = coding.public_challenge(challenge)
    else:
        payload = coding.public_problem(problem, include_tests=True)
        framing = _coding_problem_framing(uid, problem)
        if framing:
            payload['description'] = '%s. %s' % (framing, payload['description'])
            payload['question_generation'] = {'gemini': 1, 'predefined': 0}
        else:
            payload['question_generation'] = {'gemini': 0, 'predefined': 1}
    payload['starter_code'] = {lang: code for lang, code in coding.STARTERS.items()}
    payload['languages'] = language_availability()
    payload['submissions'] = [coding.submission_payload(r, include_code=True)
                              for r in (CodingSubmission.query
                                        .filter_by(user_id=uid, problem_key=problem['key'])
                                        .order_by(CodingSubmission.created_at.desc())
                                        .limit(10).all())]
    return jsonify(payload)


@bp.route('/coding/run', methods=['POST'])
@jwt_required()
def coding_run():
    uid = user_id()
    data = body()
    if _limited('coding', uid):
        return fail('Too many execution requests. Please wait a moment.', 429)
    problem, challenge = _coding_problem_for_user(uid, data.get('problem_key') or '')
    if problem is None:
        return fail('Problem not found', 404)
    language = str(data.get('language') or 'python').lower()
    code = data.get('code') or ''
    if not code.strip():
        return fail('Write some code before running it.')
    if len(code) > 20000:
        return fail('Code is too long (limit 20000 characters).')
    custom_input = data.get('custom_input')
    if custom_input is not None:
        custom_input = str(custom_input)[:4000]

    try:
        result = coding.judge(problem, language, code, mode='run', custom_input=custom_input)
    except SandboxUnavailable as exc:
        return fail(str(exc), 503)
    except ValueError as exc:
        return fail(str(exc))

    result['mode'] = 'run'
    result['language'] = language
    result['question_source'] = challenge.source if challenge else 'predefined'
    if challenge:
        result['challenge_id'] = challenge.id
    result['analysis'] = coding.analyze_code(code, language)
    return jsonify(result)


@bp.route('/coding/submit', methods=['POST'])
@jwt_required()
def coding_submit():
    uid = user_id()
    data = body()
    if _limited('coding', uid):
        return fail('Too many execution requests. Please wait a moment.', 429)
    problem, challenge = _coding_problem_for_user(uid, data.get('problem_key') or '')
    if problem is None:
        return fail('Problem not found', 404)
    language = str(data.get('language') or 'python').lower()
    code = data.get('code') or ''
    if not code.strip():
        return fail('Write some code before submitting it.')
    if len(code) > 20000:
        return fail('Code is too long (limit 20000 characters).')

    try:
        result = coding.judge(problem, language, code, mode='submit')
    except SandboxUnavailable as exc:
        return fail(str(exc), 503)
    except ValueError as exc:
        return fail(str(exc))

    row = coding.record_submission(uid, problem, language, code, result, mode='submit')
    coding.record_topic_performance(uid, problem, result)

    sidekick.record_activity(
        uid, None, 'coding_submitted', subject='Coding', topic=problem['topic'],
        score=result['passed'], accuracy=round(result['passed'] / max(result['total'], 1), 4),
        detail={'problem': problem['key'], 'status': result['status'],
                'passed': result['passed'], 'total': result['total'],
                'language': language, 'difficulty': problem['difficulty'],
                'question_source': challenge.source if challenge else 'predefined'})
    sidekick.set_memory(
        uid, 'performance', 'coding:last_attempt:%s' % problem['topic'],
        'Latest coding attempt on %s: %s (%d/%d tests), difficulty %s.'
        % (problem['topic'], result['status'], result['passed'], result['total'],
           problem['difficulty']),
        topic=problem['topic'], source='coding', confidence=0.8)
    if result['status'] != 'accepted':
        sidekick.set_memory(
            uid, 'weak_area', 'coding:%s' % problem['topic'],
            'Coding practice on %s is still failing (%d/%d tests, status %s).'
            % (problem['topic'], result['passed'], result['total'], result['status']),
            topic=problem['topic'], source='coding', confidence=0.7)
    db.session.commit()

    result['mode'] = 'submit'
    result['language'] = language
    result['question_source'] = challenge.source if challenge else 'predefined'
    if challenge:
        result['challenge_id'] = challenge.id
    result['analysis'] = coding.analyze_code(code, language)
    result['submission'] = coding.submission_payload(row, include_code=False)
    result['recommended'] = coding.recommend_problems(uid, limit=3)
    return jsonify(result)


@bp.route('/coding/submissions', methods=['GET'])
@jwt_required()
def coding_submissions():
    uid = user_id()
    rows = (CodingSubmission.query.filter_by(user_id=uid)
            .order_by(CodingSubmission.created_at.desc()).limit(40).all())
    return jsonify([coding.submission_payload(r, include_code=True) for r in rows])


@bp.route('/coding/recommendations', methods=['GET'])
@jwt_required()
def coding_recommendations():
    uid = user_id()
    mode = (request.args.get('mode') or 'general').lower()
    topics = None
    if mode == 'resume':
        if not interviews.has_resume(uid):
            return fail('Resume-based mode needs an uploaded resume.', 409)
        topics, _ = coding.topics_from_skills(interviews.resume_skills(uid))
        topics = topics or None
    return jsonify({
        'mode': mode,
        'recommended': coding.recommend_problems(uid, topics=topics, limit=5),
        'weak_topics': sidekick.weak_topics(uid, 'Coding'),
    })


# --------------------------------------------------------------------------- #
# Rounds 3 and 4 - conversational technical and HR interviews
# --------------------------------------------------------------------------- #
ROUNDS = {'technical': 'technical', 'hr': 'hr'}


def _round_or_404(round_type):
    return round_type if round_type in ROUNDS else None


@bp.route('/<round_type>/config', methods=['GET'])
@jwt_required()
def interview_config(round_type):
    if _round_or_404(round_type) is None:
        return fail('Unknown round', 404)
    uid = user_id()
    if round_type == 'technical':
        topics = sorted({q['topic'] for q in interviews.TECH_BANK})
        categories = sorted({q['category'] for q in interviews.TECH_BANK})
    else:
        topics = sorted({q['category'] for q in interviews.HR_BANK})
        categories = topics
    return jsonify({
        'round': round_type,
        'modes': ['general', 'resume'],
        'resume': {'available': interviews.has_resume(uid),
                   'skills': interviews.resume_skills(uid)},
        'domains': topics,
        'categories': categories,
        'difficulties': ['beginner', 'intermediate', 'advanced'],
        'max_questions': [4, 6, 8, 10],
        'weak_topics': sidekick.weak_topics(
            uid, 'Technical Interview' if round_type == 'technical' else 'HR Interview'),
        'history': interviews.session_list(uid, round_type),
    })


@bp.route('/<round_type>/start', methods=['POST'])
@jwt_required()
def interview_start(round_type):
    if _round_or_404(round_type) is None:
        return fail('Unknown round', 404)
    uid = user_id()
    data = body()
    mode = str(data.get('mode') or 'general').lower()
    if mode not in ('general', 'resume'):
        return fail('mode must be general or resume')
    domain = data.get('domain') or None
    difficulty = str(data.get('difficulty') or '').lower() or None
    if difficulty and difficulty not in ('beginner', 'intermediate', 'advanced'):
        return fail('difficulty must be beginner, intermediate or advanced')
    max_questions = _int(data.get('max_questions'), 8, 4, 12)

    try:
        payload = interviews.start_session(uid, round_type, mode=mode, domain=domain,
                                           difficulty=difficulty,
                                           max_questions=max_questions)
    except ValueError as exc:
        return fail(str(exc), 409 if 'resume' in str(exc).lower() else 400)
    return jsonify(payload)


@bp.route('/<round_type>/<int:session_id>', methods=['GET'])
@jwt_required()
def interview_get(round_type, session_id):
    if _round_or_404(round_type) is None:
        return fail('Unknown round', 404)
    uid = user_id()
    max_questions = _int(request.args.get('max_questions'), 8, 4, 12)
    try:
        return jsonify(interviews.payload(uid, session_id, round_type,
                                         max_questions=max_questions))
    except ValueError as exc:
        return fail(str(exc), 404)


@bp.route('/<round_type>/<int:session_id>/answer', methods=['POST'])
@jwt_required()
def interview_answer(round_type, session_id):
    if _round_or_404(round_type) is None:
        return fail('Unknown round', 404)
    uid = user_id()
    data = body()
    max_questions = _int(data.get('max_questions'), 8, 4, 12)
    try:
        payload = interviews.answer(uid, session_id, round_type,
                                    data.get('answer') or '', max_questions=max_questions)
    except ValueError as exc:
        message = str(exc)
        code = 404 if 'not found' in message.lower() or 'does not belong' in message.lower() else 400
        return fail(message, code)
    return jsonify(payload)


@bp.route('/<round_type>/<int:session_id>/finish', methods=['POST'])
@jwt_required()
def interview_finish(round_type, session_id):
    if _round_or_404(round_type) is None:
        return fail('Unknown round', 404)
    uid = user_id()
    try:
        report = interviews.finalize(uid, session_id, round_type)
    except ValueError as exc:
        return fail(str(exc), 400)
    return jsonify({'report': report,
                    'session': interviews.payload(uid, session_id, round_type)})


@bp.route('/<round_type>/history', methods=['GET'])
@jwt_required()
def interview_history(round_type):
    if _round_or_404(round_type) is None:
        return fail('Unknown round', 404)
    return jsonify(interviews.session_list(user_id(), round_type))
