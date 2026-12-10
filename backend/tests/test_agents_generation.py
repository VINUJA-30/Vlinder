import json

import httpx

import agents


CONTEXT = {
    "resume_skills": ["Python", "SQL"],
    "target_role": "Backend engineer",
    "difficulty": "intermediate",
    "weak_topics": ["database indexing"],
    "sidekick_memory": ["Needs more practice explaining trade-offs"],
}

QUIZ_QUESTION = {
    "question": "Which Python type is immutable?",
    "options": ["tuple", "list", "dict", "set"],
    "answer": 0,
    "explanation": "A tuple cannot be changed after creation.",
    "topic": "Data Types",
    "difficulty": "beginner",
}

CODING_PROBLEM = {
    "problem": {
        "title": "Sum values",
        "topic": "Arrays",
        "difficulty": "easy",
        "description": "Read N integers and print their sum.",
        "input_format": "N followed by N integers.",
        "output_format": "Print one integer.",
        "constraints": ["1 <= N <= 100"],
        "examples": [{"input": "2\n3 4\n", "output": "7", "explanation": "3 + 4 = 7"}],
        "test_cases": [
            {"input": "2\n3 4\n", "expected": "7", "hidden": False},
            {"input": "1\n0\n", "expected": "0", "hidden": False},
            {"input": "3\n-1 0 1\n", "expected": "0", "hidden": True},
        ],
        "solution_python": "import sys\nprint(sum(map(int, sys.stdin.read().split()[1:])))",
    }
}

TECHNICAL_QUESTION = {
    "question": "How do database indexes affect reads and writes?",
    "topic": "Databases",
    "category": "Database design",
    "difficulty": "intermediate",
    "points": [
        ["faster reads", "lookup"],
        ["slower writes", "write overhead"],
        ["storage", "space"],
    ],
    "model_answer": "Indexes speed up lookups but consume storage and add write overhead.",
    "followups": {
        "weak": "What does an index help the database find?",
        "partial": "What is one cost of maintaining an index?",
        "strong": "When might you avoid adding an index?",
    },
}

HR_QUESTION = {
    "question": "Tell me about a time you resolved a team disagreement.",
    "topic": "Teamwork",
    "category": "Conflict resolution",
    "difficulty": "intermediate",
    "signals": ["listened", "solution", "outcome"],
    "model_answer": "Describe the situation, your actions, and the outcome.",
    "followups": {
        "weak": "What was the situation?",
        "partial": "What action did you personally take?",
        "strong": "What did you learn from the outcome?",
    },
}


def use_test_key(monkeypatch, response):
    monkeypatch.setattr(agents, "_provider_key", lambda _provider: "test-key")
    monkeypatch.setattr(agents, "_provider_model", lambda _provider: "test-model")
    monkeypatch.setattr(agents, "_gemini", lambda *args: json.dumps(response))


def test_provider_keys_ignore_example_placeholders(monkeypatch):
    for placeholder in (
            "your-google-api-key", "YOUR_GOOGLE_API_KEY", "replace-with-a-real-key",
            "change-me", "placeholder"):
        monkeypatch.setenv("GOOGLE_API_KEY", placeholder)
        assert agents._provider_key("gemini") is None

    monkeypatch.setenv("GOOGLE_API_KEY", "  configured-test-key  ")
    assert agents._provider_key("gemini") == "configured-test-key"


def test_round_generators_return_normalized_structured_results(monkeypatch):
    responses = {
        "quiz": {"questions": [QUIZ_QUESTION]},
        "coding": CODING_PROBLEM,
        "technical": TECHNICAL_QUESTION,
        "hr": HR_QUESTION,
    }
    calls = []

    def fake_gemini(key, model, system, prompt, is_json):
        calls.append((key, model, prompt, is_json))
        kind = next(name for name in responses if "Generation type: %s." % name in prompt)
        return json.dumps(responses[kind])

    monkeypatch.setattr(agents, "_provider_key", lambda _provider: "test-key")
    monkeypatch.setattr(agents, "_provider_model", lambda _provider: "test-model")
    monkeypatch.setattr(agents, "_gemini", fake_gemini)

    results = [
        agents.generate_quiz_questions(CONTEXT, count=1),
        agents.generate_coding_problem(CONTEXT),
        agents.generate_technical_question(CONTEXT),
        agents.generate_hr_question(CONTEXT),
    ]

    assert [result["status"] for result in results] == ["success"] * 4
    assert results[0]["data"]["questions"][0]["answer"] == 0
    assert results[1]["data"]["test_cases"][-1]["hidden"] is True
    assert results[2]["data"]["points"]
    assert results[3]["data"]["signals"]
    assert len(calls) == 4
    assert all(call[0] == "test-key" and call[1] == "test-model" and call[3]
               for call in calls)
    assert all("resume_skills" in call[2] and "sidekick_memory" in call[2]
               for call in calls)


def test_quiz_generator_keeps_valid_partial_questions(monkeypatch):
    use_test_key(monkeypatch, {
        "questions": [QUIZ_QUESTION, {"question": "missing required fields"}]
    })

    result = agents.generate_quiz_questions(CONTEXT, count=2)

    assert result["status"] == "partial"
    assert result["failure_reason"] == "incomplete_output"
    assert result["valid_count"] == 1
    assert result["requested_count"] == 2
    assert len(result["data"]["questions"]) == 1


def test_quiz_generator_rejects_topics_outside_the_supplied_catalog(monkeypatch):
    use_test_key(monkeypatch, {"questions": [QUIZ_QUESTION]})

    result = agents.generate_quiz_questions(
        {**CONTEXT, "allowed_topics": ["Algorithms"]}, count=1
    )

    assert result["status"] == "failed"
    assert result["failure_reason"] == "invalid_output"


def test_structured_generation_reports_missing_key_and_invalid_json(monkeypatch):
    monkeypatch.setattr(agents, "_provider_key", lambda _provider: None)
    missing_key = agents.generate_hr_question(CONTEXT)
    assert missing_key["status"] == "failed"
    assert missing_key["failure_reason"] == "not_configured"

    monkeypatch.setattr(agents, "_provider_key", lambda _provider: "test-key")
    monkeypatch.setattr(agents, "_gemini", lambda *args: "{not json")
    invalid_json = agents.generate_technical_question(CONTEXT)
    assert invalid_json["status"] == "failed"
    assert invalid_json["failure_reason"] == "invalid_json"


def test_structured_generation_reports_timeout_and_api_errors(monkeypatch):
    monkeypatch.setattr(agents, "_provider_key", lambda _provider: "test-key")

    def timeout(*_args):
        raise httpx.ReadTimeout("request timed out")

    monkeypatch.setattr(agents, "_gemini", timeout)
    timed_out = agents.generate_hr_question(CONTEXT)
    assert timed_out["failure_reason"] == "timeout"

    def api_error(*_args):
        request = httpx.Request("POST", "https://generativelanguage.googleapis.com/")
        response = httpx.Response(503, request=request)
        raise httpx.HTTPStatusError("test-key must not be exposed", request=request,
                                    response=response)

    monkeypatch.setattr(agents, "_gemini", api_error)
    failed = agents.generate_hr_question(CONTEXT)
    assert failed["failure_reason"] == "api_error"
    assert "test-key" not in repr(failed)


def test_interview_generators_reject_invalid_scoring_metadata(monkeypatch):
    technical = dict(TECHNICAL_QUESTION)
    technical["points"] = []
    use_test_key(monkeypatch, technical)

    invalid_technical = agents.generate_technical_question(CONTEXT)
    assert invalid_technical["status"] == "failed"
    assert invalid_technical["failure_reason"] == "invalid_output"

    hr = dict(HR_QUESTION)
    hr["signals"] = []
    use_test_key(monkeypatch, hr)

    invalid_hr = agents.generate_hr_question(CONTEXT)
    assert invalid_hr["status"] == "failed"
    assert invalid_hr["failure_reason"] == "invalid_output"


def test_incomplete_coding_response_is_rejected(monkeypatch):
    problem = json.loads(json.dumps(CODING_PROBLEM))
    problem["problem"]["test_cases"] = [
        case for case in problem["problem"]["test_cases"] if not case["hidden"]
    ]
    use_test_key(monkeypatch, problem)

    result = agents.generate_coding_problem(CONTEXT)

    assert result["status"] == "failed"
    assert result["failure_reason"] == "invalid_output"
    assert result["data"] is None


def test_invalid_context_and_request_fail_explicitly(monkeypatch):
    monkeypatch.setattr(agents, "_provider_key", lambda _provider: "test-key")

    assert agents.generate_quiz_questions(CONTEXT, count=0)["failure_reason"] == \
        "invalid_request"
    assert agents.generate_hr_question(["not", "an", "object"])["failure_reason"] == \
        "invalid_context"
