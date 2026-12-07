import json

import pytest
from google.genai import errors

import scripts.stats as stats
from scripts.eval_runtime import (
    BACKOFF_SECONDS, CloudRecorder, CloudUnavailable, GeminiError, RateLimiter, done_ids,
    is_transient,
)


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "X"}})


# --------------------------------------------------
# TRANSIENT ERRORS
# --------------------------------------------------

@pytest.mark.parametrize("code", [429, 503, 504])
def test_transient_api_errors(code):
    assert is_transient(api_error(code))


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_api_errors(code):
    assert not is_transient(api_error(code))


def test_cloud_llm_error_after_all_models():
    def failed(*failures):
        return RuntimeError("All Gemini models failed (" + "; ".join(failures) + ")")

    assert is_transient(failed("gemini-3.6-flash: 429", "gemini-3.1-flash-lite: 504"))
    assert is_transient(failed("gemini-3.6-flash: 404", "gemini-3.8-flash: ReadTimeout"))
    assert not is_transient(failed("gemini-3.6-flash: 404", "gemini-3.8-flash: 500"))
    assert not is_transient(failed("gemini-3.6-flash: empty response"))


def test_other_errors_are_not_transient():
    assert not is_transient(RuntimeError("Masking failed: personal data is still in the prompt."))
    assert not is_transient(ValueError("boom"))


# --------------------------------------------------
# BACKOFF
# --------------------------------------------------

class FakeGemini:
    """Fails with the given errors, then answers."""

    def __init__(self, *failures):
        self.failures = list(failures)
        self.calls = 0

    def __call__(self, system_prompt, user_prompt):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return "answer"


def test_backoff_schedule():
    assert BACKOFF_SECONDS == [10, 30, 60, 120, 300]


def test_retries_until_gemini_answers():
    waits = []
    gemini = FakeGemini(api_error(429), api_error(503))
    recorder = CloudRecorder(gemini, sleep=waits.append)
    assert recorder("system", "user") == "answer"
    assert waits == [10, 30]
    assert gemini.calls == 3
    assert recorder.retries == 2
    assert recorder.sent == ["system\n\nuser"]


def test_cloud_unavailable_after_every_retry():
    waits = []
    gemini = FakeGemini(*[api_error(504)] * 10)
    recorder = CloudRecorder(gemini, sleep=waits.append)
    with pytest.raises(CloudUnavailable):
        recorder("system", "user")
    assert waits == BACKOFF_SECONDS
    assert gemini.calls == 1 + len(BACKOFF_SECONDS)
    # The text was still sent, so the leakage check sees it.
    assert recorder.sent == ["system\n\nuser"]


def test_permanent_error_is_not_retried():
    waits = []
    recorder = CloudRecorder(FakeGemini(api_error(400)), sleep=waits.append)
    with pytest.raises(GeminiError):
        recorder("system", "user")
    assert waits == []


def test_reset_clears_the_question_state():
    recorder = CloudRecorder(FakeGemini(api_error(429)), sleep=lambda s: None)
    recorder("system", "user")
    recorder.reset()
    assert recorder.sent == [] and recorder.retries == 0


# --------------------------------------------------
# RATE LIMIT
# --------------------------------------------------

class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_rate_limiter_spaces_calls():
    clock = FakeClock()
    limiter = RateLimiter(10, clock=clock, sleep=clock.sleep)   # one call per 6 s
    limiter.wait()
    limiter.wait()
    clock.now += 2
    limiter.wait()
    clock.now += 20
    limiter.wait()
    assert clock.slept == pytest.approx([6.0, 4.0])


def test_rate_limiter_wraps_a_function():
    clock = FakeClock()
    limited = RateLimiter(30, clock=clock, sleep=clock.sleep).wrap(lambda x, y=0: x + y)
    assert limited(1, y=2) == 3
    assert limited(2) == 2
    assert clock.slept == pytest.approx([2.0])


def test_no_rate_limit():
    clock = FakeClock()
    limiter = RateLimiter(0, clock=clock, sleep=clock.sleep)
    for _ in range(5):
        limiter.wait()
    assert clock.slept == []


# --------------------------------------------------
# RESUME
# --------------------------------------------------

def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


ROWS = [
    {"id": "A", "status": "ok"},
    {"id": "B", "status": "cloud_unavailable"},
    {"id": "C", "status": "ok", "fallback_used": True},
    {"id": "D"},   # rows from before the status field
]


def test_resume_reruns_only_cloud_unavailable(tmp_path):
    path = tmp_path / "v5.jsonl"
    write_rows(path, ROWS)
    assert done_ids(path) == {"A", "C", "D"}
    # The old row is removed, so the rerun does not duplicate it.
    remaining = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert remaining == ["A", "C", "D"]


def test_resume_with_redo_fallbacks(tmp_path):
    path = tmp_path / "v5.jsonl"
    write_rows(path, ROWS)
    assert done_ids(path, redo_fallbacks=True) == {"A", "D"}


def test_resume_without_results(tmp_path):
    assert done_ids(tmp_path / "missing.jsonl") == set()


# --------------------------------------------------
# STATS: FAILED CLOUD CALLS
# --------------------------------------------------

def test_stats_counts_and_excludes_failed_cloud_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(stats, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(stats, "JUDGMENTS_FILE", tmp_path / "judgments.jsonl")
    base = {"category": "policy_fact", "language": "en", "split": "tuning",
            "expected_sources": ["a.md"], "rank": 1, "route_correct": True,
            "leakage": False, "final_model": "Cloud (Gemini)", "latency_seconds": 1.0}
    write_rows(tmp_path / "always_cloud.jsonl", [
        {"id": "Q1", "status": "ok", "fallback_used": False, **base},
        {"id": "Q2", "status": "ok", "fallback_used": True,
         **{**base, "final_model": "Local (Ollama)"}},
        {"id": "Q3", "status": "cloud_unavailable", "category": "policy_fact",
         "language": "en", "split": "tuning"},
    ])
    write_rows(tmp_path / "judgments.jsonl", [
        {"config": "always_cloud", "id": "Q1", "verdict": "correct"},
        {"config": "always_cloud", "id": "Q2", "verdict": "incorrect"},
    ])

    results, failures = stats.load_results()
    assert [r["id"] for r in results["always_cloud"]] == ["Q1", "Q2"]
    assert failures["always_cloud"] == {"completed": 2, "fallback": 1, "cloud_unavailable": 1}

    accuracy = stats.metric_row(results["always_cloud"], "accuracy")
    assert (accuracy["n"], accuracy["value"]) == (1, 1.0)       # Q2 (fallback) left out
    route = stats.metric_row(results["always_cloud"], "route_accuracy")
    assert route["n"] == 2                                       # Q3 (no answer) left out


# --------------------------------------------------
# call_with_backoff (shared with scripts/judge.py)
# --------------------------------------------------

def test_call_with_backoff_counts_retries():
    from scripts.eval_runtime import call_with_backoff
    waits, retries = [], []
    gemini = FakeGemini(api_error(503))
    assert call_with_backoff(lambda: gemini("s", "u"), sleep=waits.append,
                             on_retry=lambda: retries.append(1)) == "answer"
    assert waits == [10] and len(retries) == 1


def test_timeouts_of_a_direct_client_call_are_transient():
    class ReadTimeout(Exception):
        pass

    class ConnectError(Exception):
        pass

    assert is_transient(ReadTimeout("timed out"))
    assert is_transient(ConnectError("refused"))


# --------------------------------------------------
# QUOTA USED UP (scripts/judge.py stops at once)
# --------------------------------------------------

def quota_error(status="RESOURCE_EXHAUSTED", message="You exceeded your current quota"):
    return errors.APIError(429, {"error": {"code": 429, "message": message, "status": status}})


def test_quota_exhausted_is_recognised():
    from scripts.eval_runtime import is_quota_exhausted
    assert is_quota_exhausted(quota_error())
    assert is_quota_exhausted(quota_error(status="X", message="Quota exceeded"))
    assert is_quota_exhausted(quota_error(message="x"))          # status RESOURCE_EXHAUSTED
    assert not is_quota_exhausted(api_error(429))                # 429 without quota words
    assert not is_quota_exhausted(api_error(503))


def test_stop_on_quota_raises_without_waiting():
    from scripts.eval_runtime import QuotaExhausted, call_with_backoff
    waits = []
    gemini = FakeGemini(quota_error())
    with pytest.raises(QuotaExhausted):
        call_with_backoff(lambda: gemini("s", "u"), sleep=waits.append, stop_on_quota=True)
    assert waits == [] and gemini.calls == 1


def test_quota_is_retried_without_stop_on_quota():
    from scripts.eval_runtime import call_with_backoff
    waits = []
    gemini = FakeGemini(quota_error())
    assert call_with_backoff(lambda: gemini("s", "u"), sleep=waits.append) == "answer"
    assert waits == [10]
