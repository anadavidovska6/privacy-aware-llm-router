"""
How scripts/run_eval.py calls Gemini, and how it resumes a run.

In the evaluation a Gemini error must not turn into a local answer: the
result would then measure the API's availability, not the configuration.
So, unlike app.py:

- a transient error (429, 503, 504, a timeout) is retried with
  exponential backoff (BACKOFF_SECONDS);
- if every retry fails, CloudUnavailable is raised and the question is
  recorded with status "cloud_unavailable"; the next run retries only
  those rows;
- any other Gemini error (bad request, wrong key) raises GeminiError and
  the question is not recorded at all.

RateLimiter keeps the requests to Gemini under a given number per minute.
It wraps the client's generate_content, so every request counts,
including those src/cloud_llm.py makes to its fallback models.

Kept free of Chroma and of the Gemini client, so it can be tested alone.
"""

import json
import re
import time
from pathlib import Path

from google.genai import errors

BACKOFF_SECONDS = [10, 30, 60, 120, 300]
TRANSIENT_CODES = {429, 503, 504}

STATUS_OK = "ok"
STATUS_CLOUD_UNAVAILABLE = "cloud_unavailable"

# src/cloud_llm.py raises "All Gemini models failed (model: 504; model: ReadTimeout)".
ALL_MODELS_FAILED = "All Gemini models failed"
FAILURE = re.compile(r"[\w.\-]+: ([^;)]+)")


class CloudUnavailable(Exception):
    """Gemini kept failing with transient errors after every retry."""


class GeminiError(Exception):
    """Gemini failed with an error that waiting will not fix."""


class QuotaExhausted(Exception):
    """HTTP 429 with "quota" or "RESOURCE_EXHAUSTED": the model's quota is used up."""


def is_quota_exhausted(error: Exception) -> bool:
    """True for a 429 whose message mentions "quota" or "RESOURCE_EXHAUSTED"."""
    if getattr(error, "code", None) != 429:
        return False
    text = f"{getattr(error, 'status', '') or ''} {error}"
    return "quota" in text.lower() or "RESOURCE_EXHAUSTED" in text


def is_transient(error: Exception) -> bool:
    """
    True for errors worth waiting for: HTTP 429, 503 and 504, timeouts
    and network errors. For the error src/cloud_llm.py raises after
    trying every model, True when at least one model failed that way.
    """
    if isinstance(error, errors.APIError):
        return getattr(error, "code", None) in TRANSIENT_CODES
    if any(word in type(error).__name__ for word in ("Timeout", "Connect", "Network")):
        return True   # httpx errors of a direct client call
    message = str(error)
    if not message.startswith(ALL_MODELS_FAILED):
        return False
    for failure in FAILURE.findall(message):
        failure = failure.strip()
        if failure.isdigit():
            if int(failure) in TRANSIENT_CODES:
                return True
        elif failure != "empty response":
            return True   # ReadTimeout, ConnectError, ...
    return False


class RateLimiter:
    """At most rpm calls per minute, evenly spaced; rpm <= 0 means no limit."""

    def __init__(self, rpm: float, clock=time.monotonic, sleep=time.sleep):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.clock = clock
        self.sleep = sleep
        self.next_allowed = None

    def wait(self):
        if not self.interval:
            return
        now = self.clock()
        if self.next_allowed is not None and now < self.next_allowed:
            self.sleep(self.next_allowed - now)
            now = self.next_allowed
        self.next_allowed = now + self.interval

    def wrap(self, function):
        """function, called only after wait()."""
        def limited(*args, **kwargs):
            self.wait()
            return function(*args, **kwargs)
        return limited


def call_with_backoff(function, backoff=BACKOFF_SECONDS, sleep=time.sleep,
                      on_retry=None, stop_on_quota=False):
    """
    function(), retried after each wait in backoff while it fails with a
    transient error. Raises CloudUnavailable when every attempt failed
    that way, GeminiError at once for any other error. on_retry() is
    called before each retry. With stop_on_quota, a 429 that says the
    quota is used up raises QuotaExhausted at once instead of waiting.
    """
    last_error = None
    for wait in [0] + list(backoff):
        if wait:
            if on_retry:
                on_retry()
            sleep(wait)
        try:
            return function()
        except Exception as error:
            if stop_on_quota and is_quota_exhausted(error):
                raise QuotaExhausted(describe(error)) from error
            if not is_transient(error):
                raise GeminiError(describe(error)) from error
            last_error = error
    raise CloudUnavailable(describe(last_error)) from last_error


class CloudRecorder:
    """
    Stands in for rag.generate_cloud: keeps every text sent to Gemini (for
    the leakage check) and retries transient errors with backoff.
    """

    def __init__(self, generate, backoff=BACKOFF_SECONDS, sleep=time.sleep):
        self.generate = generate
        self.backoff = list(backoff)
        self.sleep = sleep
        self.sent: list[str] = []
        self.retries = 0

    def reset(self):
        self.sent = []
        self.retries = 0

    def _count_retry(self):
        self.retries += 1

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        # Recorded before the call: a request that fails has still left the machine.
        self.sent.append(f"{system_prompt}\n\n{user_prompt}")
        return call_with_backoff(
            lambda: self.generate(system_prompt, user_prompt),
            self.backoff, self.sleep, self._count_retry,
        )


def describe(error: Exception) -> str:
    """Error type, code and the start of the message; prompts never appear in it."""
    code = getattr(error, "code", None)
    text = f"{type(error).__name__}" + (f" {code}" if code else "")
    return f"{text}: {str(error)[:200]}"


# --------------------------------------------------
# RESUME
# --------------------------------------------------

def done_ids(path: Path, redo_fallbacks: bool = False) -> set[str]:
    """
    Ids already in the results file, which the next run skips. Rows with
    status "cloud_unavailable" are removed from the file, so exactly
    those questions run again. With redo_fallbacks, rows where the system
    answered locally after a cloud failure are removed as well.
    """
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    def keep(record: dict) -> bool:
        if record.get("status", STATUS_OK) == STATUS_CLOUD_UNAVAILABLE:
            return False
        return not (redo_fallbacks and record.get("fallback_used"))

    kept = [line for line in lines if keep(json.loads(line))]
    if len(kept) < len(lines):
        print(f"  {len(lines) - len(kept)} row(s) to run again in {path.name}")
        path.write_text("".join(kept), encoding="utf-8")
    return {json.loads(line)["id"] for line in kept}
