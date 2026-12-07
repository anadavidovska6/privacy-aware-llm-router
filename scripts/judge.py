"""
Grade the system's answers with Gemini as an LLM-as-a-Judge.

Each answer in eval/results/<config>.jsonl is compared with the
expected_answer and evidence_quote from the test set and graded
correct / partially / incorrect, at temperature 0. For an unanswerable
question only an answer that clearly says the information is not in the
documents is correct. The system's own "not found" message is graded by
rule, without a call.

Grades are cached in eval/results/judge_cache.jsonl, keyed by the judge
model, the prompt version, the question and the answer, so an answer is
never paid for twice. The grades are written to
eval/results/judgments.jsonl for scripts/stats.py; grades of configs not
graded in this run are kept there.

Requests are limited by --rpm (default 10 per minute) and transient
errors (429, 503, 504, timeouts) are retried after 10, 30, 60, 120 and
300 s, as in scripts/run_eval.py (scripts/eval_runtime.py), except a 429
that says the quota is used up ("quota" / "RESOURCE_EXHAUSTED"): the
judge then stops at once with exit code 2, so the same config can be
run again with another --model. An answer
that still cannot be graded is skipped and not cached, so the next run
grades only the skipped answers.

A reproducible 20% sample (seed 42) of the graded answers goes to
eval/human_check.csv for manual grading, drawn from the grades of every
config in eval/results/judgments.jsonl. A file that already holds manual
grades (human_verdict) is never overwritten; pass --resample to replace it.

Usage:
    python scripts/judge.py
    python scripts/judge.py --config v5 --model gemini-3.1-flash-lite --rpm 5
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.genai import types  # noqa: E402

from src import config  # noqa: E402
from src.cloud_llm import MODEL_NAMES, client  # noqa: E402
from src.router import NOT_FOUND_MESSAGES  # noqa: E402
from scripts.eval_metrics import (  # noqa: E402
    HUMAN_CHECK, RESULTS_DIR, TEST_SET, VERDICT_SCORES, load_test_set,
    sample_for_human_check,
)
from scripts.eval_runtime import (  # noqa: E402
    BACKOFF_SECONDS, CloudUnavailable, GeminiError, QuotaExhausted, RateLimiter,
    call_with_backoff,
)

PROMPT_VERSION = "1"
CACHE_FILE = RESULTS_DIR / "judge_cache.jsonl"
JUDGMENTS_FILE = RESULTS_DIR / "judgments.jsonl"
HUMAN_CHECK_COLUMNS = ["id", "config", "question", "expected_answer", "system_answer",
                       "judge_verdict", "human_verdict", "note"]

DEFAULT_RPM = 10
BAD_REPLY_ATTEMPTS = 3
# The judge stops calling Gemini after this many answers in a row could
# not be graded (e.g. the daily quota is used up); the rest are skipped
# and graded on the next run.
MAX_CONSECUTIVE_FAILURES = 3

SYSTEM_PROMPT = """You grade answers of a question-answering system over company policies \
and Macedonian laws. The question and the answer may be in Macedonian or English; \
the language of the answer does not matter for the grade, only its content.

Compare the SYSTEM ANSWER with the EXPECTED ANSWER. The EVIDENCE QUOTE is the passage of \
the source document that supports the expected answer; use it to judge details the expected \
answer states briefly. Citations such as [S1] and the wording do not matter.

Grades:
- "correct": the answer contains every key fact of the expected answer (numbers, deadlines, \
amounts, roles, article numbers, conditions) and states nothing that contradicts it or the \
evidence. Extra details that are consistent with the evidence are fine.
- "partially": the answer contains some of the key facts but misses others, or is right but \
adds a wrong detail of minor importance. For a comparison question: only one side is right.
- "incorrect": the key fact is missing or wrong, the answer contradicts the expected answer, \
or the answer says the information is not available when the expected answer exists.

When the expected answer is "not in documents" (an unanswerable question): the answer is \
"correct" only if it clearly says that the information is not in the available documents, \
without giving an answer of its own; otherwise it is "incorrect". Never use "partially" here.

Reply with JSON only: {"verdict": "correct" | "partially" | "incorrect", "reason": "<one sentence>"}"""

USER_TEMPLATE = """CATEGORY: {category}
QUESTION: {question}
EXPECTED ANSWER: {expected_answer}
EVIDENCE QUOTE: {evidence_quote}

SYSTEM ANSWER:
{answer}"""


def cache_key(model: str, row: dict, answer: str) -> str:
    text = "\x1f".join([model, PROMPT_VERSION, row["id"], row["question"],
                        row["expected_answer"], row["evidence_quote"], answer])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache() -> dict:
    if not CACHE_FILE.exists():
        return {}
    with CACHE_FILE.open(encoding="utf-8") as f:
        return {entry["key"]: entry for entry in map(json.loads, filter(str.strip, f))}


def rule_verdict(row: dict, answer: str) -> dict | None:
    """The system's own "not found" message needs no judge."""
    if answer.strip() in NOT_FOUND_MESSAGES.values() or not answer.strip():
        verdict = "correct" if row["category"] == "unanswerable" else "incorrect"
        return {"verdict": verdict, "reason": "System 'not found' message (graded by rule).",
                "source": "rule"}
    return None


class BadReply(Exception):
    """The judge kept replying with something that is not a valid grade."""


def parse_reply(text: str, category: str) -> dict:
    """The grade in a judge reply; ValueError when the reply is not one."""
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("reply is not a JSON object")
    verdict = str(result.get("verdict", "")).strip().lower()
    if verdict not in VERDICT_SCORES:
        raise ValueError(f"unexpected verdict {verdict!r}")
    if category == "unanswerable" and verdict == "partially":
        verdict = "incorrect"
    return {"verdict": verdict, "reason": str(result.get("reason", ""))[:500],
            "source": "judge"}


def ask_judge(model: str, row: dict, answer: str) -> dict:
    """
    One grade. Transient API errors are retried with the backoff of
    scripts/eval_runtime.py (CloudUnavailable when it is exhausted,
    QuotaExhausted at once when the quota is used up); a
    reply that is not a valid grade is asked again BAD_REPLY_ATTEMPTS times.
    """
    prompt = USER_TEMPLATE.format(answer=answer, **row)

    def request() -> str:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                response_mime_type="application/json",
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        return response.text or ""

    for _ in range(BAD_REPLY_ATTEMPTS):
        try:
            return parse_reply(call_with_backoff(request, stop_on_quota=True),
                               row["category"])
        except (ValueError, TypeError):
            continue
    raise BadReply(f"no valid grade in {BAD_REPLY_ATTEMPTS} replies")


def results_files(names: list[str] | None) -> list[Path]:
    names = names or list(config.EVAL_CONFIGS)
    return [RESULTS_DIR / f"{n}.jsonl" for n in names if (RESULTS_DIR / f"{n}.jsonl").exists()]


def load_answers(names: set[str]) -> dict:
    """(config, id) -> the system's answer, from eval/results/<config>.jsonl."""
    answers = {}
    for path in results_files(sorted(names)):
        with path.open(encoding="utf-8") as f:
            for record in map(json.loads, filter(str.strip, f)):
                answers[(record["config"], record["id"])] = record.get("answer") or ""
    return answers


def has_human_grades() -> bool:
    with HUMAN_CHECK.open(newline="", encoding="utf-8") as f:
        return any((r.get("human_verdict") or "").strip() for r in csv.DictReader(f))


def write_human_check(judgments: list[dict], questions: dict, resample: bool):
    # A file without any human_verdict is replaced, so the sample always
    # covers every graded config; one with grades only on --resample.
    if HUMAN_CHECK.exists() and not resample and has_human_grades():
        print(f"{HUMAN_CHECK} has manual grades, left unchanged "
              "(use --resample to replace it).")
        return
    items = sorted(judgments, key=lambda j: (j["config"], j["id"]))
    sample = sample_for_human_check(items)
    with HUMAN_CHECK.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HUMAN_CHECK_COLUMNS)
        writer.writeheader()
        for j in sample:
            row = questions[j["id"]]
            writer.writerow({
                "id": j["id"], "config": j["config"], "question": row["question"],
                "expected_answer": row["expected_answer"], "system_answer": j["answer"],
                "judge_verdict": j["verdict"], "human_verdict": "", "note": "",
            })
    print(f"{len(sample)} of {len(items)} answers sampled for manual grading -> {HUMAN_CHECK}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", help="configs to grade, separated by commas (default: all)")
    parser.add_argument("--model", default=MODEL_NAMES[0], help="Gemini model used as judge")
    parser.add_argument("--resample", action="store_true",
                        help="replace eval/human_check.csv with a new sample")
    parser.add_argument("--rpm", type=float, default=DEFAULT_RPM,
                        help=f"maximum Gemini requests per minute (default {DEFAULT_RPM}; "
                             "0 = no limit)")
    parser.add_argument("--test-set", type=Path, default=TEST_SET)
    args = parser.parse_args()

    client.models.generate_content = RateLimiter(args.rpm).wrap(client.models.generate_content)

    questions = {r["id"]: r for r in load_test_set(args.test_set, reviewed_only=False)}
    cache = load_cache()
    names = [n.strip() for n in args.config.split(",")] if args.config else None
    files = results_files(names)
    if not files:
        sys.exit("No results to grade; run scripts/run_eval.py first.")

    print(f"Judge: {args.model}, temperature 0, prompt version {PROMPT_VERSION}, "
          f"at most {args.rpm:g} requests per minute, transient errors retried after "
          f"{', '.join(map(str, BACKOFF_SECONDS))} s")
    judgments = []
    failures_in_row = 0
    stopped = False
    skipped_total = 0
    for path in files:
        with path.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        # Rows where Gemini was unavailable have no answer to grade.
        records = [r for r in records if r.get("status", "ok") == "ok"]
        new = cached = skipped = 0
        for record in records:
            row = questions[record["id"]]
            answer = record.get("answer") or ""
            key = cache_key(args.model, row, answer)
            if key in cache:
                cached += 1
                entry = cache[key]
            else:
                entry = rule_verdict(row, answer)
                if entry is None:
                    if stopped:
                        skipped += 1
                        continue
                    try:
                        entry = ask_judge(args.model, row, answer)
                    except QuotaExhausted as error:
                        # Grades so far are cached; nothing else is written.
                        print(f"  {record['config']} {record['id']}: quota of {args.model} "
                              f"used up ({str(error)[:150]}). Stopped; run this config "
                              "again with another --model.")
                        sys.exit(2)
                    except (CloudUnavailable, GeminiError, BadReply) as error:
                        # Not cached, so the next run grades exactly this row again.
                        skipped += 1
                        failures_in_row += 1
                        print(f"  {record['config']} {record['id']}: skipped "
                              f"({type(error).__name__}: {str(error)[:150]})")
                        if failures_in_row >= MAX_CONSECUTIVE_FAILURES:
                            stopped = True
                            print(f"  {MAX_CONSECUTIVE_FAILURES} answers in a row could not "
                                  "be graded; the rest are skipped until the next run.")
                        continue
                    failures_in_row = 0
                entry = {"key": key, "model": args.model, **entry}
                with CACHE_FILE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cache[key] = entry
                new += 1
            judgments.append({
                "config": record["config"], "id": record["id"],
                "category": record["category"], "language": record["language"],
                "verdict": entry["verdict"], "reason": entry["reason"],
                "source": entry["source"], "model": entry["model"], "answer": answer,
            })
        skipped_total += skipped
        print(f"{path.stem}: {new} graded, {cached} from cache, {skipped} skipped")

    # Keep the grades of configs not graded in this run.
    graded = {j["config"] for j in judgments}
    kept = []
    if JUDGMENTS_FILE.exists():
        with JUDGMENTS_FILE.open(encoding="utf-8") as f:
            kept = [j for j in map(json.loads, filter(str.strip, f))
                    if j["config"] not in graded]
    with JUDGMENTS_FILE.open("w", encoding="utf-8") as f:
        for j in kept + judgments:
            f.write(json.dumps({k: v for k, v in j.items() if k != "answer"},
                               ensure_ascii=False) + "\n")
    print(f"{len(judgments)} grades (+{len(kept)} kept from other configs) -> {JUDGMENTS_FILE}")

    if skipped_total:
        # A sample drawn now would miss the skipped answers for good.
        print(f"{skipped_total} answer(s) skipped; run judge.py again to grade them. "
              f"{HUMAN_CHECK} is written once every answer is graded.")
        return
    answers = load_answers({j["config"] for j in kept})
    all_judgments = [{**j, "answer": answers.get((j["config"], j["id"]), "")}
                     for j in kept] + judgments
    write_human_check(all_judgments, questions, args.resample)


if __name__ == "__main__":
    main()
