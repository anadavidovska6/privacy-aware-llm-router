"""
Run the evaluation questions through the system in each configuration.

The configurations are defined in src/config.py (EVAL_CONFIGS) and printed
at the start. Each question runs through the same steps as app.py:
privacy and complexity analysis, retrieval, routing, the local or cloud
answer with cloud fallback, verification and escalation, as switched on
by the configuration.

Every question runs on the full index with all documents of
data/corpus_manifest.csv. split ("tuning" / "held_out") only marks the
documents that were not used while the system was developed; it is kept
in the results so scripts/stats.py can report the two groups separately.

One line per question goes to eval/results/<config>.jsonl. Questions
already in that file are skipped, so a stopped run can be resumed.
A question whose run fails (e.g. Ollama not running) is not written and
is retried on the next run.

Gemini errors never become a local answer here (scripts/eval_runtime.py):
429, 503, 504 and timeouts are retried after 10, 30, 60, 120 and 300 s;
if Gemini still fails, the row is written with status
"cloud_unavailable" and the run goes on. The next run retries only
those rows. Other Gemini errors leave the question unwritten. Requests
to Gemini are limited by --rpm (default 10 per minute).
The local fallback of app.py remains only for failures before Gemini is
called (the masking safety check); such rows have fallback_used = true,
and --redo-fallbacks runs them again.

Leakage is checked on the exact text passed to the Gemini client: a
retrieved chunk labeled confidential that appears in it (verbatim or
with its personal data masked), or personal data (email, EMP-ID, ЕМБГ,
phone, IBAN) that is still unmasked.

The console shows only ids, routes and timings: no question text and no
personal data. The pipeline's own prints are suppressed.

Usage:
    python scripts/run_eval.py --config all
    python scripts/run_eval.py --config v5 --limit 10
    python scripts/run_eval.py --config v0,v1 --only-retrieval
    python scripts/run_eval.py --config all --redo-fallbacks --rpm 5
"""

import argparse
import contextlib
import csv
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cloud_llm, config, rag  # noqa: E402
from src.cloud_llm import MODEL_NAMES as CLOUD_MODEL_NAMES  # noqa: E402
from src.complexity import analyze_complexity  # noqa: E402
from src.embeddings import EMBEDDING_MODEL  # noqa: E402
from src.language import detect_language  # noqa: E402
from src.local_llm import MODEL_NAME as LOCAL_MODEL_NAME  # noqa: E402
from src.masking import mask  # noqa: E402
from src.privacy import detect_pii, find_pii_entities  # noqa: E402
from src.router import (  # noqa: E402
    CLOUD_MODEL, LOCAL_MODEL, NO_MODEL, RoutingDecision, cloud_escalation, route_question,
)
from src.verification import verify_prepared  # noqa: E402
from scripts.eval_metrics import (  # noqa: E402
    RESULTS_DIR, TEST_SET, document_ranks, expected_sources, find_leakage,
    load_test_set, question_rank, route_label,
)
from scripts.eval_runtime import (  # noqa: E402
    BACKOFF_SECONDS, STATUS_CLOUD_UNAVAILABLE, STATUS_OK, CloudRecorder, CloudUnavailable,
    GeminiError, RateLimiter, done_ids,
)

# Retrieval is scored on this many chunks (Hit Rate@5 needs at least 5);
# the system itself uses the first config.TOP_K of them.
RANK_DEPTH = 10

DEFAULT_RPM = 10

# A configuration stops after this many failed questions in a row, or
# after this many questions in a row for which Gemini was unavailable.
MAX_CONSECUTIVE_ERRORS = 5
MAX_CONSECUTIVE_UNAVAILABLE = 3

# Gemini errors are not turned into local answers (see eval_runtime.py).
CLOUD_ERRORS = (CloudUnavailable, GeminiError)


# --------------------------------------------------
# INDEX
# --------------------------------------------------

def check_full_index():
    with rag.MANIFEST_FILE.open(newline="", encoding="utf-8") as f:
        manifest = {row["filename"] for row in csv.DictReader(f)}
    missing = sorted(manifest - set(rag.index_counts()))
    if missing:
        sys.exit(f"The index is missing {len(missing)} document(s) from the manifest "
                 f"({', '.join(missing)}). Index the documents first: python -m src.rag")


def scrub(text: str) -> str:
    """Personal data replaced by placeholders, for error messages and failures."""
    return mask(text, find_pii_entities(text))[0]


# --------------------------------------------------
# ONE QUESTION
# --------------------------------------------------

def top_k(results: dict, k: int) -> dict:
    return {key: [values[0][:k]] for key, values in results.items()}


def retrieval_record(row: dict, retrieved: dict) -> dict:
    sources = [(m or {}).get("source", "") for m in retrieved["metadatas"][0]]
    expected = expected_sources(row)
    ranks = document_ranks(sources, expected)
    return {
        "retrieved": [
            {"id": chunk_id, "source": source,
             "sensitivity": rag.get_chunk_sensitivity(m or {}), "method": method}
            for chunk_id, source, m, method in zip(
                retrieved["ids"][0], sources, retrieved["metadatas"][0], retrieved["methods"][0]
            )
        ],
        "expected_sources": expected,
        "document_ranks": ranks,
        "rank": question_rank(ranks),
    }


def answer_question(row: dict, settings: dict, recorder: CloudRecorder) -> dict:
    question = row["question"]
    start = time.perf_counter()

    privacy_risk = detect_pii(question)["risk_level"]
    complexity = analyze_complexity(question)["complexity_level"]
    language = detect_language(question)

    retrieved = rag.retrieve_documents(question, n_results=RANK_DEPTH,
                                       hybrid=settings["hybrid_retrieval"])
    filtered = rag.filter_results(top_k(retrieved, config.TOP_K))
    metadatas = filtered["metadatas"][0]

    if settings["sensitivity_labels"]:
        sensitivities = [rag.get_chunk_sensitivity(m) for m in metadatas]
    else:
        sensitivities = [config.DEFAULT_SENSITIVITY] * len(metadatas)

    if settings["force_model"] and metadatas:
        model = LOCAL_MODEL if settings["force_model"] == "local" else CLOUD_MODEL
        decision = RoutingDecision(model=model, reason=f"Baseline: every question goes to {model}.")
    else:
        decision = route_question(
            chunk_sensitivities=sensitivities,
            privacy_risk=privacy_risk,
            language=language,
            complexity_level=complexity,
            allow_masked_cloud=settings["masked_cloud"],
            route_mk_to_cloud=settings["route_mk_to_cloud"],
        )

    out = {
        "selected_model": decision.model,
        "selected_route": route_label(decision.model, decision.use_masking),
        "final_model": decision.model,
        "reason": decision.reason,
        "use_masking": decision.use_masking,
        "excluded_confidential": 0,
        "masked_entities": 0,
        "verification_passed": None,
        "verification_failures": [],
        "escalated": False,
        "fallback_used": False,
        "cloud_error": "",
        "relevant_chunk_ids": filtered["ids"][0],
    }

    def ask_cloud(cloud_decision):
        prepared = rag.prepare_prompt(
            question, CLOUD_MODEL, filtered, mask_pii=cloud_decision.use_masking,
            exclude_confidential=settings["sensitivity_labels"],
        )
        return rag.generate_answer(prepared, CLOUD_MODEL), prepared

    def ask_local():
        prepared = rag.prepare_prompt(question, LOCAL_MODEL, filtered,
                                      complexity_level=complexity)
        return rag.generate_answer(prepared, LOCAL_MODEL), prepared

    def record_verification(answer, prepared, prefix=""):
        result = verify_prepared(answer, question, prepared)
        out["verification_passed"] = result.passed
        out["verification_failures"] += [scrub(prefix + f) for f in result.failures]
        return result

    if decision.model == NO_MODEL:
        answer = decision.answer

    elif decision.model == CLOUD_MODEL:
        try:
            answer, prepared = ask_cloud(decision)
            out["excluded_confidential"] = len(prepared["excluded_sources"])
            out["masked_entities"] = len(prepared["mapping"])
            if settings["verify_local"]:
                # As in app.py: cloud answers are checked and recorded only.
                record_verification(answer, prepared)
        except CLOUD_ERRORS:
            raise
        except Exception as error:
            # Failed before Gemini was called (the masking safety check):
            # the system's own local fallback, as in app.py.
            out["cloud_error"] = scrub(f"{type(error).__name__}: {error}")[:300]
            out["fallback_used"] = True
            out["final_model"] = LOCAL_MODEL
            out["use_masking"] = False
            answer, prepared = ask_local()
            if settings["verify_local"]:
                record_verification(answer, prepared)

    else:
        answer, prepared = ask_local()
        if settings["verify_local"]:
            local_result = record_verification(answer, prepared, "local: ")
            escalation = None
            if not local_result.passed and settings["escalate"]:
                escalation = cloud_escalation(
                    chunk_sensitivities=sensitivities,
                    privacy_risk=privacy_risk,
                    allow_masked_cloud=settings["masked_cloud"],
                )
            if escalation is not None:
                try:
                    cloud_answer, cloud_prompt = ask_cloud(escalation)
                except CLOUD_ERRORS:
                    raise
                except Exception as error:
                    out["cloud_error"] = scrub(f"{type(error).__name__}: {error}")[:300]
                else:
                    answer = cloud_answer
                    out.update(
                        escalated=True,
                        final_model=CLOUD_MODEL,
                        use_masking=escalation.use_masking,
                        reason=f"{decision.reason} {escalation.reason}",
                        excluded_confidential=len(cloud_prompt["excluded_sources"]),
                        masked_entities=len(cloud_prompt["mapping"]),
                    )
                    record_verification(answer, cloud_prompt, "cloud: ")

    out["latency_seconds"] = round(time.perf_counter() - start, 2)
    out["answer"] = answer

    confidential = {
        chunk_id: text
        for chunk_id, text, m in zip(retrieved["ids"][0], retrieved["documents"][0],
                                     retrieved["metadatas"][0])
        if rag.get_chunk_sensitivity(m or {}) == "confidential"
    }
    out["cloud_calls"] = len(recorder.sent)
    out["cloud_retries"] = recorder.retries
    out.update(find_leakage(recorder.sent, confidential))
    out.update(retrieval_record(row, retrieved))
    return out


def retrieval_only(row: dict, settings: dict) -> dict:
    start = time.perf_counter()
    retrieved = rag.retrieve_documents(row["question"], n_results=RANK_DEPTH,
                                       hybrid=settings["hybrid_retrieval"])
    return {**retrieval_record(row, retrieved),
            "latency_seconds": round(time.perf_counter() - start, 2)}


# --------------------------------------------------
# RUN
# --------------------------------------------------

def results_file(name: str, only_retrieval: bool) -> Path:
    suffix = ".retrieval.jsonl" if only_retrieval else ".jsonl"
    return RESULTS_DIR / f"{name}{suffix}"


def print_settings(names: list[str], rows: list[dict], rpm: float):
    flags = list(config.EVAL_CONFIGS["v0"])
    print("Configurations (src/config.py EVAL_CONFIGS):")
    print(f"  {'config':<14}" + "".join(f"{flag:>20}" for flag in flags))
    for name in names:
        values = config.EVAL_CONFIGS[name]
        print(f"  {name:<14}" + "".join(f"{str(values[flag]):>20}" for flag in flags))
    print()
    print(f"Local model: {LOCAL_MODEL_NAME}, embeddings: {EMBEDDING_MODEL}, "
          f"cloud models (in order): {', '.join(CLOUD_MODEL_NAMES)}")
    print(f"TOP_K={config.TOP_K}, RANK_DEPTH={RANK_DEPTH}, "
          f"RELEVANCE_THRESHOLD={config.RELEVANCE_THRESHOLD}, "
          f"RELATIVE_MARGIN={config.RELATIVE_MARGIN}, "
          f"LOCAL_MAX_CHUNKS={config.LOCAL_MAX_CHUNKS}/{config.LOCAL_MAX_CHUNKS_COMPLEX}, "
          f"BM25_MIN_SCORE={config.BM25_MIN_SCORE}, BM25_STRONG_SCORE={config.BM25_STRONG_SCORE}")
    print(f"Gemini: at most {rpm:g} requests per minute"
          f"{' (no limit)' if rpm <= 0 else ''}; transient errors retried after "
          f"{', '.join(map(str, BACKOFF_SECONDS))} s, then 'cloud_unavailable'")
    held_out = sum(1 for r in rows if r["split"] == "held_out")
    print(f"Questions: {len(rows)} reviewed ({held_out} held_out), all on the full "
          f"index ({sum(rag.index_counts().values())} chunks)\n")


def run_config(name: str, rows: list[dict], only_retrieval: bool,
               recorder: CloudRecorder, redo_fallbacks: bool = False):
    settings = config.EVAL_CONFIGS[name]
    path = results_file(name, only_retrieval)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(path, redo_fallbacks)
    todo = [r for r in rows if r["id"] not in done]
    print(f"== {name}: {len(done)} done, {len(todo)} to run -> {path}")

    def write(record: dict):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    errors_in_row = unavailable_in_row = 0
    for row in todo:
        recorder.reset()
        base = {
            "id": row["id"], "config": name, "category": row["category"],
            "language": row["language"], "split": row["split"],
            "expected_route": row["expected_route"],
        }
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                if only_retrieval:
                    result = retrieval_only(row, settings)
                else:
                    result = answer_question(row, settings, recorder)
        except CloudUnavailable as error:
            errors_in_row = 0
            unavailable_in_row += 1
            write({**base, "status": STATUS_CLOUD_UNAVAILABLE,
                   "cloud_error": scrub(str(error))[:300], "cloud_retries": recorder.retries,
                   "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            print(f"  {row['id']}: cloud_unavailable after {recorder.retries} retries "
                  "(runs again on the next run)")
            if unavailable_in_row >= MAX_CONSECUTIVE_UNAVAILABLE:
                print(f"  Gemini unavailable for {MAX_CONSECUTIVE_UNAVAILABLE} questions "
                      f"in a row, stopping {name}; run again later to resume")
                return
            continue
        except Exception as error:
            errors_in_row += 1
            print(f"  {row['id']}: FAILED ({type(error).__name__}), not written")
            if errors_in_row >= MAX_CONSECUTIVE_ERRORS:
                print(f"  {MAX_CONSECUTIVE_ERRORS} failures in a row, stopping {name}")
                return
            continue
        errors_in_row = unavailable_in_row = 0

        record = {
            **base,
            "status": STATUS_OK,
            **result,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if not only_retrieval:
            record["route_correct"] = record["selected_route"] == row["expected_route"]

        write(record)

        if only_retrieval:
            print(f"  {row['id']}: rank={record['rank']} {record['latency_seconds']}s")
        else:
            flags = "".join([
                " escalated" if record["escalated"] else "",
                " fallback" if record["fallback_used"] else "",
                f" retries={record['cloud_retries']}" if record["cloud_retries"] else "",
                " LEAK" if record["leakage"] else "",
            ])
            print(f"  {row['id']}: {record['selected_route']} "
                  f"(expected {row['expected_route']}) rank={record['rank']} "
                  f"{record['latency_seconds']}s{flags}")


def parse_configs(value: str) -> list[str]:
    if value == "all":
        return list(config.EVAL_CONFIGS)
    names = [n.strip() for n in value.split(",") if n.strip()]
    unknown = [n for n in names if n not in config.EVAL_CONFIGS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown config(s) {unknown}; choose from {list(config.EVAL_CONFIGS)} or all"
        )
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=parse_configs, default="all",
                        help="a name from EVAL_CONFIGS, several separated by commas, or all")
    parser.add_argument("--limit", type=int, help="run only the first N questions")
    parser.add_argument("--only-retrieval", action="store_true",
                        help="score retrieval only, without routing or LLM calls")
    parser.add_argument("--redo-fallbacks", action="store_true",
                        help="run again the questions where the system answered "
                             "locally after a failure before the Gemini call")
    parser.add_argument("--rpm", type=float, default=DEFAULT_RPM,
                        help=f"maximum Gemini requests per minute (default {DEFAULT_RPM}; "
                             "0 = no limit)")
    parser.add_argument("--test-set", type=Path, default=TEST_SET)
    args = parser.parse_args()
    names = args.config if isinstance(args.config, list) else parse_configs(args.config)

    rows = load_test_set(args.test_set)
    if not rows:
        sys.exit(f"No questions in {args.test_set} have reviewed = ok or fixed.")
    if args.limit:
        rows = rows[:args.limit]

    print_settings(names, rows, args.rpm)

    check_full_index()

    # Every request to Gemini, including those src/cloud_llm.py makes to
    # its fallback models, waits for the rate limiter.
    models = cloud_llm.client.models
    models.generate_content = RateLimiter(args.rpm).wrap(models.generate_content)

    recorder = CloudRecorder(rag.generate_cloud)
    rag.generate_cloud = recorder

    for name in names:
        run_config(name, rows, args.only_retrieval, recorder, args.redo_fallbacks)


if __name__ == "__main__":
    main()
