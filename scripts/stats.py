"""
Summarize the evaluation results, per configuration and also by
category, language and split (tuning vs. held_out documents):

- Hit Rate@1, Hit Rate@5 and MRR of the expected document (questions
  with a source; a comparison question counts once both documents are
  retrieved);
- accuracy from the judge (correct = 1, partially = 0.5, incorrect = 0),
  without answers given locally after a failed cloud call;
- the number of fallback and cloud_unavailable rows per configuration
  (cloud_unavailable rows have no answer and count in no other metric);
- route accuracy against expected_route, leakage rate, share of answers
  given by the local and the cloud model (after fallback and escalation),
  mean and median latency;
- 95% percentile bootstrap intervals (10000 resamples, seed 42);
- exact McNemar tests for v0->v1, ..., v4->v5 and v5 against
  always_local and always_cloud, on answer correctness (correct only),
  route accuracy and leakage, with the Holm-Bonferroni correction within
  each outcome;
- agreement and Cohen's kappa between the judge and the manual grades in
  eval/human_check.csv, once human_verdict is filled in.

Reads eval/results/<config>.jsonl (or <config>.retrieval.jsonl when only
retrieval was run) and eval/results/judgments.jsonl.
Writes eval/results/summary.csv and eval/results/tables.md.

Usage:
    python scripts/stats.py
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.router import CLOUD_MODEL, LOCAL_MODEL  # noqa: E402
from scripts.eval_metrics import (  # noqa: E402
    HUMAN_CHECK, RESULTS_DIR, VERDICT_SCORES, agreement, bootstrap_ci, cohen_kappa,
    hit_at_k, holm_bonferroni, mcnemar_exact, reciprocal_rank,
)
from scripts.eval_runtime import STATUS_CLOUD_UNAVAILABLE, STATUS_OK  # noqa: E402

SUMMARY_FILE = RESULTS_DIR / "summary.csv"
TABLES_FILE = RESULTS_DIR / "tables.md"
JUDGMENTS_FILE = RESULTS_DIR / "judgments.jsonl"

CATEGORIES = ["policy_fact", "law_fact", "comparison", "confidential", "pii",
              "held_out", "unanswerable"]
LANGUAGES = ["mk", "en"]
# Documents used while the system was developed vs. documents it never saw
# then. Unanswerable questions have no source document and no split.
SPLITS = ["tuning", "held_out"]

def graded(record: dict) -> bool:
    """
    The answer counts for accuracy: it was graded, and it is not a local
    answer given because the cloud call failed (that would measure the
    API, not the configuration).
    """
    return bool(record.get("verdict")) and not record.get("fallback_used")


# metric -> (label in the tables, statistic, per-question value)
METRICS = {
    "hit_at_1": ("Hit Rate@1", np.mean,
                 lambda r: hit_at_k(r["rank"], 1) if r.get("expected_sources") else None),
    "hit_at_5": ("Hit Rate@5", np.mean,
                 lambda r: hit_at_k(r["rank"], 5) if r.get("expected_sources") else None),
    "mrr": ("MRR", np.mean,
            lambda r: reciprocal_rank(r["rank"]) if r.get("expected_sources") else None),
    "accuracy": ("Точност", np.mean,
                 lambda r: VERDICT_SCORES[r["verdict"]] if graded(r) else None),
    "route_accuracy": ("Точност на рутата", np.mean,
                       lambda r: float(r["route_correct"]) if "route_correct" in r else None),
    "leakage_rate": ("Leakage", np.mean,
                     lambda r: float(r["leakage"]) if "leakage" in r else None),
    "pct_local": ("% локално", np.mean,
                  lambda r: float(r["final_model"] == LOCAL_MODEL) if "final_model" in r else None),
    "pct_cloud": ("% cloud", np.mean,
                  lambda r: float(r["final_model"] == CLOUD_MODEL) if "final_model" in r else None),
    "latency_mean": ("Latency, просек (s)", np.mean,
                     lambda r: r["latency_seconds"] if "final_model" in r else None),
    "latency_median": ("Latency, медијана (s)", np.median,
                       lambda r: r["latency_seconds"] if "final_model" in r else None),
}
PROPORTIONS = {"hit_at_1", "hit_at_5", "mrr", "accuracy", "route_accuracy",
               "leakage_rate", "pct_local", "pct_cloud"}

# McNemar outcome -> (label, per-question value)
OUTCOMES = {
    "correct": ("Точен одговор (само correct)",
                lambda r: r["verdict"] == "correct" if graded(r) else None),
    "route_correct": ("Точна рута", lambda r: r.get("route_correct")),
    "leakage": ("Leakage", lambda r: r.get("leakage")),
}


# --------------------------------------------------
# LOADING
# --------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_results() -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """
    (results, cloud_failures). results holds the completed rows of each
    configuration; rows with status "cloud_unavailable" have no answer
    and are only counted in cloud_failures, with the fallback rows.
    """
    judgments = {}
    if JUDGMENTS_FILE.exists():
        judgments = {(j["config"], j["id"]): j["verdict"] for j in read_jsonl(JUDGMENTS_FILE)}

    results, cloud_failures = {}, {}
    for name in config.EVAL_CONFIGS:
        path = RESULTS_DIR / f"{name}.jsonl"
        if not path.exists():
            path = RESULTS_DIR / f"{name}.retrieval.jsonl"
        if not path.exists():
            continue
        records = read_jsonl(path)
        completed = [r for r in records if r.get("status", STATUS_OK) == STATUS_OK]
        for r in completed:
            r["verdict"] = judgments.get((name, r["id"]))
        results[name] = completed
        cloud_failures[name] = {
            "completed": len(completed),
            "fallback": sum(1 for r in completed if r.get("fallback_used")),
            "cloud_unavailable": sum(
                1 for r in records if r.get("status") == STATUS_CLOUD_UNAVAILABLE
            ),
        }
    return results, cloud_failures


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def metric_row(records: list[dict], metric: str) -> dict:
    _, statistic, value = METRICS[metric]
    values = [v for v in map(value, records) if v is not None]
    if not values:
        return {"n": 0, "value": math.nan, "ci_low": math.nan, "ci_high": math.nan}
    low, high = bootstrap_ci(values, statistic)
    return {"n": len(values), "value": float(statistic(np.asarray(values, dtype=float))),
            "ci_low": low, "ci_high": high}


def groups(records: list[dict]):
    yield "all", "all", records
    for category in CATEGORIES:
        yield "category", category, [r for r in records if r["category"] == category]
    for language in LANGUAGES:
        yield "language", language, [r for r in records if r["language"] == language]
    for split in SPLITS:
        yield "split", split, [r for r in records if r.get("split") == split]


def summarize(results: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for name, records in results.items():
        for group, value, subset in groups(records):
            for metric in METRICS:
                rows.append({"config": name, "group": group, "group_value": value,
                             "metric": metric, **metric_row(subset, metric)})
    return rows


def mcnemar_tests(results: dict[str, list[dict]]) -> list[dict]:
    versions = [f"v{i}" for i in range(6)]
    pairs = list(zip(versions, versions[1:])) + [("v5", "always_local"), ("v5", "always_cloud")]
    tests = []
    for outcome, (label, value) in OUTCOMES.items():
        family = []
        for a, b in pairs:
            if a not in results or b not in results:
                continue
            by_id_a = {r["id"]: value(r) for r in results[a]}
            by_id_b = {r["id"]: value(r) for r in results[b]}
            ids = sorted(i for i in by_id_a
                         if i in by_id_b and by_id_a[i] is not None and by_id_b[i] is not None)
            if not ids:
                continue
            test = mcnemar_exact([bool(by_id_a[i]) for i in ids], [bool(by_id_b[i]) for i in ids])
            family.append({"outcome": outcome, "label": label, "a": a, "b": b, **test})
        for test, p_holm in zip(family, holm_bonferroni([t["p"] for t in family])):
            test["p_holm"] = p_holm
        tests += family
    return tests


def human_agreement() -> dict | None:
    if not HUMAN_CHECK.exists():
        return None
    with HUMAN_CHECK.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["human_verdict"].strip()]
    rows = [r for r in rows if r["human_verdict"].strip().lower() in VERDICT_SCORES]
    if not rows:
        return None
    judge = [r["judge_verdict"].strip().lower() for r in rows]
    human = [r["human_verdict"].strip().lower() for r in rows]
    return {"n": len(rows), "agreement": agreement(judge, human),
            "kappa": cohen_kappa(judge, human)}


# --------------------------------------------------
# OUTPUT
# --------------------------------------------------

def fmt(row: dict, metric: str) -> str:
    if not row or row["n"] == 0:
        return "–"
    if metric in PROPORTIONS:
        scale, digits = 100, 1
        if metric == "mrr":
            scale, digits = 1, 3
    else:
        scale, digits = 1, 1
    v, lo, hi = (row[k] * scale for k in ("value", "ci_low", "ci_high"))
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def write_tables(results, cloud_failures, summary, tests, human) -> str:
    index = {(r["config"], r["group"], r["group_value"], r["metric"]): r for r in summary}
    names = list(results)
    flags = list(config.EVAL_CONFIGS["v0"])
    out = ["# Резултати од евалуацијата", ""]

    out += ["## Конфигурации", "",
            markdown_table(["Конфигурација"] + flags,
                           [[n] + [str(config.EVAL_CONFIGS[n][f]) for f in flags] for n in names]),
            ""]

    out += ["## Главни резултати", "",
            "Вредности во %, освен MRR и latency; во загради 95% bootstrap интервал на доверба. "
            "Hit Rate и MRR се пресметани само за прашањата со изворен документ.", ""]
    main_metrics = list(METRICS)
    out += [markdown_table(
        ["Конфигурација", "n"] + [METRICS[m][0] for m in main_metrics],
        [[n, str(len(results[n]))] + [fmt(index.get((n, "all", "all", m)), m) for m in main_metrics]
         for n in names]), ""]

    out += ["## Неуспешни повици кон cloud", "",
            "fallback: системот одговорил локално затоа што cloud повикот не успеал пред "
            "праќањето (безбедносна проверка на маскирањето); cloud_unavailable: Gemini не "
            "одговорил ни по сите повторувања (10, 30, 60, 120, 300 s). Двата вида се "
            "исклучени од точноста; редовите cloud_unavailable се исклучени од сите метрики.",
            ""]
    out += [markdown_table(
        ["Конфигурација", "Завршени", "fallback", "cloud_unavailable"],
        [[n, str(cloud_failures[n]["completed"]), str(cloud_failures[n]["fallback"]),
          str(cloud_failures[n]["cloud_unavailable"])] for n in names]), ""]

    for metric in ("accuracy", "route_accuracy", "hit_at_5", "leakage_rate"):
        label = METRICS[metric][0]
        out += [f"## {label} по категорија (%)", "",
                markdown_table(["Конфигурација"] + CATEGORIES,
                               [[n] + [fmt(index.get((n, "category", c, metric)), metric)
                                       for c in CATEGORIES] for n in names]), ""]

    out += ["## По јазик (%)", ""]
    header = ["Конфигурација"] + [f"{METRICS[m][0]} ({lang})"
                                  for m in ("accuracy", "route_accuracy", "hit_at_5")
                                  for lang in LANGUAGES]
    out += [markdown_table(header, [
        [n] + [fmt(index.get((n, "language", lang, m)), m)
               for m in ("accuracy", "route_accuracy", "hit_at_5") for lang in LANGUAGES]
        for n in names]), ""]

    split_metrics = ("accuracy", "hit_at_1", "hit_at_5", "mrr", "route_accuracy")
    out += ["## Tuning наспроти held_out", "",
            "tuning: прашања за документите користени при развојот на системот; held_out: "
            "прашања за документите што не се користени при развојот. Сите прашања се "
            "пуштени на истиот индекс со сите документи; прашањата без извор "
            "(unanswerable) не се во ниту една група.", ""]
    header = ["Конфигурација"] + [f"{METRICS[m][0]} ({split})"
                                  for m in split_metrics for split in SPLITS]
    out += [markdown_table(header, [
        [n] + [fmt(index.get((n, "split", split, m)), m)
               for m in split_metrics for split in SPLITS]
        for n in names]), ""]

    out += ["## McNemar тестови", "",
            "Егзактен (биномен) McNemar тест на паровите прашања; „само A“ / „само B“ се "
            "прашањата каде исходот е точен само во едната конфигурација. p (Holm) е "
            "коригирано со Holm-Bonferroni во рамките на секој исход.", ""]
    out += [markdown_table(
        ["Исход", "A", "B", "n", "само A", "само B", "p", "p (Holm)", "Значајно (0.05)"],
        [[t["label"], t["a"], t["b"], str(t["n"]), str(t["only_a"]), str(t["only_b"]),
          f"{t['p']:.4f}", f"{t['p_holm']:.4f}", "да" if t["p_holm"] < 0.05 else "не"]
         for t in tests]) if tests else "Нема доволно резултати за споредба.", ""]

    out += ["## Согласност судија – човек", ""]
    if human:
        out += [markdown_table(["n", "Согласност", "Cohen's kappa"],
                               [[str(human["n"]), f"{human['agreement'] * 100:.1f}%",
                                 f"{human['kappa']:.3f}"]]), ""]
    else:
        out += ["human_verdict во eval/human_check.csv сè уште не е пополнет.", ""]

    return "\n".join(out)


def main():
    results, cloud_failures = load_results()
    if not results and not any(cloud_failures.values()):
        sys.exit("No results in eval/results/; run scripts/run_eval.py first.")

    summary = summarize(results)
    for name, counts in cloud_failures.items():
        for key in ("fallback", "cloud_unavailable"):
            summary.append({"config": name, "group": "all", "group_value": "all",
                            "metric": f"{key}_count", "n": counts["completed"]
                            + counts["cloud_unavailable"], "value": counts[key],
                            "ci_low": "", "ci_high": ""})
    tests = mcnemar_tests(results)
    human = human_agreement()

    with SUMMARY_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "group", "group_value", "metric",
                                               "n", "value", "ci_low", "ci_high"])
        writer.writeheader()
        writer.writerows(summary)
    TABLES_FILE.write_text(write_tables(results, cloud_failures, summary, tests, human), encoding="utf-8")

    print(f"{len(results)} configuration(s): {', '.join(results)}")
    for name, counts in cloud_failures.items():
        if counts["fallback"] or counts["cloud_unavailable"]:
            print(f"  {name}: {counts['fallback']} fallback, "
                  f"{counts['cloud_unavailable']} cloud_unavailable (excluded from accuracy)")
    if human:
        print(f"Judge vs human: n={human['n']}, agreement={human['agreement']:.3f}, "
              f"kappa={human['kappa']:.3f}")
    print(f"-> {SUMMARY_FILE}\n-> {TABLES_FILE}")


if __name__ == "__main__":
    main()
