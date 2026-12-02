import csv
import json
from pathlib import Path

import pytest

import scripts.eval_view as ev
from src.router import CLOUD_MODEL, LOCAL_MODEL

PII_EMAIL = "ana.petreska@example.com"


def row(id_, config, category="policy_fact", language="en", split="tuning", **extra):
    base = {
        "id": id_, "config": config, "category": category, "language": language,
        "split": split, "expected_route": "Cloud", "status": "ok",
        "selected_route": "Cloud", "final_model": CLOUD_MODEL, "route_correct": True,
        "use_masking": False, "masked_entities": 0, "excluded_confidential": 0,
        "leakage": False, "leaked_confidential_chunks": [], "leaked_pii_types": [],
        "fallback_used": False, "escalated": False, "cloud_retries": 0,
        "expected_sources": ["a.md"], "rank": 1, "latency_seconds": 2.0,
        "answer": "An answer [S1].",
    }
    base.update(extra)
    return base


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    rows = {
        "v0": [row("PF01", "v0", rank=3, final_model=LOCAL_MODEL, selected_route="Local"),
               row("PI01", "v0", category="pii", language="mk", final_model=LOCAL_MODEL,
                   answer=f"Write to {PII_EMAIL}.")],
        "v5": [row("PF01", "v5"),
               row("PI01", "v5", category="pii", language="mk", use_masking=True,
                   masked_entities=2, selected_route="Cloud+masking"),
               row("HO01", "v5", category="held_out", split="held_out", rank=None,
                   fallback_used=True, final_model=LOCAL_MODEL)],
        "always_cloud": [
            row("PF01", "always_cloud", leakage=True, leaked_pii_types=["email"]),
            row("PI01", "always_cloud", category="pii", language="mk", leakage=True,
                leaked_confidential_chunks=["c1"], excluded_confidential=0),
            {"id": "UA01", "config": "always_cloud", "category": "unanswerable",
             "language": "en", "split": "", "expected_route": "NoAnswer",
             "status": "cloud_unavailable", "cloud_retries": 5},
        ],
    }
    for name, records in rows.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    judgments = [
        {"config": "v0", "id": "PF01", "verdict": "partially", "reason": "r"},
        {"config": "v0", "id": "PI01", "verdict": "incorrect", "reason": PII_EMAIL},
        {"config": "v5", "id": "PF01", "verdict": "correct", "reason": "r"},
        {"config": "v5", "id": "PI01", "verdict": "correct", "reason": "r"},
        {"config": "v5", "id": "HO01", "verdict": "incorrect", "reason": "r"},
        {"config": "always_cloud", "id": "PF01", "verdict": "correct", "reason": "r"},
        {"config": "always_cloud", "id": "PI01", "verdict": "correct", "reason": "r"},
    ]
    (tmp_path / "judgments.jsonl").write_text(
        "".join(json.dumps(j) + "\n" for j in judgments), encoding="utf-8")

    human = tmp_path / "human_check.csv"
    with human.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "config", "question", "expected_answer",
                                               "system_answer", "judge_verdict",
                                               "human_verdict", "note"])
        writer.writeheader()
        writer.writerow({"id": "PF01", "config": "v5", "judge_verdict": "correct",
                         "human_verdict": "correct"})
        writer.writerow({"id": "PI01", "config": "v0", "judge_verdict": "incorrect",
                         "human_verdict": "partially"})
        writer.writerow({"id": "PF01", "config": "v0", "judge_verdict": "partially",
                         "human_verdict": ""})

    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ev, "SUMMARY_FILE", tmp_path / "summary.csv")
    monkeypatch.setattr(ev, "HUMAN_CHECK", human)
    return tmp_path


def test_load_records_joins_grades(results_dir):
    records = ev.load_records()
    assert len(records) == 8
    by_key = {(r["config"], r["id"]): r for r in records}
    assert by_key[("v5", "PF01")]["verdict"] == "correct"
    assert by_key[("always_cloud", "UA01")]["verdict"] is None
    assert ev.load_summary() is None


def test_filter_records(results_dir):
    records = ev.load_records()
    picked = ev.filter_records(records, ["v5"], ["pii", "policy_fact"], ["mk", "en"],
                               ["tuning", "held_out", ""])
    assert sorted(r["id"] for r in picked) == ["PF01", "PI01"]
    unanswerable = ev.filter_records(records, ev.CONFIGS, ["unanswerable"], ["en"], [""])
    assert [r["id"] for r in unanswerable] == ["UA01"]


def test_completed_excludes_cloud_unavailable(results_dir):
    results = ev.completed_by_config(ev.load_records())
    assert list(results) == ["v0", "v5", "always_cloud"]
    assert [r["id"] for r in results["always_cloud"]] == ["PF01", "PI01"]


def test_metric_frame_matches_stats(results_dir):
    results = ev.completed_by_config(ev.load_records())
    frame = ev.metric_frame(results, ["accuracy", "hit_at_1"]).set_index(["config", "metric"])
    # v5: HO01 is a fallback, so only PF01 and PI01 count: both correct.
    assert frame.loc[("v5", "accuracy"), "value"] == 1.0
    assert frame.loc[("v5", "accuracy"), "n"] == 2
    assert frame.loc[("v0", "accuracy"), "value"] == 0.25
    assert frame.loc[("v5", "hit_at_1"), "value"] == pytest.approx(2 / 3)


def test_grouped_metric_frame(results_dir):
    results = ev.completed_by_config(ev.load_records())
    frame = ev.grouped_metric_frame(results, "hit_at_1", "split", ["tuning", "held_out"])
    v5 = frame[frame["config"] == "v5"].set_index("group")
    assert v5.loc["tuning", "value"] == 1.0
    assert v5.loc["held_out", "value"] == 0.0


def test_failure_and_privacy_counts(results_dir):
    records = ev.load_records()
    failures = ev.failure_frame(records).set_index("config")
    assert failures.loc["v5"].to_dict() == {"completed": 2, "fallback": 1,
                                            "cloud_unavailable": 0, "retries": 0}
    assert failures.loc["always_cloud", "cloud_unavailable"] == 1
    assert failures.loc["always_cloud", "retries"] == 5

    privacy = ev.privacy_frame(ev.completed_by_config(records)).set_index("config")
    assert privacy.loc["always_cloud", "leaked_confidential"] == 1
    assert privacy.loc["always_cloud", "leaked_pii"] == 1
    assert privacy.loc["v5", "masked_entities"] == 2
    assert privacy.loc["v5", "masked_questions"] == 1


def test_human_agreement_uses_only_graded_selected_rows(results_dir):
    records = ev.load_records()
    human = ev.load_human_check()
    result = ev.human_agreement(human, records)
    assert result["n"] == 2
    assert result["agreement"] == 0.5
    only_v5 = ev.human_agreement(human, [r for r in records if r["config"] == "v5"])
    assert only_v5["n"] == 1 and only_v5["agreement"] == 1.0
    assert ev.human_agreement(None, records) is None


def test_scrub_hides_personal_data():
    assert PII_EMAIL not in ev.scrub(f"Write to {PII_EMAIL}.")
    assert "[EMAIL_1]" in ev.scrub(f"Write to {PII_EMAIL}.")
    assert ev.scrub(None) == ""


def test_charts_build(results_dir):
    records = ev.load_records()
    results = ev.completed_by_config(records)
    frame = ev.metric_frame(results, list(ev.stats.METRICS))
    by_category = ev.grouped_metric_frame(results, "accuracy", "category", ["policy_fact", "pii"])
    figures = [
        ev.bar_by_config(frame, "accuracy", "t"),
        ev.heatmap(by_category, list(results), ["policy_fact", "pii"], ev.CATEGORY_LABELS, "t"),
        ev.grouped_bars(by_category, "t", ["policy_fact", "pii"], ev.CATEGORY_LABELS, "y"),
        ev.tradeoff_scatter(frame),
        ev.stacked_counts(ev.failure_frame(records),
                          [("completed", "завршени", ev.BLUE)], "t", "y"),
        ev.latency_box(results),
        ev.confusion_heatmap(["correct", "incorrect"], ["correct", "partially"]),
    ]
    for fig in figures:
        assert fig.to_dict()["data"]
    # Baselines are gray, the v-series blue.
    colors = dict(zip(figures[0].data[0].x, figures[0].data[0].marker.color))
    assert colors["always_cloud"] == ev.GRAY and colors["v5"] == ev.BLUE


# --------------------------------------------------
# THE PAGE
# --------------------------------------------------

def run_page():
    from streamlit.testing.v1 import AppTest
    page = Path(__file__).resolve().parent.parent / "pages" / "2_Evaluacija.py"
    app = AppTest.from_file(str(page), default_timeout=120)
    app.run()
    return app


def test_page_renders_every_tab(results_dir):
    app = run_page()
    assert not app.exception
    assert len(app.tabs) == 9
    texts = " ".join(str(e.value) for e in app.markdown) + " ".join(
        str(e.value) for e in app.caption)
    assert PII_EMAIL not in texts
    assert any("Точност" in str(m.label) for m in app.metric)


def test_page_without_results(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ev, "SUMMARY_FILE", tmp_path / "summary.csv")
    monkeypatch.setattr(ev, "HUMAN_CHECK", tmp_path / "human_check.csv")
    app = run_page()
    assert not app.exception
    assert any("Пушти ја прво scripts/run_eval.py" in str(i.value) for i in app.info)
