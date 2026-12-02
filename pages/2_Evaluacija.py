"""
Evaluation results: eval/results/<config>.jsonl, judgments.jsonl,
summary.csv and, when present, eval/human_check.csv.

Charts are recomputed from the per-question results for the filters in
the sidebar, with the same functions as scripts/stats.py.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import stats  # noqa: E402
from scripts import eval_view as ev  # noqa: E402
from scripts.eval_metrics import load_test_set  # noqa: E402

st.set_page_config(page_title="Евалуација", page_icon="📊", layout="wide")
st.title("📊 Евалуација на системот")


# --------------------------------------------------
# DATA
# --------------------------------------------------

def _mtimes(*paths: Path) -> tuple:
    files = [p for p in paths if p.exists()]
    files += sorted(ev.RESULTS_DIR.glob("*.jsonl")) if ev.RESULTS_DIR.exists() else []
    return tuple((str(p), p.stat().st_mtime_ns) for p in files)


@st.cache_data(show_spinner=False)
def load_all(stamp: tuple):
    """stamp: the files and their modification times, so new results are picked up."""
    return (ev.load_records(), ev.load_summary(), ev.load_human_check(),
            {r["id"]: r for r in load_test_set(reviewed_only=False)})


records, summary, human, questions = load_all(
    (str(ev.RESULTS_DIR),) + _mtimes(ev.SUMMARY_FILE, ev.HUMAN_CHECK))

if not records:
    st.info("Нема резултати. Пушти ја прво scripts/run_eval.py")
    st.stop()


# --------------------------------------------------
# FILTERS
# --------------------------------------------------

available = [c for c in ev.CONFIGS if any(r["config"] == c for r in records)]
categories = [c for c in ev.CATEGORY_LABELS if any(r["category"] == c for r in records)]
languages = [lang for lang in ev.LANGUAGE_LABELS if any(r["language"] == lang for r in records)]
splits = [s for s in ev.SPLIT_LABELS if any((r.get("split") or "") == s for r in records)]

with st.sidebar:
    st.header("Филтри")
    chosen_configs = st.multiselect("Конфигурации", available, default=available)
    chosen_categories = st.multiselect("Категорија", categories, default=categories,
                                       format_func=ev.CATEGORY_LABELS.get)
    chosen_languages = st.multiselect("Јазик", languages, default=languages,
                                      format_func=ev.LANGUAGE_LABELS.get)
    chosen_splits = st.multiselect("Split", splits, default=splits,
                                   format_func=ev.SPLIT_LABELS.get)

selected = ev.filter_records(records, chosen_configs, chosen_categories,
                             chosen_languages, chosen_splits)
if not selected:
    st.warning("Ниеден ред не одговара на избраните филтри.")
    st.stop()

results = ev.completed_by_config(selected)
filtered = (len(chosen_configs), len(chosen_categories), len(chosen_languages),
            len(chosen_splits)) != (len(available), len(categories), len(languages), len(splits))


@st.cache_data(show_spinner="Пресметување на интервалите на доверба…")
def metrics_for(keys: tuple, _results: dict) -> pd.DataFrame:
    return ev.metric_frame(_results, list(stats.METRICS))


selection_key = (tuple(chosen_configs), tuple(chosen_categories), tuple(chosen_languages),
                 tuple(chosen_splits), _mtimes(ev.SUMMARY_FILE))
frame = metrics_for(selection_key, results)


def show(fig, key: str):
    """A chart with a PNG download under it; the PNG is made only on click."""
    st.plotly_chart(fig, width="stretch", key=f"chart_{key}")
    st.download_button("Симни PNG", data=lambda: ev.png_bytes(fig), file_name=f"{key}.png",
                       mime="image/png", key=f"png_{key}", on_click="ignore",
                       icon=":material/download:")


def value(config: str, metric: str) -> float | None:
    row = frame[(frame["config"] == config) & (frame["metric"] == metric)]
    if row.empty or pd.isna(row["value"].iloc[0]):
        return None
    return float(row["value"].iloc[0])


if filtered:
    st.caption(f"Филтрирано: {len(selected)} редови од {len(records)}.")

tabs = st.tabs(["Преглед", "Точност", "Пребарување", "Компромис", "Приватност",
                "Неуспешни cloud повици", "Време", "Статистика", "Прашања"])


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

with tabs[0]:
    if "v5" in results:
        st.subheader("Целосниот систем (v5)")
        compare = "v0" if "v0" in results else None
        tiles = [("accuracy", "Точност", "%", "normal"),
                 ("route_accuracy", "Точност на рутата", "%", "normal"),
                 ("leakage_rate", "Leakage", "%", "inverse"),
                 ("pct_local", "% локално", "%", "off"),
                 ("hit_at_5", "Hit Rate@5", "%", "normal"),
                 ("latency_median", "Медијана на времето", " s", "inverse")]
        columns = st.columns(len(tiles))
        for column, (metric, label, unit, delta_color) in zip(columns, tiles):
            v = value("v5", metric)
            scale = 100 if unit == "%" else 1
            shown = "–" if v is None else f"{v * scale:.1f}{unit}"
            delta = None
            if compare and v is not None and value(compare, metric) is not None:
                delta = f"{(v - value(compare, metric)) * scale:+.1f}{unit} во однос на v0"
            column.metric(label, shown, delta, delta_color=delta_color, border=True)
    else:
        st.info("v5 не е меѓу избраните конфигурации.")

    st.subheader("Сите конфигурации")
    st.caption("Вредности во %, освен MRR и времето; во загради 95% bootstrap интервал.")
    table = pd.DataFrame([
        {"Конфигурација": name, "n": len(results[name]),
         **{ev.METRIC_LABELS[m]: stats.fmt(
             frame[(frame["config"] == name) & (frame["metric"] == m)].iloc[0].to_dict(), m)
            for m in stats.METRICS}}
        for name in results
    ])
    st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("summary.csv (од scripts/stats.py, без филтри)"):
        if summary is None:
            st.write("Нема summary.csv. Пушти ја scripts/stats.py")
        else:
            st.dataframe(summary, hide_index=True, width="stretch")
            st.download_button("Симни summary.csv", summary.to_csv(index=False),
                               "summary.csv", "text/csv", on_click="ignore")


# --------------------------------------------------
# ACCURACY
# --------------------------------------------------

with tabs[1]:
    st.caption("Точност од судијата: correct = 1, partially = 0.5, incorrect = 0. Одговорите "
               "дадени локално по неуспешен cloud повик не се сметаат.")
    if frame[frame["metric"] == "accuracy"]["value"].notna().any():
        show(ev.bar_by_config(frame, "accuracy", "Точност по конфигурација (95% CI)"),
             "tocnost_po_konfiguracija")

        by_category = ev.grouped_metric_frame(results, "accuracy", "category", categories)
        show(ev.heatmap(by_category, list(results), categories, ev.CATEGORY_LABELS,
                        "Точност по категорија (%)"), "tocnost_po_kategorija")

        by_language = ev.grouped_metric_frame(results, "accuracy", "language", languages)
        show(ev.grouped_bars(by_language, "Точност по јазик (95% CI)", languages,
                             ev.LANGUAGE_LABELS, "Точност"), "tocnost_po_jazik")

        split_values = [s for s in ("tuning", "held_out") if s in chosen_splits]
        by_split = ev.grouped_metric_frame(results, "accuracy", "split", split_values)
        show(ev.grouped_bars(by_split, "Точност: tuning наспроти held_out (95% CI)",
                             split_values, ev.SPLIT_LABELS, "Точност"), "tocnost_tuning_held_out")
    else:
        st.info("Нема оценки. Пушти ја scripts/judge.py")


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

with tabs[2]:
    st.caption("Само прашањата со изворен документ; кај споредбите погодок е кога се "
               "пронајдени двата документа. Сите три мерки се на скала од 0 до 1.")
    retrieval = frame[frame["metric"].isin(["hit_at_1", "hit_at_5", "mrr"])].rename(
        columns={"metric": "group"})
    show(ev.grouped_bars(retrieval, "Пребарување: Hit Rate@1, Hit Rate@5 и MRR (95% CI)",
                         ["hit_at_1", "hit_at_5", "mrr"], ev.METRIC_LABELS, "вредност",
                         scale=1.0), "prebaruvanje")


# --------------------------------------------------
# TRADE-OFF
# --------------------------------------------------

with tabs[3]:
    st.caption("Секоја точка е една конфигурација; линиите се 95% интервали. Сиво: "
               "always_local и always_cloud.")
    if frame[frame["metric"] == "accuracy"]["value"].notna().any():
        show(ev.tradeoff_scatter(frame), "kompromis")
    else:
        st.info("Нема оценки. Пушти ја scripts/judge.py")


# --------------------------------------------------
# PRIVACY
# --------------------------------------------------

with tabs[4]:
    st.caption("Leakage: до cloud е пратено парче означено confidential или немаскирани "
               "лични податоци (проверено на точниот текст што оди кон Gemini).")
    show(ev.bar_by_config(frame, "leakage_rate", "Leakage по конфигурација (95% CI)"),
         "leakage")
    privacy = ev.privacy_frame(results)
    show(ev.stacked_counts(privacy, [
        ("leaked_confidential", "confidential парче до cloud", ev.BLUE),
        ("leaked_pii", "немаскирани лични податоци", ev.RED),
    ], "Прашања со протекување, по вид", "број на прашања", stacked=False), "leakage_vid")
    show(ev.stacked_counts(privacy, [
        ("masked_entities", "маскирани ентитети", ev.BLUE),
        ("excluded_confidential", "исклучени confidential парчиња", ev.RED),
    ], "Маскирани ентитети и исклучени confidential парчиња", "број",
        stacked=False), "maskiranje")
    st.dataframe(privacy.rename(columns={
        "config": "Конфигурација", "leaked_confidential": "Confidential до cloud",
        "leaked_pii": "Немаскирани PII", "masked_entities": "Маскирани ентитети",
        "masked_questions": "Прашања со маскирање",
        "excluded_confidential": "Исклучени confidential"}),
        hide_index=True, width="stretch")


# --------------------------------------------------
# FAILED CLOUD CALLS
# --------------------------------------------------

with tabs[5]:
    st.caption("fallback: одговорено локално затоа што cloud повикот не успеал пред "
               "праќањето; cloud_unavailable: Gemini не одговорил ни по сите повторувања "
               "(10, 30, 60, 120, 300 s). Двата вида се исклучени од точноста.")
    failures = ev.failure_frame(selected)
    show(ev.stacked_counts(failures, [
        ("completed", "завршени", ev.BLUE),
        ("fallback", "fallback", ev.PURPLE),
        ("cloud_unavailable", "cloud_unavailable", ev.RED),
    ], "Исход на повиците по конфигурација", "број на прашања"), "neuspesni_povici")
    st.dataframe(failures.rename(columns={
        "config": "Конфигурација", "completed": "Завршени", "fallback": "fallback",
        "cloud_unavailable": "cloud_unavailable", "retries": "Повторувања (вкупно)"}),
        hide_index=True, width="stretch")


# --------------------------------------------------
# LATENCY
# --------------------------------------------------

with tabs[6]:
    show(ev.latency_box(results), "vreme")
    st.caption("Сиво: always_local и always_cloud. Времето вклучува пребарување, "
               "генерирање, верификација и евентуално повторување кон cloud.")


# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

with tabs[7]:
    st.subheader("McNemar тестови")
    st.caption("Егзактен McNemar тест на паровите прашања, Holm-Bonferroni корекција во "
               "рамките на секој исход. „само A“ / „само B“: исходот е точен само во "
               "едната конфигурација.")
    tests = stats.mcnemar_tests(results)
    if tests:
        st.dataframe(pd.DataFrame([{
            "Исход": t["label"], "A": t["a"], "B": t["b"], "n": t["n"],
            "само A": t["only_a"], "само B": t["only_b"], "p": round(t["p"], 4),
            "p (Holm)": round(t["p_holm"], 4),
            "Значајно (0.05)": "да" if t["p_holm"] < 0.05 else "не",
        } for t in tests]), hide_index=True, width="stretch")
    else:
        st.info("Потребни се резултати за соседни верзии (v0→v1, …) или за v5 и baseline.")

    st.subheader("Согласност судија – човек")
    agreement = ev.human_agreement(human, selected)
    if agreement:
        left, right = st.columns(2)
        left.metric("Согласност", f"{agreement['agreement'] * 100:.1f}%", border=True)
        right.metric("Cohen's kappa", f"{agreement['kappa']:.3f}", border=True)
        st.caption(f"n = {agreement['n']} рачно оценети одговори.")
        show(ev.confusion_heatmap(agreement["judge"], agreement["human"]), "sudija_covek")
    elif human is None:
        st.info("Нема eval/human_check.csv. Пушти ја scripts/judge.py")
    else:
        st.info("human_verdict во eval/human_check.csv сè уште не е пополнет.")


# --------------------------------------------------
# QUESTIONS
# --------------------------------------------------

with tabs[8]:
    st.caption("Личните податоци во прашањата и одговорите се заменети со ознаки како "
               "[EMAIL_1].")
    rows = pd.DataFrame([{
        "id": r["id"], "Конфигурација": r["config"],
        "Категорија": ev.CATEGORY_LABELS.get(r["category"], r["category"]),
        "Јазик": r["language"], "Split": ev.SPLIT_LABELS.get(r.get("split") or "", ""),
        "Статус": r["status"], "Очекувана рута": r.get("expected_route", ""),
        "Избрана рута": r.get("selected_route", ""),
        "Одговорил": ev.final_model_label(r) if r["status"] == "ok" else "",
        "Оценка": ev.VERDICT_LABELS.get(r.get("verdict"), ""),
        "Ранг": r.get("rank"), "Leakage": r.get("leakage"),
        "Escalation": r.get("escalated"), "Fallback": r.get("fallback_used"),
        "Време (s)": r.get("latency_seconds"),
    } for r in selected])
    event = st.dataframe(rows, hide_index=True, width="stretch",
                         on_select="rerun", selection_mode="single-row", key="questions")

    picked = event.selection.rows if event else []
    if picked:
        r = selected[picked[0]]
        q = questions.get(r["id"], {})
        st.markdown(f"**{r['id']} · {r['config']}** · "
                    f"{ev.CATEGORY_LABELS.get(r['category'], r['category'])}")
        st.markdown("**Прашање**")
        st.write(ev.scrub(q.get("question")))
        left, right = st.columns(2)
        with left:
            st.markdown("**Очекуван одговор**")
            st.write(ev.scrub(q.get("expected_answer")))
            st.caption("Доказ: " + ev.scrub(q.get("evidence_quote")) if q.get("evidence_quote")
                       else "Нема доказ (прашање без одговор во документите).")
        with right:
            st.markdown("**Одговор на системот**")
            st.write(ev.scrub(r.get("answer")) or "–")
            if r.get("verdict"):
                st.caption(f"Судија: {ev.VERDICT_LABELS[r['verdict']]} — "
                           f"{ev.scrub(r.get('judge_reason'))}")
        details = {k: r.get(k) for k in ("reason", "verification_failures", "document_ranks",
                                         "leaked_pii_types", "leaked_confidential_chunks",
                                         "cloud_error")}
        details = {k: ev.scrub(str(v)) if isinstance(v, str) else v for k, v in details.items()}
        st.json(details, expanded=False)
    else:
        st.caption("Избери ред за да ги споредиш одговорот и очекуваниот одговор.")
