"""
Data and charts for the evaluation page (pages/2_Evaluacija.py).

Metrics are computed from the per-question results with the same
functions as scripts/stats.py, so with no filter the page shows the
numbers of eval/results/summary.csv, and with filters it recomputes
them for the selected questions.
"""

import csv
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src import config
from src.masking import mask
from src.privacy import find_pii_entities
from src.router import CLOUD_MODEL, LOCAL_MODEL
from scripts import stats
from scripts.eval_metrics import HUMAN_CHECK, RESULTS_DIR, agreement, cohen_kappa
from scripts.eval_runtime import STATUS_CLOUD_UNAVAILABLE, STATUS_OK

SUMMARY_FILE = RESULTS_DIR / "summary.csv"
JUDGMENTS_FILE = RESULTS_DIR / "judgments.jsonl"

CONFIGS = list(config.EVAL_CONFIGS)
BASELINES = {"always_local", "always_cloud"}

# Colors in a fixed order for series (checked for color-blind separation
# in this order); gray is the neutral color for the baselines.
BLUE, RED, PURPLE, GREEN, GRAY = "#1C83E1", "#FF4B4B", "#803DF5", "#21C354", "#808495"
SERIES = [BLUE, RED, PURPLE, GREEN]
INK, MUTED, GRID = "#31333F", "#808495", "#E6E8EF"

CATEGORY_LABELS = {
    "policy_fact": "Политика", "law_fact": "Закон", "comparison": "Споредба",
    "confidential": "Доверливо", "pii": "Лични податоци", "held_out": "Held-out",
    "unanswerable": "Без одговор",
}
LANGUAGE_LABELS = {"mk": "македонски", "en": "англиски"}
SPLIT_LABELS = {"tuning": "tuning", "held_out": "held_out", "": "без извор"}
VERDICT_LABELS = {"correct": "точно", "partially": "делумно", "incorrect": "неточно"}

METRIC_LABELS = {m: label for m, (label, _, _) in stats.METRICS.items()}


# --------------------------------------------------
# LOADING
# --------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def results_files(results_dir: Path | None = None) -> dict[str, Path]:
    """{config: results file}; a full run wins over a retrieval-only run."""
    results_dir = results_dir or RESULTS_DIR
    files = {}
    for name in CONFIGS:
        for suffix in (".jsonl", ".retrieval.jsonl"):
            path = results_dir / f"{name}{suffix}"
            if path.exists():
                files[name] = path
                break
    return files


def load_records(results_dir: Path | None = None) -> list[dict]:
    """Every result row of every configuration, with the judge's grade."""
    results_dir = results_dir or RESULTS_DIR
    judgments = {}
    judgments_file = results_dir / "judgments.jsonl"
    if judgments_file.exists():
        judgments = {(j["config"], j["id"]): j for j in _read_jsonl(judgments_file)}

    records = []
    for name, path in results_files(results_dir).items():
        for r in _read_jsonl(path):
            r.setdefault("config", name)
            r.setdefault("status", STATUS_OK)
            j = judgments.get((name, r["id"]))
            r["verdict"] = j["verdict"] if j else None
            r["judge_reason"] = j.get("reason", "") if j else ""
            records.append(r)
    return records


def load_summary(path: Path | None = None) -> pd.DataFrame | None:
    path = path or SUMMARY_FILE
    return pd.read_csv(path) if path.exists() else None


def load_human_check(path: Path | None = None) -> pd.DataFrame | None:
    path = path or HUMAN_CHECK
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return pd.DataFrame(list(csv.DictReader(f)))


# --------------------------------------------------
# FILTERING AND METRICS
# --------------------------------------------------

def filter_records(records: list[dict], configs, categories, languages, splits) -> list[dict]:
    configs, categories, languages, splits = map(set, (configs, categories, languages, splits))
    return [r for r in records
            if r["config"] in configs and r["category"] in categories
            and r["language"] in languages and (r.get("split") or "") in splits]


def completed_by_config(records: list[dict]) -> dict[str, list[dict]]:
    """Completed rows per configuration, in the order of EVAL_CONFIGS."""
    grouped = {name: [] for name in CONFIGS}
    for r in records:
        if r["status"] == STATUS_OK:
            grouped[r["config"]].append(r)
    return {name: rows for name, rows in grouped.items() if rows}


def metric_frame(results: dict[str, list[dict]], metrics: list[str]) -> pd.DataFrame:
    """config, metric, n, value, ci_low, ci_high (bootstrap as in stats.py)."""
    rows = [{"config": name, "metric": m, **stats.metric_row(records, m)}
            for name, records in results.items() for m in metrics]
    return pd.DataFrame(rows, columns=["config", "metric", "n", "value", "ci_low", "ci_high"])


def grouped_metric_frame(results: dict[str, list[dict]], metric: str, key: str,
                         values: list[str]) -> pd.DataFrame:
    rows = []
    for name, records in results.items():
        for value in values:
            subset = [r for r in records if (r.get(key) or "") == value]
            rows.append({"config": name, "group": value, **stats.metric_row(subset, metric)})
    return pd.DataFrame(rows, columns=["config", "group", "n", "value", "ci_low", "ci_high"])


def failure_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for name in CONFIGS:
        mine = [r for r in records if r["config"] == name]
        if not mine:
            continue
        completed = [r for r in mine if r["status"] == STATUS_OK]
        rows.append({
            "config": name,
            "completed": sum(1 for r in completed if not r.get("fallback_used")),
            "fallback": sum(1 for r in completed if r.get("fallback_used")),
            "cloud_unavailable": sum(1 for r in mine if r["status"] == STATUS_CLOUD_UNAVAILABLE),
            "retries": sum(r.get("cloud_retries", 0) or 0 for r in mine),
        })
    return pd.DataFrame(rows)


def privacy_frame(results: dict[str, list[dict]]) -> pd.DataFrame:
    rows = []
    for name, records in results.items():
        rows.append({
            "config": name,
            "leaked_confidential": sum(1 for r in records if r.get("leaked_confidential_chunks")),
            "leaked_pii": sum(1 for r in records if r.get("leaked_pii_types")),
            "masked_entities": sum(r.get("masked_entities", 0) or 0 for r in records),
            "masked_questions": sum(1 for r in records if r.get("use_masking")),
            "excluded_confidential": sum(r.get("excluded_confidential", 0) or 0 for r in records),
        })
    return pd.DataFrame(rows)


def human_agreement(human: pd.DataFrame | None, records: list[dict]) -> dict | None:
    """Judge vs. human on the graded rows of human_check.csv among the selected rows."""
    if human is None or human.empty:
        return None
    selected = {(r["config"], r["id"]) for r in records}
    rows = human[[(c, i) in selected for c, i in zip(human["config"], human["id"])]]
    rows = rows[rows["human_verdict"].str.strip().str.lower().isin(VERDICT_LABELS)]
    if rows.empty:
        return None
    judge = rows["judge_verdict"].str.strip().str.lower().tolist()
    person = rows["human_verdict"].str.strip().str.lower().tolist()
    return {"n": len(rows), "agreement": agreement(judge, person),
            "kappa": cohen_kappa(judge, person), "judge": judge, "human": person}


def scrub(text: str | None) -> str:
    """Personal data replaced by placeholders such as [EMAIL_1]."""
    text = text or ""
    return mask(text, find_pii_entities(text))[0]


def final_model_label(record: dict) -> str:
    model = record.get("final_model")
    return {LOCAL_MODEL: "локално", CLOUD_MODEL: "cloud"}.get(model, "без модел")


# --------------------------------------------------
# CHARTS
# --------------------------------------------------

def config_color(name: str) -> str:
    return GRAY if name in BASELINES else BLUE


def base_layout(fig: go.Figure, title: str, y_title: str = "", x_title: str = "",
                percent: bool = False) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK)),
        font=dict(color=INK, size=13),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=20, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        bargap=0.25,
        bargroupgap=0.08,
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(title=x_title, showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=True, zerolinecolor=GRID,
                     tickfont=dict(color=MUTED), ticksuffix="%" if percent else "")
    return fig


def _scale(metric: str) -> float:
    return 100.0 if metric in stats.PROPORTIONS and metric != "mrr" else 1.0


def bar_by_config(frame: pd.DataFrame, metric: str, title: str) -> go.Figure:
    """One bar per configuration with its 95% interval; baselines in gray."""
    data = frame[frame["metric"] == metric].dropna(subset=["value"])
    s = _scale(metric)
    fig = go.Figure(go.Bar(
        x=data["config"], y=data["value"] * s,
        marker=dict(color=[config_color(c) for c in data["config"]],
                    line=dict(color="white", width=2), cornerradius=4),
        error_y=dict(type="data", symmetric=False,
                     array=(data["ci_high"] - data["value"]) * s,
                     arrayminus=(data["value"] - data["ci_low"]) * s,
                     color=INK, thickness=1.2, width=4),
        text=[f"{v * s:.1f}" if s == 100 else f"{v * s:.2f}" for v in data["value"]],
        textposition="inside", insidetextanchor="start", textfont=dict(color="white"),
        customdata=list(zip(data["ci_low"] * s, data["ci_high"] * s, data["n"])),
        hovertemplate="%{x}: %{y:.1f}<br>95% CI [%{customdata[0]:.1f}, "
                      "%{customdata[1]:.1f}]<br>n = %{customdata[2]}<extra></extra>",
    ))
    return base_layout(fig, title, METRIC_LABELS[metric], percent=s == 100)


def grouped_bars(frame: pd.DataFrame, title: str, groups: list[str], labels: dict,
                 y_title: str, scale: float = 100.0) -> go.Figure:
    """Configurations on the x axis, one series per group, with 95% intervals."""
    fig = go.Figure()
    for color, group in zip(SERIES, groups):
        data = frame[(frame["group"] == group)].dropna(subset=["value"])
        if data.empty:
            continue
        fig.add_bar(
            name=labels.get(group, group), x=data["config"], y=data["value"] * scale,
            marker=dict(color=color, line=dict(color="white", width=2), cornerradius=4),
            error_y=dict(type="data", symmetric=False,
                         array=(data["ci_high"] - data["value"]) * scale,
                         arrayminus=(data["value"] - data["ci_low"]) * scale,
                         color=INK, thickness=1.2, width=3),
            customdata=data["n"],
            hovertemplate=f"{labels.get(group, group)}, %{{x}}: %{{y:.1f}}"
                          "<br>n = %{customdata}<extra></extra>",
        )
    return base_layout(fig, title, y_title, percent=scale == 100)


def heatmap(frame: pd.DataFrame, rows: list[str], columns: list[str], column_labels: dict,
            title: str, scale: float = 100.0) -> go.Figure:
    """Configurations x groups, one hue from white to blue, values written in the cells."""
    table = frame.pivot(index="config", columns="group", values="value").reindex(
        index=rows, columns=columns) * scale
    text = table.map(lambda v: "–" if pd.isna(v) else f"{v:.0f}")
    fig = go.Figure(go.Heatmap(
        z=table.values, x=[column_labels.get(c, c) for c in columns], y=rows,
        text=text.values, texttemplate="%{text}", textfont=dict(size=13),
        colorscale=[[0, "#FFFFFF"], [1, BLUE]], zmin=0, zmax=scale,
        xgap=2, ygap=2, colorbar=dict(ticksuffix="%", outlinewidth=0),
        hovertemplate="%{y}, %{x}: %{z:.1f}%<extra></extra>",
    ))
    fig = base_layout(fig, title)
    fig.update_yaxes(autorange="reversed", gridcolor="white", ticksuffix="")
    return fig


def tradeoff_scatter(frame: pd.DataFrame) -> go.Figure:
    """Share of local answers against accuracy, one point per configuration."""
    local = frame[frame["metric"] == "pct_local"].set_index("config")
    acc = frame[frame["metric"] == "accuracy"].set_index("config")
    names = [c for c in local.index if c in acc.index and pd.notna(acc.loc[c, "value"])]
    fig = go.Figure()
    for name in names:
        x, y = local.loc[name], acc.loc[name]
        fig.add_scatter(
            x=[x["value"] * 100], y=[y["value"] * 100], mode="markers+text", name=name,
            text=[name], textposition="top center", textfont=dict(color=INK),
            marker=dict(size=14 if name == "v5" else 11, color=config_color(name),
                        line=dict(color="white", width=2)),
            error_x=dict(type="data", symmetric=False, array=[(x["ci_high"] - x["value"]) * 100],
                         arrayminus=[(x["value"] - x["ci_low"]) * 100], color=GRID, thickness=1),
            error_y=dict(type="data", symmetric=False, array=[(y["ci_high"] - y["value"]) * 100],
                         arrayminus=[(y["value"] - y["ci_low"]) * 100], color=GRID, thickness=1),
            hovertemplate=f"{name}<br>локално: %{{x:.1f}}%<br>точност: %{{y:.1f}}%<extra></extra>",
            showlegend=False,
        )
    fig = base_layout(fig, "Компромис: удел на локални одговори наспроти точност",
                      "Точност", "% одговори од локалниот модел", percent=True)
    fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=GRID)
    return fig


def stacked_counts(frame: pd.DataFrame, series: list[tuple[str, str, str]], title: str,
                   y_title: str, stacked: bool = True) -> go.Figure:
    """series: (column, label, color)."""
    fig = go.Figure()
    for column, label, color in series:
        fig.add_bar(name=label, x=frame["config"], y=frame[column],
                    marker=dict(color=color, line=dict(color="white", width=2), cornerradius=4),
                    hovertemplate=f"{label}, %{{x}}: %{{y}}<extra></extra>")
    fig = base_layout(fig, title, y_title)
    if stacked:
        fig.update_layout(barmode="stack")
    return fig


def latency_box(results: dict[str, list[dict]]) -> go.Figure:
    fig = go.Figure()
    for name, records in results.items():
        values = [r["latency_seconds"] for r in records if "final_model" in r]
        if not values:
            continue
        fig.add_box(y=values, name=name, marker=dict(color=config_color(name), size=5),
                    line=dict(width=1.5), boxpoints="outliers", showlegend=False,
                    hovertemplate=f"{name}: %{{y:.1f}} s<extra></extra>")
    fig = base_layout(fig, "Време на одговор по конфигурација", "секунди")
    fig.update_yaxes(ticksuffix=" s")
    return fig


def confusion_heatmap(judge: list[str], human: list[str]) -> go.Figure:
    order = list(VERDICT_LABELS)
    counts = pd.crosstab(pd.Categorical(human, order), pd.Categorical(judge, order),
                         dropna=False).reindex(index=order, columns=order, fill_value=0)
    fig = go.Figure(go.Heatmap(
        z=counts.values, x=[VERDICT_LABELS[v] for v in order],
        y=[VERDICT_LABELS[v] for v in order], text=counts.values, texttemplate="%{text}",
        colorscale=[[0, "#FFFFFF"], [1, PURPLE]], xgap=2, ygap=2, showscale=False,
        hovertemplate="човек: %{y}, судија: %{x}: %{z}<extra></extra>",
    ))
    fig = base_layout(fig, "Оценки: судија (колони) наспроти човек (редови)",
                      "човек", "судија")
    fig.update_yaxes(autorange="reversed", gridcolor="white")
    return fig


def png_bytes(fig: go.Figure) -> bytes:
    """The chart as a PNG at 3x scale on a white background (needs kaleido)."""
    export = go.Figure(fig)
    export.update_layout(template="plotly_white", paper_bgcolor="white",
                         plot_bgcolor="white", width=1100, height=600)
    return export.to_image(format="png", scale=3)
