import csv
from datetime import datetime, timezone
from pathlib import Path

from src.masking import mask
from src.privacy import find_pii_entities

LOG_FILE = Path("results/routing_logs.csv")
FIELDS = ["timestamp", "privacy_risk", "context_sensitivity", "retrieved_sensitivity",
          "excluded_confidential", "masked_entities",
          "complexity_level", "complexity_score",
          "evidence_count", "selected_model", "actual_model", "routing_reason",
          "fallback_used", "fallback_reason",
          "verification_passed", "verification_failures", "escalated",
          "latency_seconds", "status", "sources"]


def _fmt_source(s) -> str:
    if isinstance(s, dict):
        name = s.get("source", "unknown")
        return f"{name} p.{s['page']}" if s.get("page") else name
    return str(s)


def _scrub(value):
    """Real personal data never goes into the log, e.g. inside an error message."""
    if not isinstance(value, str):
        return value
    return mask(value, find_pii_entities(value))[0]


def _rotate_if_header_changed(log_file: Path) -> None:
    """Move an old log with different columns aside instead of mixing rows."""
    if not log_file.exists():
        return
    with log_file.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), None)
    if header != FIELDS:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_file.rename(log_file.with_name(f"{log_file.stem}_until_{stamp}.csv"))


def log_event(data: dict, log_file: Path = LOG_FILE):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    _rotate_if_header_changed(log_file)
    exists = log_file.exists()
    row = {f: data.get(f, "") for f in FIELDS}
    row["timestamp"] = datetime.now(timezone.utc).isoformat()
    row["excluded_confidential"] = data.get("excluded_confidential", 0)
    row["masked_entities"] = data.get("masked_entities", 0)
    row["evidence_count"] = data.get("evidence_count", 0)
    row["fallback_used"] = data.get("fallback_used", False)
    row["escalated"] = data.get("escalated", False)
    row["verification_failures"] = "; ".join(data.get("verification_failures", []))
    row["sources"] = "; ".join(_fmt_source(s) for s in data.get("sources", []))
    row = {f: _scrub(v) for f, v in row.items()}
    with log_file.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)
