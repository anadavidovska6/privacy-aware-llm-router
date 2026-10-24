import csv
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path("results/routing_logs.csv")
FIELDS = ["timestamp", "privacy_risk", "complexity_level", "complexity_score",
          "evidence_count", "selected_model", "actual_model", "routing_reason",
          "fallback_used", "fallback_reason", "latency_seconds", "status", "sources"]


def _fmt_source(s) -> str:
    if isinstance(s, dict):
        name = s.get("source", "unknown")
        return f"{name} p.{s['page']}" if s.get("page") else name
    return str(s)


def log_event(data: dict, log_file: Path = LOG_FILE):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    exists = log_file.exists()
    row = {f: data.get(f, "") for f in FIELDS}
    row["timestamp"] = datetime.now(timezone.utc).isoformat()
    row["evidence_count"] = data.get("evidence_count", 0)
    row["fallback_used"] = data.get("fallback_used", False)
    row["sources"] = "; ".join(_fmt_source(s) for s in data.get("sources", []))
    with log_file.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)