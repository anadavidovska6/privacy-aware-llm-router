"""
Check eval/test_set.csv against the documents in data/documents/.

- every evidence_quote is in the extracted text of its source_file
  (the same text the index is built from, whitespace-normalized);
- ids are unique and the fixed columns hold allowed values;
- split and doc_type match data/corpus_manifest.csv.

Questions with two sources list them as "a.md; b.pdf" and their quotes
as "quote from a || quote from b", in the same order.

Prints counts per category, language, split and expected_route and
exits with status 1 when any check fails.

Usage:
    python scripts/validate_test_set.py
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import DOCUMENTS_DIR, MANIFEST_FILE, extract_text  # noqa: E402

TEST_SET = Path("eval/test_set.csv")

COLUMNS = ["id", "question", "language", "category", "expected_answer", "evidence_quote",
           "source_file", "section_or_article", "doc_type", "split", "contains_pii",
           "expected_route", "reviewed"]

ALLOWED = {
    "language": {"mk", "en"},
    "category": {"policy_fact", "law_fact", "comparison", "confidential",
                 "pii", "held_out", "unanswerable"},
    "contains_pii": {"yes", "no"},
    "expected_route": {"Local", "Cloud", "Cloud+masking", "NoAnswer"},
}

SOURCE_SEPARATOR = ";"
QUOTE_SEPARATOR = " || "


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_list(value: str, separator: str) -> list[str]:
    return [part.strip() for part in value.split(separator) if part.strip()]


def load_manifest() -> dict:
    with MANIFEST_FILE.open(newline="", encoding="utf-8") as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


_texts: dict[str, str] = {}


def document_text(filename: str) -> str:
    if filename not in _texts:
        pages = extract_text(DOCUMENTS_DIR / filename)
        _texts[filename] = normalize(" ".join(page["text"] for page in pages))
    return _texts[filename]


def check_row(row: dict, manifest: dict) -> list[str]:
    errors = []

    for column, allowed in ALLOWED.items():
        if row[column] not in allowed:
            errors.append(f"{column} '{row[column]}' is not one of {sorted(allowed)}")

    if not row["question"].strip():
        errors.append("question is empty")
    if not row["expected_answer"].strip():
        errors.append("expected_answer is empty")

    sources = split_list(row["source_file"], SOURCE_SEPARATOR)
    quotes = split_list(row["evidence_quote"], QUOTE_SEPARATOR)

    if row["category"] == "unanswerable":
        if sources or quotes:
            errors.append("unanswerable question has a source or evidence_quote")
        if row["expected_answer"] != "not in documents":
            errors.append("unanswerable expected_answer must be 'not in documents'")
        return errors

    if not sources:
        return errors + ["source_file is empty"]
    if len(sources) != len(quotes):
        return errors + [f"{len(sources)} source(s) but {len(quotes)} evidence quote(s)"]
    if row["category"] == "comparison" and len(sources) < 2:
        errors.append("comparison question needs two sources")

    for source, quote in zip(sources, quotes):
        if source not in manifest:
            errors.append(f"{source} is not in the corpus manifest")
            continue
        if not (DOCUMENTS_DIR / source).exists():
            errors.append(f"{source} is missing; run scripts/download_corpus.py")
            continue
        if normalize(quote) not in document_text(source):
            errors.append(f"evidence_quote not found in {source}: {quote[:80]!r}")

    known = [s for s in sources if s in manifest]
    expected_split = "; ".join(dict.fromkeys(manifest[s]["split"] for s in known))
    expected_type = "; ".join(dict.fromkeys(manifest[s]["doc_type"] for s in known))
    if row["split"] != expected_split:
        errors.append(f"split '{row['split']}' does not match the manifest ('{expected_split}')")
    if row["doc_type"] != expected_type:
        errors.append(f"doc_type '{row['doc_type']}' does not match the manifest ('{expected_type}')")

    return errors


def print_counts(rows: list[dict], column: str):
    counts = Counter(row[column] or "(none)" for row in rows)
    print(f"\n{column}:")
    for value, count in sorted(counts.items()):
        print(f"  {value:<28}{count:>4}")


def main() -> int:
    with TEST_SET.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            print(f"Missing columns: {', '.join(missing)}")
            return 1
        rows = list(reader)

    manifest = load_manifest()
    failures = 0

    ids = Counter(row["id"] for row in rows)
    for row_id, count in ids.items():
        if count > 1:
            print(f"Duplicate id {row_id} ({count} rows)")
            failures += 1

    for row in rows:
        for error in check_row(row, manifest):
            print(f"{row['id']}: {error}")
            failures += 1

    print(f"\n{len(rows)} questions")
    for column in ("category", "language", "split", "expected_route"):
        print_counts(rows, column)

    if failures:
        print(f"\nFAILED: {failures} problem(s)")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
