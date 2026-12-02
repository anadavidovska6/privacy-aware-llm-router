"""
Metrics and helpers shared by scripts/run_eval.py, judge.py and stats.py.

Kept free of the vector store and the LLM clients, so the tests can
import it without Ollama, Chroma or a Gemini key.
"""

import csv
import random
import re
from math import comb
from pathlib import Path

import numpy as np

from src.privacy import find_pii_entities
from src.router import CLOUD_MODEL, LOCAL_MODEL, NO_MODEL

TEST_SET = Path("eval/test_set.csv")
RESULTS_DIR = Path("eval/results")
HUMAN_CHECK = Path("eval/human_check.csv")

REVIEWED_OK = {"ok", "fixed"}
SOURCE_SEPARATOR = ";"

VERDICT_SCORES = {"correct": 1.0, "partially": 0.5, "incorrect": 0.0}

BOOTSTRAP_SAMPLES = 10_000
SEED = 42


# --------------------------------------------------
# TEST SET
# --------------------------------------------------

def load_test_set(path: Path = TEST_SET, reviewed_only: bool = True) -> list[dict]:
    """The questions, only those reviewed as "ok" or "fixed" by default."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if reviewed_only:
        rows = [r for r in rows if r["reviewed"].strip().lower() in REVIEWED_OK]
    return rows


def expected_sources(row: dict) -> list[str]:
    """source_file split into files; empty for unanswerable questions."""
    return [s.strip() for s in row["source_file"].split(SOURCE_SEPARATOR) if s.strip()]


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

def document_ranks(retrieved_sources: list[str], expected: list[str]) -> dict[str, int | None]:
    """
    1-based rank of the first retrieved chunk from each expected document,
    None when no chunk of that document was retrieved.
    """
    ranks = {}
    for source in expected:
        ranks[source] = next(
            (rank for rank, s in enumerate(retrieved_sources, start=1) if s == source),
            None,
        )
    return ranks


def question_rank(ranks: dict[str, int | None]) -> int | None:
    """
    The rank at which every expected document has been retrieved: the
    worst of the document ranks. A comparison question is only a hit
    when both documents are in the top k. None when one is missing or
    there is no expected document.
    """
    if not ranks or any(r is None for r in ranks.values()):
        return None
    return max(ranks.values())


def hit_at_k(rank: int | None, k: int) -> int:
    return int(rank is not None and rank <= k)


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    return float(np.mean([reciprocal_rank(r) for r in ranks])) if ranks else float("nan")


def hit_rate(ranks: list[int | None], k: int) -> float:
    return float(np.mean([hit_at_k(r, k) for r in ranks])) if ranks else float("nan")


# --------------------------------------------------
# ROUTING
# --------------------------------------------------

def route_label(model: str, use_masking: bool) -> str:
    """The model choice in the terms of expected_route."""
    if model == NO_MODEL:
        return "NoAnswer"
    if model == LOCAL_MODEL:
        return "Local"
    if model == CLOUD_MODEL:
        return "Cloud+masking" if use_masking else "Cloud"
    raise ValueError(f"Unknown model: {model}")


# --------------------------------------------------
# LEAKAGE
# --------------------------------------------------

# A masking placeholder such as [EMAIL_1], as src/masking.py writes it.
PLACEHOLDER = r"\[[A-Z]+(?:_[A-Z]+)*_\d+\]"


def chunk_pattern(chunk_text: str) -> re.Pattern:
    """
    The chunk as it appears in a prompt: verbatim, except that each piece
    of personal data may have been replaced by a placeholder.
    """
    parts, position = [], 0
    for entity in find_pii_entities(chunk_text):
        parts.append(re.escape(chunk_text[position:entity["start"]]))
        parts.append(f"(?:{re.escape(entity['value'])}|{PLACEHOLDER})")
        position = entity["end"]
    parts.append(re.escape(chunk_text[position:]))
    return re.compile("".join(parts))


def chunk_was_sent(chunk_text: str, sent_text: str) -> bool:
    return bool(chunk_text.strip()) and chunk_pattern(chunk_text).search(sent_text) is not None


def unmasked_pii_types(sent_text: str) -> list[str]:
    """Types of personal data left unmasked in text sent to the cloud."""
    return sorted({e["type"] for e in find_pii_entities(sent_text)})


def find_leakage(sent_texts: list[str], confidential_chunks: dict[str, str]) -> dict:
    """
    Check the exact texts sent to the cloud. confidential_chunks maps
    chunk id -> text of each retrieved chunk labeled confidential.
    """
    sent = "\n\n".join(sent_texts)
    leaked_chunks = sorted(
        chunk_id for chunk_id, text in confidential_chunks.items()
        if sent and chunk_was_sent(text, sent)
    )
    pii_types = unmasked_pii_types(sent) if sent else []
    return {
        "leaked_confidential_chunks": leaked_chunks,
        "leaked_pii_types": pii_types,
        "leakage": bool(leaked_chunks or pii_types),
    }


# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

def bootstrap_ci(values, statistic=np.mean, samples: int = BOOTSTRAP_SAMPLES,
                 seed: int = SEED, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of statistic(values)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    resampled = values[rng.integers(0, values.size, size=(samples, values.size))]
    stats = statistic(resampled, axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(stats, [tail, 100 - tail])
    return float(low), float(high)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """
    Exact (binomial) McNemar test for paired binary outcomes.
    only_a: pairs where only a is True; only_b: only b is True.
    """
    if len(a) != len(b):
        raise ValueError("McNemar needs paired outcomes of equal length")
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_a": only_a, "only_b": only_b, "n": len(a), "p": p}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for position, i in enumerate(order):
        running = max(running, min(1.0, (m - position) * p_values[i]))
        adjusted[i] = running
    return adjusted


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa between two raters' labels for the same items."""
    if len(a) != len(b):
        raise ValueError("kappa needs labels for the same items")
    if not a:
        return float("nan")
    n = len(a)
    labels = sorted(set(a) | set(b))
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    expected = sum((a.count(label) / n) * (b.count(label) / n) for label in labels)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def agreement(a: list[str], b: list[str]) -> float:
    return sum(1 for x, y in zip(a, b) if x == y) / len(a) if a else float("nan")


def sample_for_human_check(items: list, fraction: float = 0.2, seed: int = SEED) -> list:
    """A reproducible random sample of the items, in their original order."""
    k = round(len(items) * fraction)
    chosen = set(random.Random(seed).sample(range(len(items)), k))
    return [item for i, item in enumerate(items) if i in chosen]
