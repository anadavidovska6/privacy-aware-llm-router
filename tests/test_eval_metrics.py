import math

import numpy as np
import pytest

from scripts.eval_metrics import (
    bootstrap_ci, chunk_was_sent, cohen_kappa, document_ranks, find_leakage, hit_at_k,
    hit_rate, holm_bonferroni, mcnemar_exact, mean_reciprocal_rank, question_rank,
    reciprocal_rank, route_label, sample_for_human_check,
)
from src.masking import mask_texts
from src.router import CLOUD_MODEL, LOCAL_MODEL, NO_MODEL


# --------------------------------------------------
# RANKS, HIT RATE, MRR
# --------------------------------------------------

RETRIEVED = ["a.md", "b.md", "a.md", "c.pdf", "d.md", "e.md"]


def test_document_rank_is_first_chunk_of_the_document():
    assert document_ranks(RETRIEVED, ["a.md"]) == {"a.md": 1}
    assert document_ranks(RETRIEVED, ["c.pdf"]) == {"c.pdf": 4}
    assert document_ranks(RETRIEVED, ["x.md"]) == {"x.md": None}


def test_comparison_rank_needs_both_documents():
    assert question_rank(document_ranks(RETRIEVED, ["b.md", "d.md"])) == 5
    assert question_rank(document_ranks(RETRIEVED, ["b.md", "x.md"])) is None


def test_no_expected_document_has_no_rank():
    assert question_rank({}) is None


def test_hit_at_k():
    assert hit_at_k(1, 1) == 1
    assert hit_at_k(2, 1) == 0
    assert hit_at_k(5, 5) == 1
    assert hit_at_k(6, 5) == 0
    assert hit_at_k(None, 5) == 0


def test_hit_rate():
    ranks = [1, 3, None, 6]
    assert hit_rate(ranks, 1) == 0.25
    assert hit_rate(ranks, 5) == 0.5
    assert math.isnan(hit_rate([], 5))


def test_mrr():
    assert reciprocal_rank(None) == 0.0
    assert reciprocal_rank(4) == 0.25
    assert mean_reciprocal_rank([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


# --------------------------------------------------
# ROUTE LABELS
# --------------------------------------------------

def test_route_labels_match_expected_route_values():
    assert route_label(NO_MODEL, False) == "NoAnswer"
    assert route_label(LOCAL_MODEL, False) == "Local"
    assert route_label(CLOUD_MODEL, False) == "Cloud"
    assert route_label(CLOUD_MODEL, True) == "Cloud+masking"


# --------------------------------------------------
# LEAKAGE
# --------------------------------------------------

CHUNK = "Contact ana.petreska@example.com about EMP-1042 before the last day."


def test_confidential_chunk_found_verbatim_and_masked():
    assert chunk_was_sent(CHUNK, f"Context:\n[S1] Source: x.md\n{CHUNK}\n\nQuestion: q")
    masked, _ = mask_texts([CHUNK])
    assert "[EMAIL_1]" in masked[0]
    assert chunk_was_sent(CHUNK, f"[S1] Source: x.md\n{masked[0]}")
    assert not chunk_was_sent(CHUNK, "Context about something else entirely.")


def test_find_leakage():
    masked, _ = mask_texts([CHUNK])
    leak = find_leakage([masked[0]], {"c1": CHUNK})
    assert leak["leaked_confidential_chunks"] == ["c1"]
    assert leak["leaked_pii_types"] == []
    assert leak["leakage"]

    leak = find_leakage(["Question about ana.petreska@example.com"], {})
    assert leak["leaked_pii_types"] == ["email"]

    leak = find_leakage(["Write to incident-response@gitlab.com"], {"c1": CHUNK})
    assert not leak["leakage"]

    assert not find_leakage([], {"c1": CHUNK})["leakage"]


# --------------------------------------------------
# McNEMAR AND HOLM
# --------------------------------------------------

def test_mcnemar_counts_discordant_pairs():
    a = [True, True, False, False, True]
    b = [True, False, True, True, True]
    result = mcnemar_exact(a, b)
    assert (result["only_a"], result["only_b"], result["n"]) == (1, 2, 5)
    # n = 3 discordant pairs, k = 1: 2 * (1 + 3) / 8 = 1.0
    assert result["p"] == pytest.approx(1.0)


def test_mcnemar_exact_p_value():
    # 10 discordant pairs, all in favour of b: 2 * 0.5**10
    a = [False] * 10 + [True] * 5
    b = [True] * 10 + [True] * 5
    assert mcnemar_exact(a, b)["p"] == pytest.approx(2 / 1024)

    # 2 vs 8: 2 * P(X <= 2), X ~ Bin(10, 0.5) = 2 * 56 / 1024
    a = [True] * 2 + [False] * 8
    b = [False] * 2 + [True] * 8
    assert mcnemar_exact(a, b)["p"] == pytest.approx(112 / 1024)


def test_mcnemar_without_discordant_pairs():
    assert mcnemar_exact([True, False], [True, False])["p"] == 1.0


def test_mcnemar_matches_scipy_binomial_test():
    scipy_stats = pytest.importorskip("scipy.stats")
    a = [True] * 7 + [False] * 15 + [True] * 20
    b = [False] * 7 + [True] * 15 + [True] * 20
    expected = scipy_stats.binomtest(7, 22, 0.5).pvalue
    assert mcnemar_exact(a, b)["p"] == pytest.approx(expected)


def test_holm_bonferroni():
    adjusted = holm_bonferroni([0.01, 0.04, 0.03, 0.5])
    # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> 0.09 (monotone), 0.5*1
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert holm_bonferroni([0.6, 0.7]) == [1.0, 1.0]
    assert holm_bonferroni([]) == []


# --------------------------------------------------
# COHEN'S KAPPA
# --------------------------------------------------

def test_kappa_perfect_agreement():
    labels = ["correct", "partially", "incorrect", "correct"]
    assert cohen_kappa(labels, labels) == 1.0


def test_kappa_known_value():
    # 2x2: both yes 20, a yes / b no 5, a no / b yes 10, both no 15 (n = 50)
    # po = 0.7, pe = 0.5*0.6 + 0.5*0.4 = 0.5, kappa = 0.4
    a = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_chance_agreement_is_zero():
    a = ["correct", "correct", "incorrect", "incorrect"]
    b = ["correct", "incorrect", "correct", "incorrect"]
    assert cohen_kappa(a, b) == pytest.approx(0.0)


def test_kappa_same_single_label():
    assert cohen_kappa(["correct"] * 3, ["correct"] * 3) == 1.0


# --------------------------------------------------
# BOOTSTRAP AND SAMPLING
# --------------------------------------------------

def test_bootstrap_ci_is_reproducible_and_contains_the_mean():
    values = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1] * 5
    low, high = bootstrap_ci(values)
    assert (low, high) == bootstrap_ci(values)
    assert low < np.mean(values) < high
    assert 0 <= low and high <= 1


def test_bootstrap_ci_of_constant_values():
    assert bootstrap_ci([0.5] * 10) == (0.5, 0.5)
    assert all(math.isnan(x) for x in bootstrap_ci([]))


def test_human_check_sample_is_20_percent_and_reproducible():
    items = list(range(800))
    sample = sample_for_human_check(items)
    assert len(sample) == 160
    assert sample == sample_for_human_check(items)
    assert sample == sorted(sample)
