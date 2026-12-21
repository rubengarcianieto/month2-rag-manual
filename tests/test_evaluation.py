"""Unit tests for retrieval evaluation metrics."""

import pytest

from month2_rag_manual.evaluation import (
    EvalCase,
    average_precision,
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_results,
)


def test_hit_at_k_basic_and_edge_cases() -> None:
    """Hit@k detects expected sources within top k and handles invalid/empty inputs."""
    ranked = ["a.md", "b.md", "c.md"]
    expected = {"b.md", "d.md"}

    assert hit_at_k(ranked, expected, k=1) is False
    assert hit_at_k(ranked, expected, k=2) is True
    assert hit_at_k(ranked, expected, k=0) is False
    assert hit_at_k(ranked, set(), k=3) is False


def test_reciprocal_rank_and_first_relevant_rank() -> None:
    """RR returns 1/rank of first match; first_relevant_rank returns 1-based position."""
    ranked = ["x.md", "y.md", "z.md", "y.md"]

    assert first_relevant_rank(ranked, {"y.md"}) == 2
    assert reciprocal_rank(ranked, {"y.md"}) == pytest.approx(0.5)
    assert first_relevant_rank(ranked, {"missing.md"}) is None
    assert reciprocal_rank(ranked, {"missing.md"}) == 0.0
    assert reciprocal_rank(ranked, set()) == 0.0


def test_recall_at_k_deduplicates_ranked_sources() -> None:
    """Recall@k measures unique expected docs found, not duplicate chunk hits."""
    ranked = ["a.md", "a.md", "b.md"]
    expected = {"a.md", "b.md", "c.md"}

    assert recall_at_k(ranked, expected, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, expected, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, set(), k=3) == 0.0


def test_precision_at_k_counts_window_hits() -> None:
    """Precision@k divides hits in the top-k window by the actual window length."""
    ranked = ["a.md", "x.md"]
    expected = {"a.md"}

    assert precision_at_k(ranked, expected, k=1) == pytest.approx(1.0)
    assert precision_at_k(ranked, expected, k=2) == pytest.approx(0.5)
    assert precision_at_k(ranked, expected, k=5) == pytest.approx(0.5)
    assert precision_at_k([], expected, k=3) == 0.0


def test_average_precision_ranking_order() -> None:
    """AP rewards relevant documents appearing earlier in the ranking."""
    expected = {"a.md", "b.md"}
    good_order = ["a.md", "x.md", "b.md"]
    worse_order = ["x.md", "b.md", "a.md"]

    ap_good = average_precision(good_order, expected)
    ap_worse = average_precision(worse_order, expected)

    assert ap_good == pytest.approx((1.0 + 2 / 3) / 2)
    assert ap_worse == pytest.approx((0.5 + 2 / 3) / 2)
    assert ap_good > ap_worse
    assert average_precision(good_order, set()) == 0.0


def test_ndcg_at_k_binary_and_custom_gains() -> None:
    """nDCG@k is 1.0 for ideal order and respects custom graded gains."""
    ranked = ["a.md", "b.md", "c.md"]
    expected = {"a.md", "b.md"}

    assert ndcg_at_k(ranked, expected, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(["b.md", "a.md"], expected, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(["x.md", "y.md"], expected, k=2) == 0.0

    gains = {"a.md": 3.0, "b.md": 1.0}
    assert ndcg_at_k(["a.md", "b.md"], expected, k=2, gains=gains) == pytest.approx(1.0)
    assert ndcg_at_k(["b.md", "a.md"], expected, k=2, gains=gains) < 1.0


def test_summarize_results_separates_abstain_cases() -> None:
    """Empty expected_sources count as abstain and are excluded from retrieval averages."""
    cases = [
        EvalCase(
            question="Q1",
            expected_sources={"a.md"},
            ranked_sources=["a.md", "b.md"],
        ),
        EvalCase(
            question="Q2",
            expected_sources={"c.md"},
            ranked_sources=["x.md", "c.md"],
        ),
        EvalCase(
            question="Out of corpus",
            expected_sources=set(),
            ranked_sources=["a.md", "b.md"],
        ),
    ]

    report = summarize_results(cases, k=2)

    assert report.total_cases == 3
    assert report.retrieval_cases == 2
    assert report.abstain_cases == 1
    assert report.k == 2
    assert report.hit_rate_at_k == pytest.approx(1.0)
    assert report.mrr == pytest.approx((1.0 + 0.5) / 2)
    assert report.recall_at_k == pytest.approx(1.0)
    assert report.precision_at_k == pytest.approx(0.5)
    assert 0.0 < report.map_score <= 1.0
    assert 0.0 < report.ndcg_at_k <= 1.0


def test_summarize_results_only_abstain_cases() -> None:
    """When all cases have empty expected_sources, retrieval metrics stay zero."""
    cases = [
        EvalCase(question="Neg 1", expected_sources=set(), ranked_sources=["a.md"]),
        EvalCase(question="Neg 2", expected_sources=set(), ranked_sources=["b.md"]),
    ]

    report = summarize_results(cases, k=3)

    assert report.total_cases == 2
    assert report.retrieval_cases == 0
    assert report.abstain_cases == 2
    assert report.hit_rate_at_k == 0.0
    assert report.mrr == 0.0
    assert report.map_score == 0.0
    assert report.recall_at_k == 0.0
    assert report.precision_at_k == 0.0
    assert report.ndcg_at_k == 0.0
