"""Retrieval evaluation metrics and benchmark aggregation."""

from dataclasses import dataclass
import math


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Return unique items preserving their first-seen order."""
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def hit_at_k(ranked_sources: list[str], expected: set[str], k: int) -> bool:
    """True if any of the first k results comes from an expected document."""
    if k <= 0 or not expected:
        return False
    return any(source in expected for source in ranked_sources[:k])


def reciprocal_rank(ranked_sources: list[str], expected: set[str]) -> float:
    """Return 1/position of the first correct result, or 0 if none."""
    if not expected:
        return 0.0
    for position, source in enumerate(ranked_sources, start=1):
        if source in expected:
            return 1.0 / position
    return 0.0


def recall_at_k(ranked_sources: list[str], expected: set[str], k: int) -> float:
    """Fraction of expected documents found within the top k unique sources."""
    if k <= 0 or not expected:
        return 0.0
    top_k = set(ranked_sources[:k])
    return len(top_k & expected) / len(expected)


def precision_at_k(ranked_sources: list[str], expected: set[str], k: int) -> float:
    """Fraction of the top k results that belong to expected documents."""
    if k <= 0 or not expected:
        return 0.0
    window = ranked_sources[:k]
    if not window:
        return 0.0
    hits = sum(1 for source in window if source in expected)
    return hits / len(window)


def average_precision(ranked_sources: list[str], expected: set[str]) -> float:
    """Compute Average Precision (AP) over unique ranked sources for binary relevance."""
    if not expected:
        return 0.0
    unique_sources = _dedupe_preserve_order(ranked_sources)
    hits = 0
    sum_precisions = 0.0
    for position, source in enumerate(unique_sources, start=1):
        if source in expected:
            hits += 1
            sum_precisions += hits / position
    return sum_precisions / len(expected)


def ndcg_at_k(
    ranked_sources: list[str],
    expected: set[str],
    k: int,
    gains: dict[str, float] | None = None,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at k over unique sources."""
    if k <= 0 or not expected:
        return 0.0

    def rel(source: str) -> float:
        if gains is not None:
            return gains.get(source, 0.0)
        return 1.0 if source in expected else 0.0

    unique_sources = _dedupe_preserve_order(ranked_sources)[:k]
    dcg = sum(
        rel(source) / math.log2(rank + 1)
        for rank, source in enumerate(unique_sources, start=1)
    )
    ideal_rels = sorted((rel(doc) for doc in expected), reverse=True)[:k]
    idcg = sum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(ideal_rels, start=1)
    )
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def first_relevant_rank(ranked_sources: list[str], expected: set[str]) -> int | None:
    """Return 1-based rank of the first expected source, or None if absent."""
    if not expected:
        return None
    for position, source in enumerate(ranked_sources, start=1):
        if source in expected:
            return position
    return None


@dataclass(frozen=True)
class EvalCase:
    """Single evaluation item from questions_public.json."""

    question: str
    expected_sources: set[str]
    ranked_sources: list[str]


@dataclass(frozen=True)
class EvalReport:
    """Aggregated retrieval metrics across a benchmark."""

    total_cases: int
    retrieval_cases: int
    abstain_cases: int
    k: int
    hit_rate_at_k: float
    mrr: float
    map_score: float
    recall_at_k: float
    precision_at_k: float
    ndcg_at_k: float


def summarize_results(cases: list[EvalCase], k: int) -> EvalReport:
    """Aggregate metrics over answerable cases; count empty-expected as abstain."""
    answerable = [c for c in cases if c.expected_sources]
    abstain_count = len(cases) - len(answerable)

    if not answerable:
        return EvalReport(
            total_cases=len(cases),
            retrieval_cases=0,
            abstain_cases=abstain_count,
            k=k,
            hit_rate_at_k=0.0,
            mrr=0.0,
            map_score=0.0,
            recall_at_k=0.0,
            precision_at_k=0.0,
            ndcg_at_k=0.0,
        )

    n = len(answerable)
    return EvalReport(
        total_cases=len(cases),
        retrieval_cases=n,
        abstain_cases=abstain_count,
        k=k,
        hit_rate_at_k=sum(
            1.0 for c in answerable if hit_at_k(c.ranked_sources, c.expected_sources, k)
        )
        / n,
        mrr=sum(reciprocal_rank(c.ranked_sources, c.expected_sources) for c in answerable)
        / n,
        map_score=sum(
            average_precision(c.ranked_sources, c.expected_sources) for c in answerable
        )
        / n,
        recall_at_k=sum(
            recall_at_k(c.ranked_sources, c.expected_sources, k) for c in answerable
        )
        / n,
        precision_at_k=sum(
            precision_at_k(c.ranked_sources, c.expected_sources, k) for c in answerable
        )
        / n,
        ndcg_at_k=sum(
            ndcg_at_k(c.ranked_sources, c.expected_sources, k) for c in answerable
        )
        / n,
    )
