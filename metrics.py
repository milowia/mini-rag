"""
src/eval/metrics.py

Search quality metrics:
- NDCG@K  : Normalized Discounted Cumulative Gain
- MRR     : Mean Reciprocal Rank  
- Recall@K: Fraction of relevant items found in top-K
"""

import math
from typing import Optional


def dcg(relevances: list[float], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    return sum(
        rel / math.log2(i + 2)  # i+2 because 0-indexed, log base starts at 1
        for i, rel in enumerate(relevances[:k])
    )


def ndcg(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5,
    graded: Optional[dict[str, float]] = None,
) -> float:
    """
    NDCG@K — measures ranking quality.
    
    Args:
        retrieved_ids: Ordered list of returned product IDs
        relevant_ids:  Ground truth relevant product IDs
        k:             Cutoff rank
        graded:        Optional {product_id: relevance_score} for graded relevance.
                       If None, binary relevance (1 if in relevant_ids, else 0).
    
    Returns float in [0, 1]. 1.0 = perfect ranking.
    """
    relevant_set = set(relevant_ids)

    def get_relevance(pid: str) -> float:
        if graded:
            return graded.get(pid, 0.0)
        return 1.0 if pid in relevant_set else 0.0

    # Actual DCG
    retrieved_relevances = [get_relevance(pid) for pid in retrieved_ids[:k]]
    actual_dcg = dcg(retrieved_relevances, k)

    # Ideal DCG
    if graded:
        ideal_scores = sorted([graded.get(pid, 0) for pid in relevant_ids], reverse=True)
    else:
        ideal_scores = [1.0] * min(len(relevant_ids), k)
    
    ideal_dcg = dcg(ideal_scores, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def mrr(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """
    Mean Reciprocal Rank — rank of the first relevant result.
    Returns 0 if no relevant result found.
    """
    relevant_set = set(relevant_ids)
    for i, pid in enumerate(retrieved_ids):
        if pid in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 20) -> float:
    """
    Recall@K — fraction of relevant items found in top-K retrieved.
    """
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    found = sum(1 for pid in retrieved_ids[:k] if pid in relevant_set)
    return found / len(relevant_ids)


def compute_all_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k_values: list[int] = [5, 10, 20],
) -> dict:
    """Compute full metrics report for one query."""
    return {
        "ndcg_5": ndcg(retrieved_ids, relevant_ids, k=5),
        "ndcg_10": ndcg(retrieved_ids, relevant_ids, k=10),
        "mrr": mrr(retrieved_ids, relevant_ids),
        **{f"recall_{k}": recall_at_k(retrieved_ids, relevant_ids, k=k) for k in k_values},
    }


def aggregate_metrics(per_query_metrics: list[dict]) -> dict:
    """Average metrics across all queries."""
    if not per_query_metrics:
        return {}
    keys = per_query_metrics[0].keys()
    return {
        key: round(sum(m[key] for m in per_query_metrics) / len(per_query_metrics), 4)
        for key in keys
    }
