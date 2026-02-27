"""
src/retrieval/hybrid.py

Hybrid retrieval: combines dense (semantic) + sparse (BM25) results
using Reciprocal Rank Fusion (RRF).

RRF formula: score(d) = Σ 1 / (k + rank(d))
where k=60 is a constant that dampens the impact of high ranks.

Why RRF?
- No need to tune weights between dense and sparse
- Robust to score scale differences
- Consistently outperforms linear combination in practice
"""

import os
import logging
from typing import Optional, Literal

from src.retrieval.vector_store import semantic_search
from src.retrieval.bm25 import bm25_index
from src.embedding.embedder import embed_query

log = logging.getLogger(__name__)

RRF_K = 60  # Standard RRF constant


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    id_key: str = "product_id",
    k: int = RRF_K,
) -> list[dict]:
    """
    Fuse multiple ranked lists into one using RRF.
    
    Args:
        result_lists: List of ranked result lists. Each item must have id_key.
        id_key: The field used as document identifier.
        k: RRF smoothing constant (default 60).
    
    Returns:
        Merged list sorted by RRF score, descending.
    """
    scores: dict[str, float] = {}
    doc_data: dict[str, dict] = {}

    for ranked_list in result_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = doc[id_key]
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
            # Keep doc data from whichever list has richer fields
            if doc_id not in doc_data or len(doc) > len(doc_data[doc_id]):
                doc_data[doc_id] = doc

    merged = [
        {**doc_data[doc_id], "rrf_score": score}
        for doc_id, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return merged


# ---------------------------------------------------------------------------
# Main hybrid search entry point
# ---------------------------------------------------------------------------

def hybrid_search(
    query: str,
    user_type: Literal["retailer", "brand"] = "retailer",
    filters: Optional[dict] = None,
    top_k: int = 20,
) -> list[dict]:
    """
    Two-stage hybrid retrieval for the marketplace.
    
    Args:
        query: Raw user query (EN or FR)
        user_type: "retailer" or "brand" — affects default filters
        filters: Optional metadata filters (price range, category, etc.)
        top_k: Number of candidates to retrieve before reranking
    
    Returns:
        List of product dicts sorted by RRF score, length = top_k

    Filters supported:
        max_price, min_price, category_l1, brand, is_discounted, language
    """
    if filters is None:
        filters = {}

    # --- 1. Embed query ---
    query_embedding = embed_query(query)

    # --- 2. Dense retrieval ---
    dense_results = semantic_search(
        query_embedding=query_embedding,
        top_k=top_k * 2,  # over-fetch before fusion
        filters=filters,
    )
    log.debug(f"Dense: {len(dense_results)} results")

    # --- 3. Sparse retrieval (BM25) ---
    sparse_results = bm25_index.search(query, top_k=top_k * 2)
    log.debug(f"Sparse: {len(sparse_results)} results")

    # --- 4. RRF fusion ---
    fused = reciprocal_rank_fusion([dense_results, sparse_results])

    # --- 5. Post-fusion filter (for BM25 results that bypass SQL filters) ---
    if filters:
        fused = _apply_filters_post_fusion(fused, filters)

    log.info(f"Hybrid search '{query}' → {len(fused[:top_k])} results")
    return fused[:top_k]


def _apply_filters_post_fusion(results: list[dict], filters: dict) -> list[dict]:
    """Apply filters to BM25 results that bypassed SQL filtering."""
    out = []
    for r in results:
        if "max_price" in filters and r.get("price") and r["price"] > filters["max_price"]:
            continue
        if "min_price" in filters and r.get("price") and r["price"] < filters["min_price"]:
            continue
        if "is_discounted" in filters and r.get("is_discounted") != filters["is_discounted"]:
            continue
        if "category_l1" in filters and r.get("category_l1", "").lower() != filters["category_l1"].lower():
            continue
        out.append(r)
    return out
