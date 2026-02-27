"""
src/reranking/reranker.py

Cohere cross-encoder reranking — second stage after hybrid retrieval.

Why rerank?
- Embedding similarity is good for recall, not precision
- Cross-encoders read (query, document) jointly → much better relevance scoring
- Reduces top-20 candidates to top-5 for the LLM context window

Cost: ~$1 per 1000 searches (rerank-english-v3.0 on 20 docs)
Alternative if no Cohere: use cross-encoder/ms-marco-MiniLM-L-6-v2 locally
"""

import os
import logging
from typing import Optional

import cohere
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

RERANK_MODEL = "rerank-multilingual-v3.0"  # handles EN+FR
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", 5))


def get_cohere_client() -> Optional[cohere.Client]:
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        log.warning("COHERE_API_KEY not set — reranking disabled, using retrieval order")
        return None
    return cohere.Client(api_key)


_co = None


def rerank(
    query: str,
    candidates: list[dict],
    top_n: int = RERANK_TOP_N,
    text_field: str = "embeddable_text",
) -> list[dict]:
    """
    Rerank candidates using Cohere cross-encoder.
    
    Falls back to retrieval order if Cohere is unavailable.
    
    Args:
        query: Search query
        candidates: List of product dicts from hybrid search
        top_n: How many to return after reranking
        text_field: Which field contains the text to rerank on
    
    Returns:
        Top-n products sorted by reranking relevance
    """
    global _co
    if _co is None:
        _co = get_cohere_client()

    if _co is None or not candidates:
        return candidates[:top_n]

    docs = [c.get(text_field, c.get("product_name", "")) for c in candidates]

    try:
        result = _co.rerank(
            query=query,
            documents=docs,
            model=RERANK_MODEL,
            top_n=top_n,
        )
        reranked = [
            {**candidates[r.index], "rerank_score": r.relevance_score}
            for r in result.results
        ]
        log.debug(f"Reranked {len(candidates)} → {len(reranked)} results")
        return reranked

    except Exception as e:
        log.warning(f"Reranking failed: {e}. Using retrieval order.")
        return candidates[:top_n]
