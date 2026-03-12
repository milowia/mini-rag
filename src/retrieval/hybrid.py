"""
src/retrieval/hybrid.py

Hybrid retrieval that fuses dense pgvector similarity with BM25 sparse scores
using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

from sqlalchemy import text

from src.embedding.embedder import embed_query
from src.retrieval.vector_store import semantic_search, Session
from src.retrieval.bm25 import bm25_index, build_bm25_index_from_db

log = logging.getLogger(__name__)


def _ensure_bm25_built() -> None:
    """
    Lazily build the global BM25 index from the database if needed.

    This keeps the index cached in memory across multiple searches within
    the same process while avoiding unnecessary rebuilds on every call.
    """
    if bm25_index.index is None or not bm25_index.product_ids:
        log.info("Building BM25 index from database for hybrid search")
        build_bm25_index_from_db()


def _fetch_products_by_ids(product_ids: List[str]) -> Dict[str, Dict]:
    """
    Fetch full product rows for the given IDs from the products table.

    Returns a mapping product_id -> row_dict. Any IDs that no longer exist
    in the database are simply omitted from the mapping.
    """
    # De-duplicate while preserving order
    unique_ids: List[str] = []
    seen = set()
    for pid in product_ids:
        if pid not in seen:
            seen.add(pid)
            unique_ids.append(pid)

    if not unique_ids:
        return {}

    placeholders = ", ".join(f":pid_{i}" for i in range(len(unique_ids)))
    sql = text(
        f"""
        SELECT
            product_id,
            product_name,
            brand,
            price,
            discount_pct,
            is_discounted,
            seller_rating,
            num_reviews,
            category_l1,
            category_l2,
            category_l3,
            img_url,
            language,
            embeddable_text
        FROM products
        WHERE product_id IN ({placeholders})
        """
    )
    params = {f"pid_{i}": pid for i, pid in enumerate(unique_ids)}

    with Session() as session:
        rows = session.execute(sql, params).fetchall()

    return {r.product_id: dict(r._mapping) for r in rows}


def _rrf_fuse(
    dense_results: List[Dict],
    sparse_results: List[Dict],
    db_rows_for_sparse_only: Dict[str, Dict],
    top_k: int,
    k: int = 60,
) -> List[Dict]:
    """
    Apply Reciprocal Rank Fusion (RRF) over dense + sparse results.

    RRF score per document d is:
        sum_systems 1 / (k + rank_system(d))
    """
    # Rank maps: product_id -> rank (1-based)
    dense_ranks: Dict[str, int] = {
        r["product_id"]: i + 1 for i, r in enumerate(dense_results)
    }
    sparse_ranks: Dict[str, int] = {
        r["product_id"]: i + 1 for i, r in enumerate(sparse_results)
    }

    # Start from dense results so we always have full metadata rows
    fused: Dict[str, Dict] = {}
    for r in dense_results:
        pid = r["product_id"]
        fused[pid] = dict(r)  # shallow copy
        fused[pid]["bm25_score"] = 0.0

    # Add BM25-only docs (if any). For these, we first fetch full rows
    # from the database; if the product no longer exists in the DB, we
    # simply skip it (ensuring we only return valid products).
    for r in sparse_results:
        pid = r["product_id"]
        if pid not in fused:
            db_row = db_rows_for_sparse_only.get(pid)
            if not db_row:
                # Product ID returned by BM25 no longer exists in DB – skip.
                continue
            # Start from DB row and attach identifier explicitly
            fused[pid] = dict(db_row)
            fused[pid]["product_id"] = pid
        fused[pid]["bm25_score"] = float(r.get("bm25_score", 0.0))

    def rrf_score(pid: str) -> float:
        score = 0.0
        if pid in dense_ranks:
            score += 1.0 / (k + dense_ranks[pid])
        if pid in sparse_ranks:
            score += 1.0 / (k + sparse_ranks[pid])
        return score

    # Attach hybrid_score and sort
    for pid, row in fused.items():
        row["hybrid_score"] = rrf_score(pid)

    ranked: List[Tuple[str, Dict]] = sorted(
        fused.items(), key=lambda kv: kv[1]["hybrid_score"], reverse=True
    )

    return [row for _pid, row in ranked[:top_k]]


def hybrid_search(
    query: str,
    top_k: int = 20,
    rrf_k: int = 60,
) -> Dict[str, List[Dict]]:
    """
    Run dense pgvector search + BM25 sparse search and fuse them with RRF.

    Steps:
      1) Ensure the BM25 index is built once from the current products
         table (via get_all_texts); it is then cached in memory.
      2) Run dense pgvector semantic search.
      3) Run sparse BM25 search.
      4) Fetch full product rows from the DB for any BM25-only hits.
      5) Apply RRF fusion, returning only products that still exist in the DB.

    Returns a dict containing:
        {
            "hybrid":  [fused_results],
            "semantic": [dense_only_results],
            "bm25":    [sparse_only_results],
        }
    """
    # 1) Ensure BM25 index is built and cached in memory
    _ensure_bm25_built()

    # 2) Dense retrieval
    embedding = embed_query(query)
    dense_results = semantic_search(query_embedding=embedding, top_k=top_k)

    dense_ids = {r["product_id"] for r in dense_results}

    # 3) Sparse retrieval (BM25)
    sparse_results = bm25_index.search(query=query, top_k=top_k)

    # 4) Fetch full product rows from DB for BM25-only hits
    bm25_only_ids = [r["product_id"] for r in sparse_results if r["product_id"] not in dense_ids]
    db_rows_for_sparse_only = _fetch_products_by_ids(bm25_only_ids)

    # 5) RRF fusion (only products backed by an existing DB row will be returned)
    fused = _rrf_fuse(
        dense_results=dense_results,
        sparse_results=sparse_results,
        db_rows_for_sparse_only=db_rows_for_sparse_only,
        top_k=top_k,
        k=rrf_k,
    )

    return {
        "hybrid": fused,
        "semantic": dense_results,
        "bm25": sparse_results,
    }

