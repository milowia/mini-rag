"""
Quick manual test script for hybrid search.

- Uses hybrid dense + BM25 search (RRF fusion)
- Caches the BM25 index in memory
- Supports multiple queries in a single run, separated by ',' or ';'

Usage:
    python3 scripts/test_search.py "téléphone pas cher, produits ménagers écologiques; jouets éducatifs pour enfants"
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv


# Ensure project root is on sys.path so we can import src.*
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


def main() -> None:
    # Load env vars (API keys, DATABASE_URL, etc.)
    load_dotenv(".env", override=False)
    load_dotenv(".env.example", override=False)

    from src.retrieval.hybrid import hybrid_search
    from src.retrieval.bm25 import build_bm25_index_from_db

    # Pre-build BM25 index once at startup so it can be reused for
    # multiple queries within the same run.
    build_bm25_index_from_db()

    # Collect all CLI arguments into a single string, then split on
    # ',' or ';' to support multiple queries in one run.
    raw = " ".join(sys.argv[1:])
    if not raw:
        raw = "téléphone pas cher"

    # Split on ',' or ';', strip whitespace, and drop empty segments.
    import re

    query_strings = [
        q.strip()
        for q in re.split(r"[;,]", raw)
        if q.strip()
    ]

    for query in query_strings:
        print(f"\n=== Query: {query!r} ===")

        # Run hybrid retrieval and print only hybrid results
        result_sets = hybrid_search(query=query, top_k=5)
        hybrid_results = result_sets["hybrid"]

        # Pretty-print hybrid results
        print("\n--- Hybrid (dense + BM25) top 5 ---\n")
        for i, r in enumerate(hybrid_results, start=1):
            print(f"{i}. [{r.get('product_id')}] {r.get('product_name')}  (brand={r.get('brand')}, category_l1={r.get('category_l1')})")
            hybrid_score = r.get("hybrid_score")
            dense_score = r.get("score")
            bm25_score = r.get("bm25_score")
            print(
                f"   hybrid_score={f'{hybrid_score:.4f}' if hybrid_score is not None else 'None'}  "
                f"dense_score={f'{dense_score:.4f}' if dense_score is not None else 'None'}  "
                f"bm25_score={f'{bm25_score:.4f}' if bm25_score is not None else 'None'}"
            )
            print()


if __name__ == "__main__":
    main()

