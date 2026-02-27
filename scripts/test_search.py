"""
Quick manual test script:

Embeds the query 'produits ménagers écologiques' and runs a pgvector similarity
search against the products table, returning the top 5 matches.

Usage:
    python3 scripts/test_search.py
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

    from src.embedding.embedder import embed_query
    from src.retrieval.vector_store import semantic_search

    query = "produits ménagers écologiques"
    print(f"Query: {query!r}")

    # 1) Embed the query
    embedding = embed_query(query)

    # 2) Vector search in pgvector
    results = semantic_search(query_embedding=embedding, top_k=5)

# 3) Pretty-print top results
    print(f"\nRaw results count: {len(results)}")
    print("\nTop 5 similar products:\n")
    for i, r in enumerate(results, start=1):
        print(f"{i}. {r.get('product_name')}  (brand={r.get('brand')}, category_l1={r.get('category_l1')})")
        score = r.get('score')
        print(f"   similarity: {score:.4f if score is not None else 'None'}")
        print()


if __name__ == "__main__":
    main()

