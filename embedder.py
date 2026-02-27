"""
src/embedding/embedder.py

Batch embedding pipeline + query embedding.

Usage (CLI):
    python -m src.embedding.embedder --input data/processed/products.jsonl

Design notes:
- Uses text-embedding-3-small by default (1536 dims, good cost/quality)
- For multilingual FR/EN catalog: works well, tested on both languages
- Batches of 100 to stay within OpenAI rate limits
- Retries with exponential backoff on rate limit errors
"""

from __future__ import annotations

import os
import json
import time
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict

from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMS = int(os.getenv("EMBEDDING_DIMS", 1536))
BATCH_SIZE = 100


client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ---------------------------------------------------------------------------
# Core embedding functions
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], retries: int = 3) -> list[list[float]]:
    """Embed a batch of texts. Retries on rate limit with backoff."""
    for attempt in range(retries):
        try:
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts,
                dimensions=EMBEDDING_DIMS,
            )
            return [e.embedding for e in response.data]
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** attempt
                log.warning(f"Embedding error (attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


def embed_query(query: str) -> list[float]:
    """Embed a single search query."""
    return embed_texts([query])[0]


# ---------------------------------------------------------------------------
# Batch pipeline: JSONL → embeddings → upsert to pgvector
# ---------------------------------------------------------------------------

def run_embedding_pipeline(input_path: str | Path, batch_size: int = BATCH_SIZE) -> None:
    """
    Read enriched products from JSONL, embed in batches, upsert to pgvector.
    
    Expects ProductRecord dicts with 'embeddable_text' already set by enricher.py
    """
    from src.ingestion.loader import ProductRecord
    from src.ingestion.enricher import enrich_products
    from src.retrieval.vector_store import upsert_products, init_db

    # Load products
    records = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rec = ProductRecord(**{k: v for k, v in d.items() if k in ProductRecord.__dataclass_fields__})
            records.append(rec)

    log.info(f"Loaded {len(records)} products from {input_path}")

    # Ensure embeddable_text is set
    records = enrich_products(records)

    # Init DB schema
    init_db()

    # Embed + upsert in batches
    total = len(records)
    for i in tqdm(range(0, total, batch_size), desc="Embedding"):
        batch = records[i : i + batch_size]
        texts = [r.embeddable_text for r in batch]
        embeddings = embed_texts(texts)
        upsert_products(batch, embeddings)

    log.info(f"✅ Embedded and stored {total} products")

    # Rebuild BM25 index
    _rebuild_bm25_index()


def _rebuild_bm25_index() -> None:
    from src.retrieval.vector_store import get_all_texts
    from src.retrieval.bm25 import bm25_index

    log.info("Rebuilding BM25 index...")
    id_text_pairs = get_all_texts()
    bm25_index.build(id_text_pairs)
    bm25_index.save("data/processed/bm25_index.pkl")
    log.info("BM25 index saved to data/processed/bm25_index.pkl")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/products.jsonl")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    run_embedding_pipeline(args.input, args.batch_size)
