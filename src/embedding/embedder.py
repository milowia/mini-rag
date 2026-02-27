"""
src/embedding/embedder.py

Batch embedding pipeline + query embedding.
"""

from __future__ import annotations

import os
import json
import time
import logging
import argparse
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(".env", override=False)
load_dotenv(".env.example", override=False)
log = logging.getLogger(__name__)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMS = int(os.getenv("EMBEDDING_DIMS", 1536))
BATCH_SIZE = 100


def _mock_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Deterministic fake embeddings for smoke tests without OpenAI credentials.
    Not suitable for real retrieval quality.
    """
    import hashlib
    import random

    out: list[list[float]] = []
    for t in texts:
        seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed)
        vec = [rng.uniform(-1.0, 1.0) for _ in range(EMBEDDING_DIMS)]
        out.append(vec)
    return out


def embed_texts(texts: list[str], retries: int = 3, mock: bool = False) -> list[list[float]]:
    if mock:
        return _mock_embeddings(texts)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Set it in your environment (or create a .env file), "
            "or run with --mock-embeddings for a DB smoke test."
        )

    # Safe diagnostics (no secret printed)
    import hashlib
    key_fp = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
    log.info(
        "Using OPENAI_API_KEY (len=%s, sha256_12=%s, has_space=%s, has_quote=%s)",
        len(api_key),
        key_fp,
        (" " in api_key),
        ("\"" in api_key or "'" in api_key),
    )

    client = OpenAI(api_key=api_key)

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
    return embed_texts([query])[0]


def run_embedding_pipeline(
    input_path: str | Path,
    batch_size: int = BATCH_SIZE,
    mock_embeddings: bool = False,
) -> None:
    from src.ingestion.loader import ProductRecord
    from src.ingestion.enricher import enrich_products
    from src.retrieval.vector_store import upsert_products, init_db

    records: list[ProductRecord] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rec = ProductRecord(**{k: v for k, v in d.items() if k in ProductRecord.__dataclass_fields__})
            records.append(rec)

    log.info(f"Loaded {len(records)} products from {input_path}")

    records = enrich_products(records)
    init_db()

    total = len(records)
    for i in tqdm(range(0, total, batch_size), desc="Embedding"):
        batch = records[i : i + batch_size]
        texts = [r.embeddable_text for r in batch]
        embeddings = embed_texts(texts, mock=mock_embeddings)
        upsert_products(batch, embeddings)

    log.info(f"✅ Embedded and stored {total} products")
    _rebuild_bm25_index()


def _rebuild_bm25_index() -> None:
    from src.retrieval.vector_store import get_all_texts
    from src.retrieval.bm25 import bm25_index

    log.info("Rebuilding BM25 index...")
    id_text_pairs = get_all_texts()
    bm25_index.build(id_text_pairs)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    bm25_index.save("data/processed/bm25_index.pkl")
    log.info("BM25 index saved to data/processed/bm25_index.pkl")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/products.jsonl")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--mock-embeddings",
        action="store_true",
        help="Use deterministic fake embeddings (no OpenAI calls).",
    )
    args = parser.parse_args()

    run_embedding_pipeline(args.input, args.batch_size, mock_embeddings=args.mock_embeddings)
