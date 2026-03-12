"""
src/retrieval/bm25.py

BM25 sparse retrieval.
"""

from __future__ import annotations

import re
import logging
import pickle
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from src.retrieval.vector_store import get_all_texts

log = logging.getLogger(__name__)

STOPWORDS = {
    # EN
    "a", "an", "the", "and", "or", "of", "in", "for", "to", "with", "is", "are",
    "at", "by", "on", "this", "that", "it", "its", "be", "as", "from",
    # FR
    "un", "une", "le", "la", "les", "de", "du", "des", "et", "ou", "en",
    "pour", "avec", "est", "sont", "ce", "cette", "il", "elle", "par",
    # extra FR for pricing / generic terms
    "pas", "cher", "sans",
}


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self):
        self.index: Optional[BM25Okapi] = None
        self.product_ids: list[str] = []

    def build(self, id_text_pairs: list[tuple[str, str]]) -> None:
        self.product_ids = [pid for pid, _ in id_text_pairs]
        tokenized_corpus = [tokenize(text) for _, text in id_text_pairs]
        self.index = BM25Okapi(tokenized_corpus)
        log.info(f"BM25 index built: {len(self.product_ids)} documents")

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        if self.index is None:
            raise RuntimeError("BM25 index not built. Call .build() first.")

        tokens = tokenize(query)
        if not tokens:
            return []

        scores = self.index.get_scores(tokens)
        results = [
            {"product_id": pid, "bm25_score": float(score)}
            for pid, score in zip(self.product_ids, scores)
            if score > 0
        ]
        results.sort(key=lambda x: x["bm25_score"], reverse=True)
        return results[:top_k]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"index": self.index, "ids": self.product_ids}, f)
        log.info(f"BM25 index saved → {path}")

    def load(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.index = data["index"]
        self.product_ids = data["ids"]
        log.info(f"BM25 index loaded: {len(self.product_ids)} documents")


bm25_index = BM25Index()


def build_bm25_index_from_db() -> BM25Index:
    """
    Load all product embeddable texts from the database and build the
    global BM25 index in memory.

    Returns the global ``bm25_index`` instance for convenience.
    """
    id_text_pairs = get_all_texts()
    if not id_text_pairs:
        log.warning("No products found in database when building BM25 index")
        bm25_index.index = None
        bm25_index.product_ids = []
        return bm25_index

    bm25_index.build(id_text_pairs)
    return bm25_index

