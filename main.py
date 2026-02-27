"""
src/api/main.py

FastAPI application — main search endpoints.

Endpoints:
    POST /search          — retailer or brand search
    GET  /health          — health check + index stats
    POST /search/batch    — batch search for eval harness

Run:
    uvicorn src.api.main:app --reload --port 8000
"""

import time
import logging
import os
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Startup: load BM25 index
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load BM25 index on startup."""
    from src.retrieval.bm25 import bm25_index
    from src.retrieval.vector_store import get_all_texts

    bm25_path = "data/processed/bm25_index.pkl"
    if os.path.exists(bm25_path):
        bm25_index.load(bm25_path)
        log.info("BM25 index loaded from disk")
    else:
        log.info("Building BM25 index from database...")
        id_text_pairs = get_all_texts()
        if id_text_pairs:
            bm25_index.build(id_text_pairs)
            bm25_index.save(bm25_path)
        else:
            log.warning("No products in database — run the embedding pipeline first")
    yield


app = FastAPI(
    title="Ankorstore Intelligent Product Search",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class SearchFilters(BaseModel):
    max_price: Optional[float] = None
    min_price: Optional[float] = None
    category_l1: Optional[str] = None
    brand: Optional[str] = None
    is_discounted: Optional[bool] = None
    language: Optional[str] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    user_type: Literal["retailer", "brand"] = "retailer"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    brand_name: Optional[str] = None  # for brand user_type
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=5, ge=1, le=20)


class ProductCard(BaseModel):
    product_id: str
    product_name: str
    brand: Optional[str]
    price: Optional[float]
    discount_pct: Optional[int]
    seller_rating: Optional[float]
    num_reviews: Optional[int]
    category_l1: Optional[str]
    category_l2: Optional[str]
    img_url: Optional[str]
    rrf_score: Optional[float]
    rerank_score: Optional[float]


class SearchResponse(BaseModel):
    query: str
    user_type: str
    retrieved_count: int
    results: list[ProductCard]
    llm_response: dict
    latency_ms: int
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    from src.retrieval.bm25 import bm25_index
    return {
        "status": "ok",
        "bm25_docs": len(bm25_index.product_ids),
    }


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    from src.generation.chain import search as rag_search

    start = time.time()

    filters = {k: v for k, v in req.filters.model_dump().items() if v is not None}

    result = rag_search(
        query=req.query,
        user_type=req.user_type,
        filters=filters or None,
        brand_name=req.brand_name,
        rerank_top_n=req.page_size,
    )

    if result.get("error"):
        raise HTTPException(status_code=500, detail=result["error"])

    latency_ms = int((time.time() - start) * 1000)

    # Map results to Pydantic model (safe, ignores extra fields)
    product_cards = [
        ProductCard(**{k: v for k, v in r.items() if k in ProductCard.model_fields})
        for r in result.get("results", [])
    ]

    return SearchResponse(
        query=req.query,
        user_type=req.user_type,
        retrieved_count=result.get("retrieved_count", 0),
        results=product_cards,
        llm_response=result.get("llm_response", {}),
        latency_ms=latency_ms,
        error=result.get("error"),
    )


@app.post("/search/batch")
async def batch_search(requests: list[SearchRequest]):
    """For eval harness — run multiple searches in one call."""
    results = []
    for req in requests[:50]:  # cap at 50
        try:
            result = await search(req)
            results.append(result)
        except Exception as e:
            results.append({"query": req.query, "error": str(e)})
    return results
