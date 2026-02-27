"""
src/retrieval/vector_store.py

pgvector-based vector store.

Setup:
    1. Install postgres + pgvector extension
    2. Run: CREATE EXTENSION vector; (once per DB)
    3. Set DATABASE_URL in .env
    
    Or use Docker:
    docker run -e POSTGRES_PASSWORD=pass -p 5432:5432 pgvector/pgvector:pg16
"""

import os
import json
import logging
from typing import Optional
from dataclasses import asdict

import numpy as np
from sqlalchemy import create_engine, text, event
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

try:
    # Original import path (upstream project structure)
    from src.ingestion.loader import ProductRecord
except ModuleNotFoundError:
    # Local flat-layout fallback used in this repo
    from loader import ProductRecord

load_dotenv()
log = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:pass@localhost:5432/ankorstore_rag")
DIMS = int(os.getenv("EMBEDDING_DIMS", 1536))

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(bind=engine)

try:
    from pgvector.psycopg2 import register_vector  # type: ignore

    @event.listens_for(engine, "connect")
    def _register_vector(dbapi_connection, _connection_record):
        register_vector(dbapi_connection)
except Exception:
    pass


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

DDL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS products (
    product_id      TEXT PRIMARY KEY,
    product_name    TEXT NOT NULL,
    brand           TEXT,
    price           FLOAT,
    old_price       FLOAT,
    discount_pct    INT,
    is_discounted   BOOLEAN DEFAULT FALSE,
    seller_rating   FLOAT,
    num_reviews     INT,
    category_l1     TEXT,
    category_l2     TEXT,
    category_l3     TEXT,
    is_jumia_store  BOOLEAN DEFAULT FALSE,
    img_url         TEXT,
    language        TEXT DEFAULT 'fr',
    embeddable_text TEXT,
    metadata        JSONB,
    embedding       vector({DIMS})
);

-- IVFFlat index for fast approximate search (rebuild after bulk insert)
CREATE INDEX IF NOT EXISTS products_embedding_idx
    ON products USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
"""


def init_db() -> None:
    with engine.connect() as conn:
        conn.execute(text(DDL))
        conn.commit()
    log.info("Database initialized")


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _vector_literal(vec: list[float]) -> str:
    """Convert a Python list of floats to a pgvector string literal, e.g. '[0.1,0.2,0.3]'."""
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def upsert_products(products: list[ProductRecord], embeddings: list[list[float]]) -> None:
    """Insert or update products with their embeddings."""
    assert len(products) == len(embeddings), "products/embeddings length mismatch"

    sql = text("""
        INSERT INTO products (
            product_id, product_name, brand, price, old_price, discount_pct,
            is_discounted, seller_rating, num_reviews, category_l1, category_l2,
            category_l3, is_jumia_store, img_url, language, embeddable_text,
            metadata, embedding
        ) VALUES (
            :product_id, :product_name, :brand, :price, :old_price, :discount_pct,
            :is_discounted, :seller_rating, :num_reviews, :category_l1, :category_l2,
            :category_l3, :is_jumia_store, :img_url, :language, :embeddable_text,
            :metadata, :embedding
        )
        ON CONFLICT (product_id) DO UPDATE SET
            product_name    = EXCLUDED.product_name,
            brand           = EXCLUDED.brand,
            price           = EXCLUDED.price,
            discount_pct    = EXCLUDED.discount_pct,
            is_discounted   = EXCLUDED.is_discounted,
            seller_rating   = EXCLUDED.seller_rating,
            num_reviews     = EXCLUDED.num_reviews,
            embeddable_text = EXCLUDED.embeddable_text,
            embedding       = EXCLUDED.embedding,
            metadata        = EXCLUDED.metadata
    """)

    with Session() as session:
        for product, embedding in zip(products, embeddings):
            d = asdict(product)
            session.execute(sql, {
                **d,
                "embedding": embedding,
                "metadata": json.dumps({
                    "img_url": product.img_url,
                    "specific_category": product.specific_category,
                })
            })
        session.commit()

    log.info(f"Upserted {len(products)} products")


# ---------------------------------------------------------------------------
# Read — semantic search
# ---------------------------------------------------------------------------

def semantic_search(
    query_embedding: list[float],
    top_k: int = 20,
    filters: Optional[dict] = None,
) -> list[dict]:
    """
    Dense vector search with optional metadata filters.
    
    Supported filters:
        max_price: float
        min_price: float
        category_l1: str
        brand: str
        is_discounted: bool
        language: str
    """
    where_clauses = []
    embedding_literal = _vector_literal(query_embedding)
    params: dict = {"top_k": top_k}

    if filters:
        if "max_price" in filters:
            where_clauses.append("price <= :max_price")
            params["max_price"] = filters["max_price"]
        if "min_price" in filters:
            where_clauses.append("price >= :min_price")
            params["min_price"] = filters["min_price"]
        if "category_l1" in filters:
            where_clauses.append("category_l1 ILIKE :category_l1")
            params["category_l1"] = filters["category_l1"]
        if "brand" in filters:
            where_clauses.append("brand ILIKE :brand")
            params["brand"] = f"%{filters['brand']}%"
        if "is_discounted" in filters:
            where_clauses.append("is_discounted = :is_discounted")
            params["is_discounted"] = filters["is_discounted"]
        if "language" in filters:
            where_clauses.append("language = :language")
            params["language"] = filters["language"]

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    sql = text(f"""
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
            embeddable_text,
            1 - (embedding <=> '{embedding_literal}'::vector) AS score
        FROM products
        {where_sql}
        ORDER BY embedding <=> '{embedding_literal}'::vector
        LIMIT :top_k
    """)

    with Session() as session:
        session.execute(text("SET LOCAL ivfflat.probes = 10"))
        rows = session.execute(sql, params).fetchall()

    return [dict(r._mapping) for r in rows]


def get_all_texts() -> list[tuple[str, str]]:
    """Return (product_id, embeddable_text) for all products — used to build BM25 index."""
    with Session() as session:
        rows = session.execute(text("SELECT product_id, embeddable_text FROM products")).fetchall()
    return [(r.product_id, r.embeddable_text) for r in rows]
