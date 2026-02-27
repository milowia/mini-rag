---
name: ankorstore-marketplace-rag
description: |
  Expert skill for building and iterating on the Ankorstore Intelligent Product Search RAG system — a two-sided marketplace search engine serving both retailers (buyers) and brands (sellers). Use this skill whenever the user is working on any part of the RAG pipeline: data ingestion, embedding, retrieval, reranking, prompt engineering, API design, evaluation, or business impact analysis for Ankorstore's product search. Trigger this skill for anything involving: product catalog vectorization, semantic search over wholesale products, B2B marketplace relevance tuning, Cursor agent mode coding tasks for RAG, or measuring search quality for either the retailer or brand experience. Also trigger when the user wants to think about search business metrics, conversion funnels, or A/B testing for marketplace search.
---

# Ankorstore Intelligent Product Search — Marketplace RAG

## Context

Ankorstore is a B2B wholesale marketplace connecting **independent retailers** (who buy) and **brands** (who sell). This skill covers the full lifecycle of building an Intelligent Product Search RAG system for this two-sided marketplace.

**The core challenge**: A single search query means very different things depending on who's searching:
- A **retailer** searching "organic candles" wants: correct price tiers, MOQ info, lead times, brand reputation, margin potential
- A **brand** searching (in their dashboard) wants: visibility into how their products surface, keyword coverage, competitive placement

---

## Architecture Overview

```
Raw Dataset
    │
    ▼
[1. Ingestion & Chunking]
    │  product catalog → structured chunks with metadata
    ▼
[2. Embedding]
    │  text-embedding-3-large or sentence-transformers
    ▼
[3. Vector Store]
    │  Pinecone / pgvector / Qdrant
    ▼
[4. Retrieval]
    │  hybrid search: dense + sparse (BM25)
    ▼
[5. Reranking]
    │  Cohere rerank / cross-encoder
    ▼
[6. Context Assembly]
    │  product cards → prompt template
    ▼
[7. LLM Response]
    │  structured JSON or natural language
    ▼
[8. Evaluation & Metrics]
```

---

## 1. Data Ingestion

### Product Schema (expected fields)
```python
class Product(BaseModel):
    product_id: str
    brand_id: str
    brand_name: str
    product_name: str
    category: str          # e.g. "Home & Living > Candles"
    subcategory: str
    description: str
    tags: list[str]
    price_wholesale: float
    price_retail: float    # suggested retail
    moq: int               # minimum order quantity
    lead_time_days: int
    in_stock: bool
    country_of_origin: str
    certifications: list[str]  # e.g. ["organic", "vegan", "B-corp"]
    images: list[str]
    created_at: datetime
    updated_at: datetime
```

### Chunking Strategy
**Don't chunk products into fragments.** Each product = one document. Enrich it:

```python
def build_product_document(product: Product) -> str:
    """
    Combine structured fields into a rich text blob for embedding.
    Prioritize fields that affect search relevance.
    """
    return f"""
    Product: {product.product_name}
    Brand: {product.brand_name}
    Category: {product.category} > {product.subcategory}
    Description: {product.description}
    Tags: {', '.join(product.tags)}
    Certifications: {', '.join(product.certifications)}
    MOQ: {product.moq} units | Lead time: {product.lead_time_days} days
    Wholesale price: €{product.price_wholesale}
    """.strip()
```

**Key principle**: Embed the *shopper-facing* text, store the *operational* metadata (MOQ, price, stock) as filterable vector metadata — don't embed numbers you'll filter on.

---

## 2. Embedding

```python
# Recommended: OpenAI text-embedding-3-large (3072 dims, truncatable to 1536)
# Alternative: BAAI/bge-m3 (multilingual, good for FR/DE/UK catalog)

from openai import OpenAI

client = OpenAI()

def embed_products(documents: list[str]) -> list[list[float]]:
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=documents,
        dimensions=1536  # cost/quality tradeoff
    )
    return [e.embedding for e in response.data]
```

**Multilingual note**: Ankorstore operates across EU markets. If the catalog has DE/FR/ES product descriptions, use `BAAI/bge-m3` or `multilingual-e5-large` instead.

---

## 3. Vector Store Setup

### With Pinecone
```python
import pinecone

pc = pinecone.Pinecone(api_key=os.environ["PINECONE_API_KEY"])

index = pc.create_index(
    name="ankorstore-products",
    dimension=1536,
    metric="cosine",
    spec=pinecone.ServerlessSpec(cloud="aws", region="eu-west-1")
)

# Upsert with metadata for filtering
vectors = [
    {
        "id": product.product_id,
        "values": embedding,
        "metadata": {
            "brand_id": product.brand_id,
            "category": product.category,
            "price_wholesale": product.price_wholesale,
            "moq": product.moq,
            "in_stock": product.in_stock,
            "certifications": product.certifications,
        }
    }
    for product, embedding in zip(products, embeddings)
]

index.upsert(vectors=vectors)
```

### With pgvector (simpler, good for MVP)
```sql
CREATE EXTENSION vector;

CREATE TABLE products (
    id TEXT PRIMARY KEY,
    brand_id TEXT,
    category TEXT,
    price_wholesale NUMERIC,
    moq INTEGER,
    in_stock BOOLEAN,
    certifications TEXT[],
    embedding vector(1536),
    metadata JSONB
);

-- Hybrid search query
SELECT id, metadata, 
       1 - (embedding <=> $1::vector) AS semantic_score
FROM products
WHERE in_stock = true
  AND price_wholesale BETWEEN $2 AND $3
ORDER BY embedding <=> $1::vector
LIMIT 20;
```

---

## 4. Retrieval & Hybrid Search

```python
def hybrid_search(
    query: str,
    user_type: Literal["retailer", "brand"],
    filters: dict = {},
    top_k: int = 20
) -> list[Product]:
    """
    Two-stage retrieval:
    1. Dense: semantic similarity via embeddings
    2. Sparse: BM25 keyword match (catches exact product names/SKUs)
    """
    query_embedding = embed_query(query)
    
    # Apply user-type-specific boosts
    if user_type == "retailer":
        # Retailers care about: in stock, fast lead time, good margin
        filters["in_stock"] = True
    
    dense_results = vector_store.query(
        vector=query_embedding,
        filter=filters,
        top_k=top_k
    )
    
    sparse_results = bm25_search(query, top_k=top_k)
    
    return reciprocal_rank_fusion([dense_results, sparse_results])
```

---

## 5. Reranking

```python
import cohere

co = cohere.Client(os.environ["COHERE_API_KEY"])

def rerank(query: str, results: list[Product], top_n: int = 5) -> list[Product]:
    docs = [product_to_text(p) for p in results]
    
    reranked = co.rerank(
        query=query,
        documents=docs,
        model="rerank-english-v3.0",
        top_n=top_n
    )
    
    return [results[r.index] for r in reranked.results]
```

---

## 6. Two-Sided Prompt Templates

### Retailer Search Prompt
```python
RETAILER_SEARCH_PROMPT = """
You are an expert wholesale buyer assistant for Ankorstore.
A retailer is searching for products to stock in their store.

Retailer query: {query}
Retailer context: {retailer_profile}  # store type, location, avg basket

Top matching products:
{product_cards}

Return a JSON response with:
- top_3_recommendations: [{{product_id, reason, fit_score}}]
- missing_info: what the retailer might need to know (MOQ, lead time warnings)
- suggested_refinements: alternative search terms if results are weak
"""
```

### Brand Dashboard Search Prompt
```python
BRAND_SEARCH_PROMPT = """
You are helping a brand understand their product visibility on Ankorstore.

Brand query: {query}
Brand's catalog: {brand_products}

Search results for this query (all brands):
{search_results}

Analyze and return:
- brand_visibility_rank: where this brand's products appear
- keyword_gaps: terms this brand doesn't rank for but should
- optimization_suggestions: how to improve product descriptions/tags
"""
```

---

## 7. API Design

```python
# FastAPI endpoint
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class SearchRequest(BaseModel):
    query: str
    user_type: Literal["retailer", "brand"]
    user_id: str
    filters: dict = {}
    page: int = 1
    page_size: int = 20

class SearchResponse(BaseModel):
    results: list[ProductCard]
    total: int
    query_understanding: str  # what the LLM understood
    suggestions: list[str]    # did you mean...
    latency_ms: int

@app.post("/search")
async def search(req: SearchRequest) -> SearchResponse:
    ...
```

---

## 8. Evaluation Framework

### Search Quality Metrics
| Metric | Description | Target |
|--------|-------------|--------|
| NDCG@5 | Normalized Discounted Cumulative Gain | > 0.75 |
| MRR | Mean Reciprocal Rank | > 0.65 |
| Recall@20 | Are relevant products in top 20? | > 0.85 |
| Latency P95 | End-to-end search latency | < 800ms |

### Business Metrics (Two-Sided)

**Retailer side:**
- Search-to-order conversion rate (target: +15% vs keyword baseline)
- Zero-result rate (target: < 3%)
- Refinement rate (how often do they rephrase?)
- Basket diversity (do they discover new brands?)

**Brand side:**
- Impression share by keyword cluster
- Organic discovery rate (orders from search, not direct)
- Catalog coverage (% of products surfaced in at least 1 search/week)

### Eval Dataset Construction
```python
# Create golden dataset from historical orders
# "If a retailer eventually bought X, search queries that should have surfaced X"

eval_set = [
    {
        "query": "natural skincare gift sets under €30 wholesale",
        "user_type": "retailer",
        "relevant_product_ids": ["prod_123", "prod_456"],
        "filters": {"price_wholesale": {"lte": 30}}
    },
    ...
]
```

---

## 9. Cursor Agent Mode — Prompting Tips

When using Cursor's agent mode with this skill, structure your requests like:

```
Context: I'm building the Ankorstore Marketplace RAG system.
File: src/retrieval/hybrid_search.py

Task: Implement the reciprocal_rank_fusion function that combines
dense vector results and BM25 sparse results. Products from the
Ankorstore catalog have these fields: [product_id, brand_id, score].
Use k=60 as the RRF constant.
```

**Good agent mode patterns:**
- Always specify which part of the pipeline you're in (ingestion / embedding / retrieval / reranking / eval)
- Reference the schema above so the agent has type context
- Ask for tests alongside implementation: "also write pytest unit tests"

---

## 10. Business Impact Framework

### Quick Win vs Strategic Impact Matrix

| Feature | Effort | Retailer Impact | Brand Impact |
|---------|--------|-----------------|--------------|
| Semantic search (vs keyword) | Medium | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| Filter-aware retrieval (MOQ, stock) | Low | ⭐⭐⭐⭐ | ⭐⭐ |
| Multilingual queries | High | ⭐⭐⭐ | ⭐⭐⭐ |
| Personalized reranking | High | ⭐⭐⭐⭐ | ⭐⭐ |
| Brand visibility dashboard | Medium | ⭐ | ⭐⭐⭐⭐⭐ |
| "Similar products" sidebar | Low | ⭐⭐⭐ | ⭐⭐⭐ |

### Minimum Lovable Product (MLP) Recommendation
1. ✅ Semantic search over product name + description + tags
2. ✅ Metadata filtering (in_stock, price range, MOQ)
3. ✅ Zero-result fallback with query suggestions
4. ✅ Basic NDCG eval harness against golden queries

Ship this, measure conversion delta, then invest in reranking + personalization.

---

## Project File Structure (Recommended)

```
ankorstore-rag/
├── data/
│   ├── raw/                    # your raw dataset goes here
│   ├── processed/              # cleaned, chunked docs
│   └── eval/                   # golden eval queries
├── src/
│   ├── ingestion/
│   │   ├── loader.py           # load raw data
│   │   └── chunker.py          # build_product_document()
│   ├── embedding/
│   │   └── embedder.py
│   ├── retrieval/
│   │   ├── vector_store.py     # pinecone or pgvector client
│   │   ├── bm25.py             # sparse retrieval
│   │   └── hybrid_search.py    # RRF fusion
│   ├── reranking/
│   │   └── reranker.py
│   ├── generation/
│   │   ├── prompts.py          # retailer + brand templates
│   │   └── chain.py            # full RAG chain
│   └── api/
│       └── main.py             # FastAPI app
├── eval/
│   ├── golden_queries.json
│   └── run_eval.py
├── notebooks/
│   └── exploration.ipynb       # EDA on raw dataset
├── tests/
├── .env.example
└── README.md
```

---

## Quick Start Checklist

- [ ] EDA: run `notebooks/exploration.ipynb` on raw dataset — understand field quality, missing values, language distribution
- [ ] Define product schema (adapt the Pydantic model above)
- [ ] Build `build_product_document()` — the most impactful single function
- [ ] Choose vector store (pgvector for MVP, Pinecone for scale)
- [ ] Embed first 1000 products, run manual quality check
- [ ] Create 20 golden queries (10 retailer, 10 brand) with relevance labels
- [ ] Measure NDCG@5 baseline
- [ ] Build FastAPI endpoint
- [ ] A/B test vs existing keyword search

---

*This skill covers: RAG architecture, embedding strategy, hybrid retrieval, two-sided marketplace dynamics, B2B wholesale search, Cursor agent mode usage, evaluation frameworks, and business impact measurement for Ankorstore.*
