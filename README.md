# 🔍 Ankorstore Intelligent Product Search — Marketplace RAG

A two-sided semantic search engine over a product catalog, serving both **retailers** (buyers) and **brands** (sellers) with tailored experiences.

Built on a Jumia-style catalog dataset with EN/FR support.

---

## Stack

| Layer | Technology |
|-------|-----------|
| Embedding | `text-embedding-3-small` (OpenAI) |
| Vector Store | `pgvector` (PostgreSQL) — swap to Pinecone at scale |
| Sparse Search | `rank_bm25` |
| Reranking | `Cohere rerank-english-v3.0` |
| LLM | `gpt-4o-mini` (fast + cheap) |
| API | FastAPI |
| Eval | Custom NDCG harness |

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set environment variables
cp .env.example .env
# Fill in OPENAI_API_KEY, COHERE_API_KEY, DATABASE_URL

# 3. Ingest & embed your dataset
python -m src.ingestion.loader --csv data/raw/products.csv
python -m src.embedding.embedder --batch-size 100

# 4. Run the API
uvicorn src.api.main:app --reload

# 5. Run eval
python -m src.eval.run_eval --queries data/eval/golden_queries.json
```

---

## Project Structure

```
ankorstore-rag/
├── data/
│   ├── raw/                # Drop your CSV here
│   ├── processed/          # Cleaned + enriched products (JSONL)
│   └── eval/               # Golden queries for NDCG eval
├── src/
│   ├── ingestion/
│   │   ├── loader.py       # CSV → ProductRecord
│   │   └── enricher.py     # Build embeddable text document
│   ├── embedding/
│   │   └── embedder.py     # Batch embed + upsert to pgvector
│   ├── retrieval/
│   │   ├── vector_store.py # pgvector client
│   │   ├── bm25.py         # Sparse BM25 index
│   │   └── hybrid.py       # RRF fusion
│   ├── reranking/
│   │   └── reranker.py     # Cohere rerank
│   ├── generation/
│   │   ├── prompts.py      # Retailer + Brand prompt templates
│   │   └── chain.py        # Full RAG pipeline
│   ├── api/
│   │   └── main.py         # FastAPI endpoints
│   └── eval/
│       ├── metrics.py      # NDCG, MRR, Recall@K
│       └── run_eval.py     # Eval harness
├── tests/
├── .env.example
└── requirements.txt
```

---

## Two-Sided Search Design

### Retailer Experience
Query: *"natural candles gift set under 40 TND"*
→ Semantic match on description + tags
→ Filter: price ≤ 40, in_stock = true
→ Boost: high seller_rating, discount availability
→ Response: ranked product cards with "why this matches" explanation

### Brand Experience (future)
Query: *"where do my candles rank for 'natural home fragrance'?"*
→ Run the retailer query internally
→ Find brand's position in results
→ Return keyword gap analysis + optimization tips

---

## Evaluation Targets

| Metric | Baseline (BM25 only) | Target (RAG) |
|--------|---------------------|--------------|
| NDCG@5 | ~0.45 | > 0.72 |
| MRR | ~0.40 | > 0.65 |
| Zero-result rate | ~12% | < 3% |
| P95 latency | 120ms | < 800ms |
