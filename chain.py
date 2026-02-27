"""
src/generation/chain.py

Full RAG pipeline orchestrator.

Flow:
  query → hybrid_search → rerank → build_prompt → LLM → parse response
"""

import os
import json
import logging
from typing import Literal, Optional

from openai import OpenAI
from dotenv import load_dotenv

from src.retrieval.hybrid import hybrid_search
from src.reranking.reranker import rerank
from src.generation.prompts import build_retailer_prompt, build_brand_prompt

load_dotenv()
log = logging.getLogger(__name__)

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ---------------------------------------------------------------------------
# Main search chain
# ---------------------------------------------------------------------------

def search(
    query: str,
    user_type: Literal["retailer", "brand"] = "retailer",
    filters: Optional[dict] = None,
    brand_name: Optional[str] = None,  # required for brand queries
    retrieval_top_k: int = 20,
    rerank_top_n: int = 5,
) -> dict:
    """
    End-to-end RAG search pipeline.
    
    Returns structured response dict:
    {
        "query": str,
        "user_type": str,
        "retrieved_count": int,
        "results": [...],          # raw products for UI
        "llm_response": {...},     # structured LLM output
        "error": str | None
    }
    """
    log.info(f"Search | user_type={user_type} | query='{query}' | filters={filters}")

    # --- Step 1: Hybrid retrieval ---
    candidates = hybrid_search(
        query=query,
        user_type=user_type,
        filters=filters or {},
        top_k=retrieval_top_k,
    )

    if not candidates:
        return {
            "query": query,
            "user_type": user_type,
            "retrieved_count": 0,
            "results": [],
            "llm_response": {
                "summary": "No products found matching your search.",
                "top_3": [],
                "refined_query": _suggest_fallback(query),
            },
            "error": None,
        }

    # --- Step 2: Rerank ---
    top_products = rerank(query=query, candidates=candidates, top_n=rerank_top_n)

    # --- Step 3: Build prompt ---
    if user_type == "retailer":
        system_prompt, user_prompt = build_retailer_prompt(query, top_products)
    else:
        if not brand_name:
            return {"error": "brand_name required for brand user_type", "results": []}
        system_prompt, user_prompt = build_brand_prompt(query, brand_name, candidates[:10])

    # --- Step 4: LLM generation ---
    llm_response = _call_llm(system_prompt, user_prompt)

    return {
        "query": query,
        "user_type": user_type,
        "retrieved_count": len(candidates),
        "results": top_products,
        "llm_response": llm_response,
        "error": None,
    }


def _call_llm(system: str, user: str) -> dict:
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=800,
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except json.JSONDecodeError:
        return {"summary": content, "top_3": [], "refined_query": None}
    except Exception as e:
        log.error(f"LLM call failed: {e}")
        return {"error": str(e)}


def _suggest_fallback(query: str) -> str:
    """Simple heuristic: strip filter-like terms and suggest broader query."""
    # TODO: use LLM for smarter fallback suggestions
    words = query.split()
    if len(words) > 2:
        return " ".join(words[:2])
    return query
