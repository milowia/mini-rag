"""
src/generation/prompts.py

LLM prompt templates for the two sides of the marketplace:
- RETAILER: buyer looking for products to stock
- BRAND: seller analyzing their visibility (Phase 2)
"""

from string import Template


# ---------------------------------------------------------------------------
# Retailer search prompt
# ---------------------------------------------------------------------------

RETAILER_SYSTEM = """You are a helpful product search assistant for an online marketplace.
Your job is to help buyers find the best products from the catalog.
Be concise, practical, and focus on what matters to a buyer: value, quality, fit.
Always respond in the same language as the user's query (EN or FR)."""


RETAILER_USER_TEMPLATE = Template("""
A buyer is searching for: "$query"

Here are the top matching products from our catalog:

$product_cards

Based on these results, provide:
1. A brief, natural explanation of what you found (1-2 sentences)
2. Your top 3 recommendations with a short reason for each
3. If the results seem weak or off-topic, suggest a refined search query

Respond in JSON format:
{
  "summary": "...",
  "top_3": [
    {"product_id": "...", "product_name": "...", "reason": "...", "price": ...},
    ...
  ],
  "refined_query": "..." or null
}
""")


# ---------------------------------------------------------------------------
# Brand visibility prompt (Phase 2)
# ---------------------------------------------------------------------------

BRAND_SYSTEM = """You are a marketplace analytics assistant helping brands understand
their product visibility and search performance on an e-commerce platform."""


BRAND_USER_TEMPLATE = Template("""
Brand "$brand_name" wants to know how their products rank for the query: "$query"

All search results for this query:
$search_results

Brand's products in the results:
$brand_results

Provide:
1. Where the brand's products appear (position in results)
2. What competitor products outrank them and why
3. Specific suggestions to improve their product listings

Respond in JSON format:
{
  "brand_positions": [...],
  "top_competitor": {"product_id": "...", "why_it_ranks_higher": "..."},
  "optimization_tips": ["...", "..."]
}
""")


# ---------------------------------------------------------------------------
# Template helpers
# ---------------------------------------------------------------------------

def format_product_card(product: dict, rank: int) -> str:
    """Format a product dict as a readable card for the LLM context."""
    discount_str = f" ({product['discount_pct']}% off)" if product.get('discount_pct') else ""
    rating_str = f" | ⭐ {product['seller_rating']}/5" if product.get('seller_rating') else ""
    reviews_str = f" ({product['num_reviews']} reviews)" if product.get('num_reviews') else ""
    
    return (
        f"[{rank}] {product['product_name']}\n"
        f"    Brand: {product.get('brand', 'N/A')}\n"
        f"    Category: {product.get('category_l2', product.get('category_l1', 'N/A'))}\n"
        f"    Price: {product.get('price', '?')} TND{discount_str}\n"
        f"    Rating: {rating_str}{reviews_str}\n"
        f"    ID: {product['product_id']}"
    )


def build_retailer_prompt(query: str, products: list[dict]) -> tuple[str, str]:
    """Returns (system_prompt, user_prompt) for retailer search."""
    cards = "\n\n".join(format_product_card(p, i + 1) for i, p in enumerate(products))
    user_prompt = RETAILER_USER_TEMPLATE.substitute(
        query=query,
        product_cards=cards,
    )
    return RETAILER_SYSTEM, user_prompt


def build_brand_prompt(query: str, brand_name: str, all_results: list[dict]) -> tuple[str, str]:
    """Returns (system_prompt, user_prompt) for brand visibility analysis."""
    brand_results = [p for p in all_results if p.get("brand", "").lower() == brand_name.lower()]
    
    all_cards = "\n\n".join(format_product_card(p, i + 1) for i, p in enumerate(all_results))
    brand_cards = "\n\n".join(format_product_card(p, all_results.index(p) + 1) for p in brand_results) \
                  or "No products from this brand found in results."
    
    user_prompt = BRAND_USER_TEMPLATE.substitute(
        query=query,
        brand_name=brand_name,
        search_results=all_cards,
        brand_results=brand_cards,
    )
    return BRAND_SYSTEM, user_prompt
