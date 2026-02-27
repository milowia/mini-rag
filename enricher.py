"""
src/ingestion/enricher.py

Converts a ProductRecord into a rich natural-language text blob
optimized for embedding quality.

Key design decisions:
- Include all human-readable fields (name, brand, category, description)
- DO NOT embed numeric fields used for filtering (price, rating) — those
  go in vector metadata instead. Exception: discount flag is signal-rich.
- Repeat the product name at start AND end — anchors the embedding centroid.
- Add synthetic EN+FR bilingual text so one embedding covers both languages.
"""

from src.ingestion.loader import ProductRecord


# ---------------------------------------------------------------------------
# Bilingual category label maps
# ---------------------------------------------------------------------------

CATEGORY_FR = {
    "Grocery": "Épicerie",
    "Air Fresheners": "Désodorisants",
    "Electric": "Électrique",
    "Home": "Maison",
    "Beauty": "Beauté",
    "Electronics": "Électronique",
    "Fashion": "Mode",
    "Kids": "Enfants",
    "Sports": "Sport",
    "Health": "Santé",
}


def _bilingual_category(en_term: str) -> str:
    fr = CATEGORY_FR.get(en_term)
    if fr and fr != en_term:
        return f"{en_term} / {fr}"
    return en_term


# ---------------------------------------------------------------------------
# Core enrichment
# ---------------------------------------------------------------------------

def build_embeddable_text(product: ProductRecord) -> str:
    """
    Returns a text string to embed for this product.
    
    Optimized for:
    - Semantic search ("natural candles", "cadeau maison")
    - Category browsing ("air freshener", "désodorisant électrique")
    - Brand search ("Green World diffuser")
    - Deal discovery ("discounted skincare")
    """
    parts = []

    # 1. Product name (most important signal — lead with it)
    parts.append(f"Product: {product.product_name}")

    # 2. Brand
    if product.brand and product.brand.lower() not in ("unknown", "n/a", ""):
        parts.append(f"Brand: {product.brand}")

    # 3. Bilingual category path
    cat_parts = [c for c in [product.category_l1, product.category_l2, product.category_l3] if c]
    if cat_parts:
        bilingual_cats = " > ".join(_bilingual_category(c) for c in cat_parts)
        parts.append(f"Category: {bilingual_cats}")

    if product.specific_category:
        parts.append(f"Type: {product.specific_category}")

    # 4. Discount signal (qualitative, not the number)
    if product.is_discounted and product.discount_pct:
        if product.discount_pct >= 30:
            parts.append("Special offer: significant discount / Offre spéciale: remise importante")
        else:
            parts.append("On sale / En promotion")

    # 5. Quality signal (if we have ratings)
    if product.seller_rating is not None:
        if product.seller_rating >= 4.5:
            parts.append("Highly rated seller / Vendeur très bien noté")
        elif product.seller_rating >= 3.5:
            parts.append("Well-rated seller / Vendeur bien noté")

    if product.num_reviews and product.num_reviews >= 50:
        parts.append(f"Popular: {product.num_reviews} reviews / Populaire: {product.num_reviews} avis")

    # 6. Store type
    if product.is_jumia_store:
        parts.append("Official Jumia Store / Boutique officielle Jumia")

    # 7. Repeat product name at end — improves embedding centroid
    parts.append(f"{product.product_name}")

    return " | ".join(parts)


def enrich_products(products: list[ProductRecord]) -> list[ProductRecord]:
    """Add embeddable_text field in-place and return products."""
    for p in products:
        p.embeddable_text = build_embeddable_text(p)
    return products


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.ingestion.loader import load_csv, save_jsonl
    import json

    products = load_csv("data/raw/products.csv")
    enriched = enrich_products(products)

    print("Sample embeddable texts:\n")
    for p in enriched[:3]:
        print(f"ID: {p.product_id}")
        print(f"TEXT: {p.embeddable_text}")
        print()
