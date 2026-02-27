"""
src/ingestion/enricher.py

Converts a ProductRecord into a rich natural-language text blob
optimized for embedding quality.
"""

from __future__ import annotations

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


def build_embeddable_text(product: ProductRecord) -> str:
    parts = []

    parts.append(f"Product: {product.product_name}")

    if product.brand and product.brand.lower() not in ("unknown", "n/a", ""):
        parts.append(f"Brand: {product.brand}")

    cat_parts = [c for c in [product.category_l1, product.category_l2, product.category_l3] if c]
    if cat_parts:
        bilingual_cats = " > ".join(_bilingual_category(c) for c in cat_parts)
        parts.append(f"Category: {bilingual_cats}")

    if product.specific_category:
        parts.append(f"Type: {product.specific_category}")

    if product.is_discounted and product.discount_pct:
        if product.discount_pct >= 30:
            parts.append("Special offer: significant discount / Offre spéciale: remise importante")
        else:
            parts.append("On sale / En promotion")

    if product.seller_rating is not None:
        if product.seller_rating >= 4.5:
            parts.append("Highly rated seller / Vendeur très bien noté")
        elif product.seller_rating >= 3.5:
            parts.append("Well-rated seller / Vendeur bien noté")

    if product.num_reviews and product.num_reviews >= 50:
        parts.append(f"Popular: {product.num_reviews} reviews / Populaire: {product.num_reviews} avis")

    if product.is_jumia_store:
        parts.append("Official Jumia Store / Boutique officielle Jumia")

    parts.append(f"{product.product_name}")

    return " | ".join(parts)


def enrich_products(products: list[ProductRecord]) -> list[ProductRecord]:
    for p in products:
        p.embeddable_text = build_embeddable_text(p)
    return products


if __name__ == "__main__":
    from src.ingestion.loader import load_csv

    products = load_csv("data/raw/products.csv", limit=3)
    enriched = enrich_products(products)
    for p in enriched:
        print(p.product_id, p.embeddable_text)
