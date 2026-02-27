"""
src/ingestion/loader.py

Loads the raw Jumia-format CSV into clean ProductRecord objects.
Handles: messy prices (TND suffix), N/A fields, category path splitting,
rating parsing, discount normalization.

Usage:
    python -m src.ingestion.loader --csv data/raw/products.csv --out data/processed/products.jsonl
"""

from __future__ import annotations

import re
import json
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd
from langdetect import detect, LangDetectException

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ProductRecord:
    """Clean, normalized product — ready for embedding and storage."""
    product_id: str
    product_name: str
    brand: str
    price: float                      # normalized, no currency suffix
    currency: str = "TND"
    old_price: Optional[float] = None
    discount_pct: Optional[int] = None
    is_discounted: bool = False
    seller_rating: Optional[float] = None
    num_reviews: Optional[int] = None
    category_l1: str = ""             # e.g. "Grocery"
    category_l2: str = ""             # e.g. "Air Fresheners"
    category_l3: str = ""             # e.g. "Electric"
    specific_category: Optional[str] = None
    is_jumia_store: bool = False
    img_url: str = ""
    language: str = "fr"              # detected from product_name
    # Enriched at embedding step
    embeddable_text: str = ""


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _parse_price(raw: str) -> Optional[float]:
    """'37.50 TND' → 37.50 | 'N/A' → None"""
    if not raw or str(raw).strip().upper() in ("N/A", "NAN", ""):
        return None
    cleaned = re.sub(r"[^\d.]", "", str(raw))
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_rating(raw: str) -> Optional[float]:
    """'3.7 out of 5' → 3.7 | 'N/A' → None"""
    if not raw or str(raw).strip().upper() in ("N/A", "NAN", ""):
        return None
    match = re.search(r"(\d+\.?\d*)", str(raw))
    return float(match.group(1)) if match else None


def _parse_reviews(raw) -> Optional[int]:
    if not raw or str(raw).strip().upper() in ("N/A", "NAN", ""):
        return None
    try:
        return int(float(str(raw)))
    except (ValueError, TypeError):
        return None


def _parse_discount(raw: str) -> Optional[int]:
    """'32%' → 32 | N/A → None"""
    if not raw or str(raw).strip().upper() in ("N/A", "NAN", ""):
        return None
    match = re.search(r"(\d+)", str(raw))
    return int(match.group(1)) if match else None


def _parse_bool(raw) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("true", "1", "yes")


def _split_category(category_path: str) -> tuple[str, str, str]:
    """'Grocery/Air Fresheners/Electric' → ('Grocery', 'Air Fresheners', 'Electric')"""
    parts = [p.strip() for p in str(category_path).split("/")]
    l1 = parts[0] if len(parts) > 0 else ""
    l2 = parts[1] if len(parts) > 1 else ""
    l3 = parts[2] if len(parts) > 2 else ""
    return l1, l2, l3


def _detect_language(text: str) -> str:
    try:
        lang = detect(text)
        return lang if lang in ("en", "fr") else "fr"  # default to fr for Tunisian market
    except LangDetectException:
        return "fr"


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_csv(csv_path: str | Path) -> list[ProductRecord]:
    df = pd.read_csv(csv_path, index_col=0)
    log.info(f"Loaded {len(df)} rows from {csv_path}")

    # Normalize column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    records: list[ProductRecord] = []
    skipped = 0

    for _, row in df.iterrows():
        # Skip rows with missing critical fields
        if pd.isna(row.get("product_id")) or pd.isna(row.get("product_name")):
            skipped += 1
            continue

        price = _parse_price(str(row.get("price_tnd", "")))
        if price is None:
            skipped += 1
            continue

        cat_l1, cat_l2, cat_l3 = _split_category(row.get("category", ""))
        name = str(row.get("product_name", "")).strip()

        rec = ProductRecord(
            product_id=str(row["product_id"]).strip(),
            product_name=name,
            brand=str(row.get("brand", "Unknown")).strip(),
            price=price,
            old_price=_parse_price(str(row.get("old_price_tnd", ""))),
            discount_pct=_parse_discount(str(row.get("discount", ""))),
            is_discounted=_parse_bool(row.get("is_discount", False)),
            seller_rating=_parse_rating(str(row.get("seller_rating", ""))),
            num_reviews=_parse_reviews(row.get("number_reviews")),
            category_l1=cat_l1,
            category_l2=cat_l2,
            category_l3=cat_l3,
            specific_category=None if str(row.get("specific_category", "N/A")).upper() == "N/A" else str(row["specific_category"]),
            is_jumia_store=_parse_bool(row.get("jumia_store", False)),
            img_url=str(row.get("img", "")).strip(),
            language=_detect_language(name),
        )
        records.append(rec)

    log.info(f"Parsed {len(records)} valid products ({skipped} skipped)")
    return records


def save_jsonl(records: list[ProductRecord], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    log.info(f"Saved {len(records)} records → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/products.csv")
    parser.add_argument("--out", default="data/processed/products.jsonl")
    args = parser.parse_args()

    records = load_csv(args.csv)
    save_jsonl(records, args.out)

    # Quick stats
    brands = {r.brand for r in records}
    cats = {r.category_l1 for r in records}
    discounted = sum(1 for r in records if r.is_discounted)
    langs = {r.language: sum(1 for rec in records if rec.language == r.language) for r in records}
    
    print(f"\n📦 Dataset summary:")
    print(f"   Products  : {len(records)}")
    print(f"   Brands    : {len(brands)}")
    print(f"   Categories: {len(cats)} top-level — {cats}")
    print(f"   Discounted: {discounted} ({discounted/len(records)*100:.1f}%)")
    print(f"   Languages : {langs}")
