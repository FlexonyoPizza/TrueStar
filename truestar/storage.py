"""Save and load analyzed products.

Each preloaded product is a folder under `data/products/<product_id>/`:

    analysis.json     ProductAnalysis (aspects, summaries, recommendations, ...)
    reviews.parquet   review_id, text, rating, date, token_count, overall_sentiment
    opinions.parquet  one row per aspect opinion
    chunks.parquet    chunk_id, review_id, text, embedding

Embeddings are stored so the app can rebuild the ChromaDB index at startup
without re-encoding (or re-calling any LLM). `data/products/catalog.json`
lists the products for the product picker.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from truestar.config import PRODUCTS_DIR
from truestar.schemas import ProductAnalysis

CATALOG_FILE = "catalog.json"


@dataclass
class ProductBundle:
    analysis: ProductAnalysis
    reviews: pd.DataFrame
    opinions: pd.DataFrame
    chunks: pd.DataFrame

    def chunk_embeddings(self) -> np.ndarray:
        return np.vstack(self.chunks["embedding"].to_list()).astype(np.float32)


def product_folder(product_id: str, products_dir: Path = PRODUCTS_DIR) -> Path:
    return products_dir / product_id


def save_bundle(bundle: ProductBundle, products_dir: Path = PRODUCTS_DIR) -> Path:
    folder = product_folder(bundle.analysis.product_id, products_dir)
    folder.mkdir(parents=True, exist_ok=True)

    (folder / "analysis.json").write_text(bundle.analysis.model_dump_json(indent=2))
    bundle.reviews.to_parquet(folder / "reviews.parquet", index=False)
    bundle.opinions.to_parquet(folder / "opinions.parquet", index=False)

    chunks = bundle.chunks.copy()
    # Store embeddings as plain float lists; float16 halves the file size with
    # no visible effect on cosine-similarity ranking.
    embedding_lists = []
    for vector in chunks["embedding"]:
        embedding_lists.append(np.asarray(vector, dtype=np.float16).tolist())
    chunks["embedding"] = embedding_lists
    chunks.to_parquet(folder / "chunks.parquet", index=False)
    return folder


def load_bundle(product_id: str, products_dir: Path = PRODUCTS_DIR) -> ProductBundle:
    folder = product_folder(product_id, products_dir)
    analysis = ProductAnalysis.model_validate_json((folder / "analysis.json").read_text())
    reviews = pd.read_parquet(folder / "reviews.parquet")
    opinions = pd.read_parquet(folder / "opinions.parquet")
    chunks = pd.read_parquet(folder / "chunks.parquet")
    return ProductBundle(analysis=analysis, reviews=reviews, opinions=opinions, chunks=chunks)


def update_catalog(analysis: ProductAnalysis, products_dir: Path = PRODUCTS_DIR) -> None:
    """Add or replace one product's entry in the catalog."""
    catalog = load_catalog(products_dir)
    entry = {
        "product_id": analysis.product_id,
        "title": analysis.product_title,
        "review_count": analysis.review_count,
        "average_rating": analysis.average_rating,
    }
    kept_entries = []
    for existing in catalog:
        if existing["product_id"] != analysis.product_id:
            kept_entries.append(existing)
    kept_entries.append(entry)
    kept_entries.sort(key=lambda item: item["title"].lower())

    products_dir.mkdir(parents=True, exist_ok=True)
    (products_dir / CATALOG_FILE).write_text(json.dumps(kept_entries, indent=2))


def load_catalog(products_dir: Path = PRODUCTS_DIR) -> list[dict]:
    """Return catalog entries, keeping only products whose folder exists."""
    catalog_path = products_dir / CATALOG_FILE
    if not catalog_path.exists():
        return []
    entries = json.loads(catalog_path.read_text())
    available = []
    for entry in entries:
        if (product_folder(entry["product_id"], products_dir) / "analysis.json").exists():
            available.append(entry)
    return available
