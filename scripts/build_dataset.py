"""Build the working subset of Amazon Reviews 2023 (McAuley Lab, UC San Diego).

The full category files are many GB, so this script reads only the first part
of the review file (a "window"), finds products with enough reviews inside it,
samples up to --max-reviews per product, and looks up product titles in the
metadata file. Reviewer IDs are dropped right away.

Usage:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --category Electronics --products 30 --window-mb 1500

Output:
    data/raw/reviews_subset.parquet   (product_id, product_title, review_id,
                                       text, rating, date, helpful_votes,
                                       verified_purchase)

Data source: Hou et al., "Bridging Language and Items for Retrieval and
Recommendation" (2024). https://amazon-reviews-2023.github.io/
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from truestar.ingest import make_review_ids  # noqa: E402

BASE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", default="Cell_Phones_and_Accessories")
    parser.add_argument("--products", type=int, default=30, help="How many products to keep.")
    parser.add_argument("--min-reviews", type=int, default=300)
    parser.add_argument("--max-reviews", type=int, default=600, help="Sample at most this many per product.")
    parser.add_argument("--window-mb", type=int, default=1000, help="How much of the review file to read.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def download_window(url: str, destination: Path, max_bytes: int) -> None:
    """Download the first `max_bytes` of a file (skipped if already cached)."""
    if destination.exists() and destination.stat().st_size >= max_bytes:
        print(f"Using cached {destination.name}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the first {max_bytes // 1_000_000} MB of {url}")
    headers = {"Range": f"bytes=0-{max_bytes - 1}"}
    with requests.get(url, headers=headers, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(destination, "wb") as file:
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                file.write(chunk)


def read_json_lines(path: Path):
    """Yield parsed records. The last line of a byte window is usually cut off; skip it."""
    with open(path, encoding="utf-8") as file:
        for line in file:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def choose_products(window_file: Path, count: int, min_reviews: int) -> list[str]:
    review_counts: Counter = Counter()
    for record in read_json_lines(window_file):
        review_counts[record["parent_asin"]] += 1

    chosen = []
    for product_id, reviews in review_counts.most_common():
        if reviews < min_reviews or len(chosen) >= count:
            break
        chosen.append(product_id)
    print(f"Found {len(chosen)} products with at least {min_reviews} reviews in the window.")
    return chosen


def timestamp_to_date(milliseconds) -> str:
    if milliseconds is None:
        return ""
    moment = datetime.fromtimestamp(milliseconds / 1000, tz=timezone.utc)
    return moment.date().isoformat()


def collect_reviews(window_file: Path, product_ids: list[str]) -> pd.DataFrame:
    wanted = set(product_ids)
    rows = []
    for record in read_json_lines(window_file):
        if record["parent_asin"] not in wanted:
            continue
        # Only the fields we need. user_id (reviewer identity) is never kept.
        rows.append(
            {
                "product_id": record["parent_asin"],
                "text": record.get("text", ""),
                "rating": float(record.get("rating", "nan")),
                "date": timestamp_to_date(record.get("timestamp")),
                "helpful_votes": int(record.get("helpful_vote", 0)),
                "verified_purchase": bool(record.get("verified_purchase", False)),
            }
        )
    return pd.DataFrame(rows)


def sample_per_product(reviews: pd.DataFrame, max_reviews: int, seed: int) -> pd.DataFrame:
    sampled_groups = []
    for product_id, group in reviews.groupby("product_id"):
        if len(group) > max_reviews:
            group = group.sample(n=max_reviews, random_state=seed)
        group = group.sort_values("date").reset_index(drop=True)
        group.insert(1, "review_id", make_review_ids(len(group)))
        sampled_groups.append(group)
    return pd.concat(sampled_groups, ignore_index=True)


def find_titles(category: str, product_ids: list[str]) -> dict[str, str]:
    """Stream the metadata file until every product title is found."""
    url = f"{BASE_URL}/meta_categories/meta_{category}.jsonl"
    remaining = set(product_ids)
    titles = {}
    lines_read = 0
    print("Looking up product titles in the metadata file (streams until all are found)...")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            lines_read += 1
            if lines_read % 200_000 == 0:
                print(f"  ...{lines_read:,} metadata lines read, {len(remaining)} titles missing")
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            product_id = record.get("parent_asin")
            if product_id in remaining:
                titles[product_id] = record.get("title") or product_id
                remaining.discard(product_id)
                if len(remaining) == 0:
                    break
    for product_id in remaining:
        titles[product_id] = f"Product {product_id}"
    return titles


def shorten_title(title: str, max_chars: int = 90) -> str:
    if len(title) <= max_chars:
        return title
    return title[: max_chars - 1].rstrip() + "…"


def main() -> None:
    args = parse_args()
    window_file = RAW_DIR / f"{args.category}.window.jsonl"
    review_url = f"{BASE_URL}/review_categories/{args.category}.jsonl"

    download_window(review_url, window_file, args.window_mb * 1_000_000)
    product_ids = choose_products(window_file, args.products, args.min_reviews)
    if len(product_ids) == 0:
        sys.exit("No products qualified. Try a larger --window-mb or a smaller --min-reviews.")

    reviews = collect_reviews(window_file, product_ids)
    reviews = sample_per_product(reviews, args.max_reviews, args.seed)

    titles = find_titles(args.category, product_ids)
    short_titles = {}
    for product_id, title in titles.items():
        short_titles[product_id] = shorten_title(title)
    reviews.insert(1, "product_title", reviews["product_id"].map(short_titles))

    output = RAW_DIR / "reviews_subset.parquet"
    reviews.to_parquet(output, index=False)
    print(f"Saved {len(reviews):,} reviews for {len(product_ids)} products to {output}")


if __name__ == "__main__":
    main()
