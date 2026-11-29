"""Create the review-labeling sheet for the extraction evaluation.

Draws 300 reviews from 10 products, balanced across 1-5 stars (6 per star
per product, fewer when a product has too few), so neutral and mixed reviews
are well represented.

    python -m evaluation.make_labeling_sheet

Then open evaluation/labels/review_labels.csv and fill in, for every row:
  gold_sentiment  positive | neutral | negative
  gold_aspects    aspect:sentiment pairs separated by ";",
                  e.g. "battery life:negative; screen:positive" (leave empty if none)
"""

import argparse

import pandas as pd

from evaluation.common import LABELS_DIR, SUBSET_FILE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--products", type=int, default=10)
    parser.add_argument("--per-star", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    subset = pd.read_parquet(SUBSET_FILE)
    product_ids = sorted(subset["product_id"].unique())[: args.products]

    samples = []
    for product_id in product_ids:
        product_reviews = subset[subset["product_id"] == product_id]
        for star in [1, 2, 3, 4, 5]:
            same_star = product_reviews[product_reviews["rating"] == star]
            take = min(args.per_star, len(same_star))
            samples.append(same_star.sample(n=take, random_state=args.seed))

    sheet = pd.concat(samples, ignore_index=True)
    sheet = sheet[["product_id", "review_id", "rating", "text"]]
    sheet["gold_sentiment"] = ""
    sheet["gold_aspects"] = ""

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    output = LABELS_DIR / "review_labels.csv"
    if output.exists():
        raise SystemExit(f"{output} already exists; delete it first to avoid losing labels.")
    sheet.to_csv(output, index=False)
    print(f"Wrote {len(sheet)} reviews to {output}. Fill in gold_sentiment and gold_aspects.")


if __name__ == "__main__":
    main()
