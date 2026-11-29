"""Run the full pipeline on the preloaded products and save the results.

The deployed app reads these saved results, so visitors can browse the
preloaded products instantly without spending LLM credits.

Usage:
    python scripts/precompute.py                    # every product not done yet
    python scripts/precompute.py --limit 3          # just the first 3
    python scripts/precompute.py --products B07KJH11VV --force

Needs ANTHROPIC_API_KEY (or TRUESTAR_LLM_PROVIDER=ollama) in the environment
or in .env.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from truestar.config import PRODUCTS_DIR, llm_is_configured, load_settings  # noqa: E402
from truestar.encoders import NLIModel, TextEncoder  # noqa: E402
from truestar.llm import create_llm  # noqa: E402
from truestar.pipeline import PipelineError, run_pipeline  # noqa: E402
from truestar.storage import ProductBundle, save_bundle, update_catalog  # noqa: E402

SUBSET_FILE = PROJECT_ROOT / "data" / "raw" / "reviews_subset.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--products", nargs="*", help="Product IDs to process (default: all).")
    parser.add_argument("--limit", type=int, help="Process at most this many products.")
    parser.add_argument("--force", action="store_true", help="Re-run products that already have results.")
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt.")
    return parser.parse_args()


def select_products(subset: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    all_ids = sorted(subset["product_id"].unique())
    if args.products:
        selected = [product_id for product_id in all_ids if product_id in args.products]
    else:
        selected = all_ids

    if not args.force:
        not_done = []
        for product_id in selected:
            if not (PRODUCTS_DIR / product_id / "analysis.json").exists():
                not_done.append(product_id)
        selected = not_done

    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    settings = load_settings()

    if not SUBSET_FILE.exists():
        sys.exit(f"{SUBSET_FILE} not found. Run scripts/build_dataset.py first.")
    if not llm_is_configured(settings):
        sys.exit("No LLM configured. Add a line ANTHROPIC_API_KEY=sk-ant-... to the .env file.")

    subset = pd.read_parquet(SUBSET_FILE)
    product_ids = select_products(subset, args)
    if len(product_ids) == 0:
        print("Nothing to do: every selected product already has results (use --force to redo).")
        return

    review_count = int(subset["product_id"].isin(product_ids).sum())
    print(f"About to analyze {len(product_ids)} products ({review_count:,} reviews) with "
          f"{settings.llm_provider}. This calls the LLM roughly "
          f"{review_count // settings.extraction_batch_size + len(product_ids) * 15:,} times.")
    if not args.yes:
        answer = input("Continue? [y/N] ")
        if answer.strip().lower() != "y":
            return

    llm = create_llm(settings)
    encoder = TextEncoder(settings.embedding_model)
    nli = NLIModel(settings.nli_model)

    for number, product_id in enumerate(product_ids, start=1):
        product_reviews = subset[subset["product_id"] == product_id]
        title = str(product_reviews["product_title"].iloc[0])
        print(f"\n[{number}/{len(product_ids)}] {product_id}: {title} ({len(product_reviews)} reviews)")

        def show_progress(message: str, fraction: float) -> None:
            print(f"  {fraction:4.0%}  {message}", end="\r", flush=True)

        try:
            result = run_pipeline(
                product_reviews[["review_id", "text", "rating", "date"]].reset_index(drop=True),
                product_id=product_id,
                product_title=title,
                llm=llm,
                encoder=encoder,
                nli=nli,
                settings=settings,
                progress=show_progress,
            )
        except PipelineError as error:
            print(f"\n  Skipped: {error}")
            continue

        bundle = ProductBundle(
            analysis=result.analysis, reviews=result.reviews, opinions=result.opinions, chunks=result.chunks
        )
        folder = save_bundle(bundle)
        update_catalog(result.analysis)
        report = result.analysis.extraction_report
        print(f"\n  Saved to {folder} ({report.reviews_extracted} extracted, {report.reviews_failed} failed, "
              f"{report.aspects_dropped_bad_quote} aspects dropped for non-verbatim quotes)")


if __name__ == "__main__":
    main()
