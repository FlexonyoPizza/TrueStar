"""The full TrueStar pipeline, stage by stage.

    reviews -> preprocess -> 1 extract -> 2 embed + index -> normalize aspects
            -> 3 RAG summarize -> 4 verify -> 5 recommend -> ProductAnalysis

`run_pipeline` is used both by the Streamlit app (for uploaded CSVs) and by
`scripts/precompute.py` (for the preloaded products).
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from truestar.aspects import compute_aspect_stats, normalize_aspects
from truestar.config import Settings
from truestar.encoders import NLIModel, TextEncoder
from truestar.extraction import extract_aspects
from truestar.llm import LLMClient, LLMError
from truestar.preprocess import build_chunks, clean_reviews
from truestar.recommend import recommend
from truestar.schemas import AspectSummary, ProductAnalysis, Recommendations
from truestar.summarize import retrieve_evidence, write_summary
from truestar.verify import verify_summary
from truestar.vector_index import ReviewIndex

logger = logging.getLogger(__name__)

# How many aspects to keep for the charts (summaries cover only the top few).
ASPECTS_FOR_CHARTS = 25

# progress(message, fraction_done between 0 and 1)
ProgressCallback = Callable[[str, float], None]


class PipelineError(Exception):
    """The pipeline cannot produce a useful result for this input."""


@dataclass
class PipelineResult:
    analysis: ProductAnalysis
    reviews: pd.DataFrame  # one row per review, with overall_sentiment
    opinions: pd.DataFrame  # one row per aspect opinion, with canonical aspect
    chunks: pd.DataFrame  # one row per indexed chunk, with its embedding
    index: ReviewIndex


def _report(progress: ProgressCallback | None, message: str, fraction: float) -> None:
    logger.info(message)
    if progress is not None:
        progress(message, fraction)


def build_index(
    chunks: pd.DataFrame, embeddings: np.ndarray, reviews: pd.DataFrame, chroma_path: str = ""
) -> ReviewIndex:
    """Create a ChromaDB index from chunks and their (already computed) embeddings."""
    ratings_by_review = {}
    for review in reviews.itertuples(index=False):
        ratings_by_review[review.review_id] = review.rating
    index = ReviewIndex(persist_path=chroma_path)
    index.add_chunks(chunks, embeddings, ratings_by_review)
    return index


def count_sentiments(reviews: pd.DataFrame) -> dict[str, int]:
    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for sentiment in reviews["overall_sentiment"].dropna():
        counts[sentiment] += 1
    return counts


def average_rating(reviews: pd.DataFrame) -> float | None:
    ratings = reviews["rating"].dropna()
    if len(ratings) == 0:
        return None
    return round(float(ratings.mean()), 2)


def run_pipeline(
    raw_reviews: pd.DataFrame,
    product_id: str,
    product_title: str,
    llm: LLMClient,
    encoder: TextEncoder,
    nli: NLIModel | None,
    settings: Settings,
    progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Run every stage on one product's reviews.

    `raw_reviews` needs columns review_id, text, rating (may be NaN) and date.
    """
    # Stage 2: preprocess and tokenize
    _report(progress, "Cleaning reviews", 0.02)
    reviews, preprocess_report = clean_reviews(raw_reviews)
    if len(reviews) == 0:
        raise PipelineError("No usable reviews left after removing empty, duplicate and non-English ones.")
    reviews, chunks = build_chunks(reviews, encoder, preprocess_report)

    # Stage 3 / component 1: aspect-based sentiment extraction
    def extraction_progress(done: int, total: int) -> None:
        _report(progress, f"Extracting aspects (batch {done}/{total})", 0.05 + 0.55 * done / total)

    sentiments, opinions, extraction_report = extract_aspects(
        llm,
        reviews,
        batch_size=settings.extraction_batch_size,
        few_shot=True,
        max_workers=settings.llm_max_workers,
        attempts=settings.llm_max_retries,
        progress=extraction_progress,
    )
    if extraction_report.reviews_extracted == 0:
        raise PipelineError("The LLM could not analyze any review. Check the LLM settings and try again.")
    reviews = reviews.merge(sentiments, on="review_id", how="left")

    # Stage 4 / component 2: embed and index
    _report(progress, "Embedding reviews and building the vector index", 0.62)
    chunk_embeddings = encoder.encode(chunks["text"].tolist())
    chunks = chunks.assign(embedding=list(chunk_embeddings))
    index = build_index(chunks, chunk_embeddings, reviews, settings.chroma_path)

    # Stage 5 / component 2: normalize aspects
    _report(progress, "Grouping similar aspects", 0.68)
    opinions = normalize_aspects(opinions, encoder, settings.aspect_similarity_threshold)
    aspect_stats = compute_aspect_stats(opinions, encoder, top_n=ASPECTS_FOR_CHARTS)
    top_aspects = aspect_stats[: settings.top_aspects]

    # Stages 6-7 / components 3-4: retrieve, summarize, verify
    has_ratings = bool(reviews["rating"].notna().any())
    summaries: list[AspectSummary] = []
    for position, aspect in enumerate(top_aspects):
        fraction = 0.70 + 0.22 * position / max(len(top_aspects), 1)
        _report(progress, f"Summarizing and verifying '{aspect.name}'", fraction)
        evidence = retrieve_evidence(
            aspect.name, index, encoder, settings.retrieval_k, has_ratings
        )
        try:
            draft = write_summary(llm, aspect.name, evidence, settings.llm_max_retries)
        except LLMError as error:
            logger.warning("Summary for %r failed: %s", aspect.name, error)
            continue
        summary = verify_summary(
            aspect.name,
            draft,
            evidence,
            llm=llm,
            nli=nli,
            mode=settings.verification_mode,
            nli_threshold=settings.nli_entailment_threshold,
            attempts=settings.llm_max_retries,
        )
        summaries.append(summary)

    # Stage 8 / component 5: recommendations
    _report(progress, "Writing recommendations", 0.94)
    try:
        recommendations = recommend(llm, aspect_stats[:10], summaries, attempts=settings.llm_max_retries)
    except LLMError as error:
        logger.warning("Recommendations failed: %s", error)
        recommendations = Recommendations(buyer_tips=[], team_actions=[])

    analysis = ProductAnalysis(
        product_id=product_id,
        product_title=product_title,
        llm_name=llm.name,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        review_count=len(reviews),
        average_rating=average_rating(reviews),
        sentiment_counts=count_sentiments(reviews),
        aspects=aspect_stats,
        summaries=summaries,
        recommendations=recommendations,
        preprocess_report=preprocess_report,
        extraction_report=extraction_report,
    )
    _report(progress, "Done", 1.0)
    return PipelineResult(
        analysis=analysis, reviews=reviews, opinions=opinions, chunks=chunks, index=index
    )
