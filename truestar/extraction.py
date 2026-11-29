"""Component 1: aspect-based sentiment extraction with a decoder LLM.

Reviews are sent in small batches. For each review the LLM returns the overall
sentiment and a list of {aspect, sentiment, evidence quote}. The reply is
validated against `ExtractionBatch`, then checked in code:

* every input review must appear in the reply (missing ones are retried alone),
* every evidence quote must appear verbatim in its review (otherwise the
  aspect is dropped, because an invented quote means an unsupported opinion).
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from truestar.llm import LLMClient, LLMError, generate_structured
from truestar.preprocess import normalize_for_matching
from truestar.prompts import EXTRACTION_SYSTEM, build_extraction_messages
from truestar.schemas import ExtractionBatch, ExtractionReport, ReviewExtraction

logger = logging.getLogger(__name__)

OPINION_COLUMNS = ["review_id", "aspect_phrase", "sentiment", "evidence"]


def quote_appears_in(quote: str, review_text: str) -> bool:
    """True when the quote is in the review, ignoring case and whitespace differences."""
    normalized_quote = normalize_for_matching(quote).strip(" .,!?;:\"'")
    if normalized_quote == "":
        return False
    return normalized_quote in normalize_for_matching(review_text)


def make_batches(items: list, batch_size: int) -> list[list]:
    batches = []
    for start in range(0, len(items), batch_size):
        batches.append(items[start : start + batch_size])
    return batches


def extract_batch(
    llm: LLMClient, reviews: list[dict], few_shot: bool, attempts: int
) -> dict[str, ReviewExtraction]:
    """Run one batch. Returns review_id -> extraction for the reviews the LLM answered."""
    messages = build_extraction_messages(reviews, few_shot=few_shot)
    result = generate_structured(
        llm, EXTRACTION_SYSTEM, messages, ExtractionBatch, max_tokens=8000, attempts=attempts
    )

    expected_ids = set()
    for review in reviews:
        expected_ids.add(review["review_id"])

    answered = {}
    for extraction in result.reviews:
        if extraction.review_id in expected_ids:
            answered[extraction.review_id] = extraction
    return answered


def extract_with_fallback(
    llm: LLMClient, reviews: list[dict], few_shot: bool, attempts: int
) -> dict[str, ReviewExtraction]:
    """Extract a batch; reviews missing from the reply are retried one at a time."""
    try:
        answered = extract_batch(llm, reviews, few_shot, attempts)
    except LLMError as error:
        logger.warning("Batch failed, retrying reviews one by one: %s", error)
        answered = {}

    for review in reviews:
        if review["review_id"] in answered or len(reviews) == 1:
            continue
        try:
            single = extract_batch(llm, [review], few_shot, attempts)
            answered.update(single)
        except LLMError as error:
            logger.warning("Review %s could not be extracted: %s", review["review_id"], error)
    return answered


def extract_aspects(
    llm: LLMClient,
    reviews: pd.DataFrame,
    batch_size: int = 8,
    few_shot: bool = True,
    max_workers: int = 4,
    attempts: int = 3,
    progress=None,
) -> tuple[pd.DataFrame, pd.DataFrame, ExtractionReport]:
    """Run extraction over all reviews.

    Args:
        progress: optional callback `progress(done_batches, total_batches)`.

    Returns:
        sentiments: DataFrame with review_id and overall_sentiment.
        opinions: one row per aspect opinion (review_id, aspect_phrase, sentiment, evidence).
        report: counts of kept and dropped results.
    """
    review_items = []
    text_by_id = {}
    for review in reviews.itertuples(index=False):
        review_items.append({"review_id": review.review_id, "text": review.text})
        text_by_id[review.review_id] = review.text

    batches = make_batches(review_items, batch_size)
    all_answers: dict[str, ReviewExtraction] = {}

    # Batches are independent, so a few run in parallel to cut waiting time.
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for batch in batches:
            futures.append(executor.submit(extract_with_fallback, llm, batch, few_shot, attempts))
        for done_count, future in enumerate(futures, start=1):
            all_answers.update(future.result())
            if progress is not None:
                progress(done_count, len(batches))

    report = ExtractionReport()
    sentiment_rows = []
    opinion_rows = []
    for review_id, text in text_by_id.items():
        extraction = all_answers.get(review_id)
        if extraction is None:
            report.reviews_failed += 1
            continue
        report.reviews_extracted += 1
        sentiment_rows.append(
            {"review_id": review_id, "overall_sentiment": extraction.overall_sentiment}
        )
        for opinion in extraction.aspects:
            if not quote_appears_in(opinion.evidence, text):
                report.aspects_dropped_bad_quote += 1
                continue
            aspect_phrase = normalize_for_matching(opinion.aspect)
            if aspect_phrase == "":
                continue
            report.aspects_kept += 1
            opinion_rows.append(
                {
                    "review_id": review_id,
                    "aspect_phrase": aspect_phrase,
                    "sentiment": opinion.sentiment,
                    "evidence": opinion.evidence.strip(),
                }
            )

    sentiments = pd.DataFrame(sentiment_rows, columns=["review_id", "overall_sentiment"])
    opinions = pd.DataFrame(opinion_rows, columns=OPINION_COLUMNS)
    return sentiments, opinions, report
