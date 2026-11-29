"""Component 3: grounded aspect summarization (retrieval-augmented generation).

For each top aspect:
1. Embed a query for the aspect and retrieve the closest review chunks from
   ChromaDB. To hear both sides, we retrieve separately from positive reviews
   (4-5 stars) and critical reviews (1-3 stars) when ratings are available.
2. Put those reviews, with their IDs, into the decoder's context window and
   ask for strengths and complaints where every claim cites review IDs.

The evidence (review ID -> text) is returned alongside the draft so the
verifier checks each claim against exactly what the summarizer saw.
"""

from truestar.encoders import TextEncoder
from truestar.llm import LLMClient, generate_structured
from truestar.prompts import SUMMARY_SYSTEM, build_summary_messages
from truestar.schemas import SummaryDraft
from truestar.vector_index import ReviewIndex, SearchHit, keep_best_hit_per_review


def aspect_query(aspect: str) -> str:
    return f"What customers say about the {aspect}"


def retrieve_evidence(
    aspect: str,
    index: ReviewIndex,
    encoder: TextEncoder,
    k_per_side: int,
    has_ratings: bool,
) -> dict[str, str]:
    """Return review_id -> chunk text for the reviews most relevant to the aspect."""
    query_embedding = encoder.encode([aspect_query(aspect)])[0]

    # Ask for extra chunks because several may come from the same review.
    fetch_count = k_per_side * 3
    hits: list[SearchHit] = []
    if has_ratings:
        positive_hits = index.search(query_embedding, fetch_count, min_rating=4)
        critical_hits = index.search(query_embedding, fetch_count, max_rating=3)
        hits.extend(keep_best_hit_per_review(positive_hits)[:k_per_side])
        hits.extend(keep_best_hit_per_review(critical_hits)[:k_per_side])
    else:
        all_hits = index.search(query_embedding, fetch_count * 2)
        hits.extend(keep_best_hit_per_review(all_hits)[: k_per_side * 2])

    evidence = {}
    for hit in hits:
        evidence[hit.review_id] = hit.text
    return evidence


def write_summary(llm: LLMClient, aspect: str, evidence: dict[str, str], attempts: int = 3) -> SummaryDraft:
    """Ask the LLM for strengths and complaints grounded in `evidence`."""
    if len(evidence) == 0:
        return SummaryDraft(strengths=[], complaints=[])
    messages = build_summary_messages(aspect, evidence)
    return generate_structured(
        llm, SUMMARY_SYSTEM, messages, SummaryDraft, max_tokens=4000, attempts=attempts
    )
