"""The dashboard sections. Each `render_*` function draws one tab."""

import pandas as pd
import streamlit as st

from truestar.encoders import TextEncoder
from truestar.schemas import AspectStats, AspectSummary, ProductAnalysis, VerifiedClaim
from truestar.vector_index import ReviewIndex, keep_best_hit_per_review
from ui import charts

EXCERPT_CHARS = 280
STATUS_ICONS = {"verified": "✅", "flagged": "⚠️", "removed": "🚫"}
PRIORITY_COLORS = {"high": "red", "medium": "orange", "low": "gray"}
SENTIMENT_ICONS = {"positive": "👍", "neutral": "😐", "negative": "👎"}


def excerpt(text: str, max_chars: int = EXCERPT_CHARS) -> str:
    """Short excerpt, so the app shows evidence without republishing whole reviews."""
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def stars(rating) -> str:
    if rating is None or pd.isna(rating):
        return "no rating"
    return f"{rating:.0f}★"


class ReviewLookup:
    """Find a review's text, rating and sentiment by ID."""

    def __init__(self, reviews: pd.DataFrame):
        self._rows = {}
        for review in reviews.to_dict("records"):
            self._rows[review["review_id"]] = review

    def describe(self, review_id: str) -> str:
        review = self._rows.get(review_id)
        if review is None:
            return f"**{review_id}** (not found)"
        sentiment = review.get("overall_sentiment") or "unknown"
        return f"**{review_id}** · {stars(review.get('rating'))} · {sentiment}"

    def text(self, review_id: str) -> str:
        review = self._rows.get(review_id)
        if review is None:
            return ""
        return str(review["text"])


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


def count_claims(summaries: list[AspectSummary]) -> tuple[int, int]:
    """(verified claims, all claims)."""
    verified = 0
    total = 0
    for summary in summaries:
        total += len(summary.claims)
        verified += len(summary.claims_with_status("verified"))
    return verified, total


def render_header(analysis: ProductAnalysis) -> None:
    st.header(analysis.product_title)
    st.caption(
        f"Product ID {analysis.product_id} · analyzed with {analysis.llm_name} · {analysis.created_at[:10]}"
    )
    total_reviews = max(analysis.review_count, 1)
    positive_share = analysis.sentiment_counts.get("positive", 0) / total_reviews
    verified, total_claims = count_claims(analysis.summaries)

    columns = st.columns(4)
    columns[0].metric("Reviews analyzed", f"{analysis.review_count:,}")
    if analysis.average_rating is None:
        columns[1].metric("Average rating", "n/a")
    else:
        columns[1].metric("Average rating", f"{analysis.average_rating:.2f} ★")
    columns[2].metric("Positive reviews", f"{positive_share:.0%}")
    columns[3].metric(
        "Verified claims",
        f"{verified} of {total_claims}",
        help="Summary claims that passed both the NLI check and the LLM judge.",
    )


# ---------------------------------------------------------------------------
# Overview tab
# ---------------------------------------------------------------------------


def render_overview(analysis: ProductAnalysis, reviews: pd.DataFrame) -> None:
    left, right = st.columns(2)
    with left:
        st.subheader("Overall sentiment")
        st.caption("Classified by the LLM from the review text, not from the star rating.")
        st.plotly_chart(charts.sentiment_distribution(analysis.sentiment_counts), width="stretch")
    with right:
        st.subheader("Star ratings")
        if reviews["rating"].notna().any():
            st.caption("What reviewers selected.")
            st.plotly_chart(charts.rating_distribution(reviews["rating"]), width="stretch")
        else:
            st.info("This dataset has no star ratings.")

    if reviews["rating"].notna().any() and "overall_sentiment" in reviews:
        st.subheader("Where stars and text disagree")
        st.caption("Reviews whose text sentiment differs from what the star rating suggests.")
        mismatched = find_rating_mismatches(reviews)
        if len(mismatched) == 0:
            st.write("No clear mismatches found.")
        else:
            for review in mismatched.head(4).to_dict("records"):
                st.markdown(
                    f"{stars(review['rating'])} but **{review['overall_sentiment']}** text "
                    f"({review['review_id']}): _{excerpt(review['text'], 200)}_"
                )

    with st.expander("Pipeline report"):
        render_pipeline_report(analysis)


def find_rating_mismatches(reviews: pd.DataFrame) -> pd.DataFrame:
    high_but_negative = (reviews["rating"] >= 4) & (reviews["overall_sentiment"] == "negative")
    low_but_positive = (reviews["rating"] <= 2) & (reviews["overall_sentiment"] == "positive")
    return reviews[high_but_negative | low_but_positive]


def render_pipeline_report(analysis: ProductAnalysis) -> None:
    pre = analysis.preprocess_report
    ext = analysis.extraction_report
    rows = [
        ("Reviews received", pre.input_reviews),
        ("Removed: empty", pre.empty_removed),
        ("Removed: duplicates", pre.duplicates_removed),
        ("Removed: non-English", pre.non_english_removed),
        ("Reviews kept", pre.kept_reviews),
        ("Subword tokens (encoder tokenizer)", pre.total_tokens),
        ("Long reviews split into chunks", pre.reviews_split),
        ("Chunks indexed in ChromaDB", pre.total_chunks),
        ("Reviews extracted by the LLM", ext.reviews_extracted),
        ("Reviews the LLM failed on", ext.reviews_failed),
        ("Aspect opinions kept", ext.aspects_kept),
        ("Aspect opinions dropped (quote not verbatim)", ext.aspects_dropped_bad_quote),
    ]
    table = pd.DataFrame(rows, columns=["Step", "Count"])
    st.dataframe(table, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Aspects tab
# ---------------------------------------------------------------------------

MIN_MENTIONS_FOR_RANKING = 5


def render_aspects(analysis: ProductAnalysis, lookup: ReviewLookup) -> None:
    if len(analysis.aspects) == 0:
        st.info("No product aspects were found in these reviews.")
        return

    st.subheader("Aspect sentiment")
    st.caption("Most discussed aspects first. Similar phrases are grouped into one aspect.")
    st.plotly_chart(charts.aspect_sentiment_chart(analysis.aspects), width="stretch")

    ranked = []
    for aspect in analysis.aspects:
        if aspect.mentions >= MIN_MENTIONS_FOR_RANKING:
            ranked.append(aspect)
    if len(ranked) == 0:
        ranked = analysis.aspects

    praised = []
    criticized = []
    for aspect in ranked:
        if aspect.positive > 0:
            praised.append(aspect)
        if aspect.negative > 0:
            criticized.append(aspect)
    praised.sort(key=lambda aspect: aspect.positive_share, reverse=True)
    criticized.sort(key=lambda aspect: aspect.negative_share, reverse=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Most praised")
        if len(praised) == 0:
            st.write("No aspect received clear praise.")
        for aspect in praised[:5]:
            st.markdown(f"- **{aspect.name}**: {aspect.positive_share:.0%} positive of {aspect.mentions} mentions")
    with right:
        st.subheader("Most criticized")
        if len(criticized) == 0:
            st.write("No aspect received clear complaints.")
        for aspect in criticized[:5]:
            st.markdown(f"- **{aspect.name}**: {aspect.negative_share:.0%} negative of {aspect.mentions} mentions")

    st.subheader("Representative reviews")
    names = []
    for aspect in analysis.aspects:
        names.append(aspect.name)
    chosen_name = st.selectbox("Aspect", names)
    chosen = analysis.aspects[names.index(chosen_name)]
    render_aspect_detail(chosen, lookup)


def render_aspect_detail(aspect: AspectStats, lookup: ReviewLookup) -> None:
    st.caption("Phrases grouped into this aspect: " + ", ".join(aspect.phrases[:15]))
    st.caption("The reviews below are the ones nearest the center of this aspect's embedding cluster.")
    if len(aspect.representative_reviews) == 0:
        st.write("No positive or negative opinions on this aspect.")
    for review in aspect.representative_reviews:
        icon = SENTIMENT_ICONS[review.sentiment]
        st.markdown(f"{icon} “{review.evidence}” · {lookup.describe(review.review_id)}")


# ---------------------------------------------------------------------------
# Summaries tab
# ---------------------------------------------------------------------------


def render_summaries(analysis: ProductAnalysis, lookup: ReviewLookup) -> None:
    if len(analysis.summaries) == 0:
        st.info("No summaries were produced for this product.")
        return

    st.caption(
        "Each claim is written from retrieved reviews and cites them. "
        "✅ verified by both the NLI model and the LLM judge · "
        "⚠️ flagged: only one check agreed · 🚫 removed: unsupported."
    )
    show_removed = st.toggle("Show removed claims", value=False)

    for summary in analysis.summaries:
        st.subheader(summary.aspect.capitalize())
        left, right = st.columns(2)
        with left:
            st.markdown("**Strengths**")
            render_claim_list(summary, "strength", show_removed, lookup)
        with right:
            st.markdown("**Complaints**")
            render_claim_list(summary, "complaint", show_removed, lookup)


def render_claim_list(summary: AspectSummary, kind: str, show_removed: bool, lookup: ReviewLookup) -> None:
    shown = 0
    for claim in summary.claims:
        if claim.kind != kind:
            continue
        if claim.status == "removed" and not show_removed:
            continue
        render_claim(claim, summary.evidence, lookup)
        shown += 1
    if shown == 0:
        st.write("None found in the retrieved reviews.")


def render_claim(claim: VerifiedClaim, evidence: dict[str, str], lookup: ReviewLookup) -> None:
    icon = STATUS_ICONS[claim.status]
    cited = ", ".join(claim.review_ids) if claim.review_ids else "none"
    st.markdown(f"{icon} {claim.text}  \n<small>Cites: {cited}</small>", unsafe_allow_html=True)
    with st.expander("Evidence and checks"):
        details = []
        if claim.nli_score is not None:
            details.append(f"NLI entailment: {claim.nli_score:.2f}")
        if claim.judge_supported is not None:
            verdict = "supported" if claim.judge_supported else "not supported"
            details.append(f"LLM judge: {verdict}. {claim.judge_reason}")
        if claim.note:
            details.append(claim.note)
        for line in details:
            st.caption(line)
        for review_id in claim.review_ids:
            st.markdown(f"{lookup.describe(review_id)}: _{excerpt(evidence.get(review_id, ''))}_")


# ---------------------------------------------------------------------------
# Recommendations tab
# ---------------------------------------------------------------------------


def render_recommendations(analysis: ProductAnalysis, lookup: ReviewLookup) -> None:
    recommendations = analysis.recommendations
    if len(recommendations.buyer_tips) == 0 and len(recommendations.team_actions) == 0:
        st.info("No recommendations were produced for this product.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("For buyers")
        for tip in recommendations.buyer_tips:
            st.markdown(f"- {tip.tip}")
            render_evidence_links(tip.aspects, tip.review_ids, lookup)
    with right:
        st.subheader("For the product team")
        for action in recommendations.team_actions:
            color = PRIORITY_COLORS[action.priority]
            st.markdown(f":{color}-badge[{action.priority} priority] **{action.action}**")
            st.caption(action.rationale)
            render_evidence_links(action.aspects, action.review_ids, lookup)


def render_evidence_links(aspects: list[str], review_ids: list[str], lookup: ReviewLookup) -> None:
    label = "Evidence"
    if aspects:
        label += " · " + ", ".join(aspects)
    with st.expander(label):
        if len(review_ids) == 0:
            st.caption("Based on aspect statistics only (no verified claim cited).")
        for review_id in review_ids:
            st.markdown(f"{lookup.describe(review_id)}: _{excerpt(lookup.text(review_id))}_")


# ---------------------------------------------------------------------------
# Search tab
# ---------------------------------------------------------------------------


def render_search(index: ReviewIndex, encoder: TextEncoder, lookup: ReviewLookup) -> None:
    st.caption("Semantic search: finds reviews by meaning, not exact words.")
    query = st.text_input("Search reviews", placeholder="e.g. stopped charging after a month")
    star_filter = st.segmented_control(
        "Ratings", ["All", "Positive (4-5★)", "Critical (1-3★)"], default="All"
    )
    if not query:
        return

    min_rating = None
    max_rating = None
    if star_filter == "Positive (4-5★)":
        min_rating = 4
    elif star_filter == "Critical (1-3★)":
        max_rating = 3

    query_embedding = encoder.encode([query])[0]
    hits = index.search(query_embedding, k=30, min_rating=min_rating, max_rating=max_rating)
    hits = keep_best_hit_per_review(hits)[:10]
    if len(hits) == 0:
        st.write("No matching reviews.")
        return
    for hit in hits:
        st.markdown(f"{lookup.describe(hit.review_id)} · similarity {hit.similarity:.2f}  \n_{excerpt(hit.text)}_")


# ---------------------------------------------------------------------------
# How it works tab
# ---------------------------------------------------------------------------

HOW_IT_WORKS = """
TrueStar runs every product's reviews through eight stages. An **encoder**
(BERT-family) handles embeddings, retrieval and NLI; a **decoder** (Claude, or an
open-weight model through Ollama) handles extraction and writing.

| Stage | What happens |
|---|---|
| 1. Ingest | Load a preloaded product or an uploaded CSV (text, rating, date). Reviewer identities are dropped. |
| 2. Preprocess | Remove empty, duplicate and non-English reviews; count subword tokens; split reviews longer than the encoder's window. |
| 3. Extract (component 1) | The decoder reads batches of reviews with few-shot examples and returns JSON: overall sentiment plus {aspect, sentiment, evidence quote}. Pydantic validates it; quotes not found verbatim are dropped. |
| 4. Embed + index (component 2) | all-MiniLM-L6-v2 embeds each review chunk; vectors go to ChromaDB with rating metadata. |
| 5. Normalize aspects (component 2) | Aspect phrases are embedded and clustered by cosine similarity into canonical aspects. Sentiment still comes from stage 3. |
| 6. RAG summarize (component 3) | For each top aspect, the closest positive and critical reviews are retrieved and the decoder writes strengths/complaints that cite review IDs. |
| 7. Verify (component 4) | Each claim is checked against its cited reviews by a DeBERTa-v3 NLI model and an LLM judge. Unsupported claims are flagged or removed. |
| 8. Recommend (component 5) | The decoder combines aspect statistics with verified claims into buyer tips and prioritized product-team actions. |
"""


def render_how_it_works() -> None:
    st.markdown(HOW_IT_WORKS)
