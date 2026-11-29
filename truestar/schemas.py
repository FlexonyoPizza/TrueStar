"""Pydantic schemas.

Two kinds of models live here:

* LLM output schemas (`ExtractionBatch`, `SummaryDraft`, `JudgeResult`,
  `Recommendations`). They are sent to the LLM as JSON schemas and every
  response is validated against them.
* Result schemas (`VerifiedClaim`, `AspectSummary`, `ProductAnalysis`, ...)
  that the pipeline builds and saves to disk for the dashboard.

LLM output schemas avoid validation constraints such as min/max length,
because structured-output backends do not all support them. Business rules
(for example "evidence must be a verbatim quote") are checked in code instead.
"""

from typing import Literal

from pydantic import BaseModel, Field

Sentiment = Literal["positive", "neutral", "negative"]
ClaimKind = Literal["strength", "complaint"]
ClaimStatus = Literal["verified", "flagged", "removed"]
Priority = Literal["high", "medium", "low"]


# ---------------------------------------------------------------------------
# Component 1: aspect-based sentiment extraction (LLM output)
# ---------------------------------------------------------------------------


class AspectOpinion(BaseModel):
    aspect: str = Field(description="Short lowercase noun phrase, e.g. 'battery life'.")
    sentiment: Sentiment
    evidence: str = Field(description="Exact quote copied from the review that shows the opinion.")


class ReviewExtraction(BaseModel):
    review_id: str
    overall_sentiment: Sentiment
    aspects: list[AspectOpinion]


class ExtractionBatch(BaseModel):
    reviews: list[ReviewExtraction]


# ---------------------------------------------------------------------------
# Component 3: grounded aspect summarization (LLM output)
# ---------------------------------------------------------------------------


class DraftClaim(BaseModel):
    text: str = Field(description="One specific statement about the product.")
    review_ids: list[str] = Field(description="IDs of the reviews that state this directly.")


class SummaryDraft(BaseModel):
    strengths: list[DraftClaim]
    complaints: list[DraftClaim]


# ---------------------------------------------------------------------------
# Component 4: claim verification (LLM judge output)
# ---------------------------------------------------------------------------


class JudgeVerdict(BaseModel):
    claim_number: int
    supported: bool
    reason: str


class JudgeResult(BaseModel):
    verdicts: list[JudgeVerdict]


# ---------------------------------------------------------------------------
# Component 5: evidence-based recommendations (LLM output)
# ---------------------------------------------------------------------------


class BuyerTip(BaseModel):
    tip: str
    aspects: list[str]
    review_ids: list[str]


class TeamAction(BaseModel):
    action: str
    priority: Priority
    rationale: str
    aspects: list[str]
    review_ids: list[str]


class Recommendations(BaseModel):
    buyer_tips: list[BuyerTip]
    team_actions: list[TeamAction]


# ---------------------------------------------------------------------------
# Pipeline results (saved to disk, read by the dashboard)
# ---------------------------------------------------------------------------


class RepresentativeReview(BaseModel):
    review_id: str
    sentiment: Sentiment
    evidence: str


class AspectStats(BaseModel):
    name: str
    mentions: int
    positive: int
    neutral: int
    negative: int
    phrases: list[str]
    representative_reviews: list[RepresentativeReview] = []

    @property
    def positive_share(self) -> float:
        if self.mentions == 0:
            return 0.0
        return self.positive / self.mentions

    @property
    def negative_share(self) -> float:
        if self.mentions == 0:
            return 0.0
        return self.negative / self.mentions


class VerifiedClaim(BaseModel):
    text: str
    kind: ClaimKind
    review_ids: list[str]
    status: ClaimStatus
    nli_score: float | None = None
    judge_supported: bool | None = None
    judge_reason: str = ""
    note: str = ""


class AspectSummary(BaseModel):
    aspect: str
    claims: list[VerifiedClaim]
    # Review ID -> the evidence text the summarizer saw for that review.
    evidence: dict[str, str]

    def claims_with_status(self, *statuses: str) -> list[VerifiedClaim]:
        selected = []
        for claim in self.claims:
            if claim.status in statuses:
                selected.append(claim)
        return selected


class PreprocessReport(BaseModel):
    input_reviews: int = 0
    empty_removed: int = 0
    duplicates_removed: int = 0
    non_english_removed: int = 0
    kept_reviews: int = 0
    reviews_split: int = 0
    total_chunks: int = 0
    total_tokens: int = 0


class ExtractionReport(BaseModel):
    reviews_extracted: int = 0
    reviews_failed: int = 0
    aspects_kept: int = 0
    aspects_dropped_bad_quote: int = 0


class ProductAnalysis(BaseModel):
    product_id: str
    product_title: str
    llm_name: str
    created_at: str
    review_count: int
    average_rating: float | None
    sentiment_counts: dict[str, int]
    aspects: list[AspectStats]
    summaries: list[AspectSummary]
    recommendations: Recommendations
    preprocess_report: PreprocessReport
    extraction_report: ExtractionReport
