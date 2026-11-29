"""Prompt templates for every LLM step.

Keeping prompts in one file makes them easy to review and to change for
experiments (for example zero-shot vs. few-shot extraction).
"""

import json

# ---------------------------------------------------------------------------
# Component 1: aspect-based sentiment extraction
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM = """You analyze customer product reviews.

For every review you receive, return:
- review_id: copied exactly from the input.
- overall_sentiment: "positive", "neutral" or "negative" for the review as a whole.
  Use "neutral" for reviews that are mixed or express no clear opinion.
- aspects: every product aspect the reviewer gives an opinion about. For each one:
  - aspect: a short lowercase noun phrase of 1 to 3 words naming the product feature,
    such as "battery life", "sound quality", "fit", "price", "customer service".
    Do not use vague aspects like "product", "item" or "it".
  - sentiment: "positive", "neutral" or "negative" toward that aspect only.
  - evidence: a short quote copied word for word from the review that shows the opinion.
    Do not paraphrase, fix spelling, or join separate sentences.

A review can praise one aspect and criticize another. Return an empty aspects list
when the review mentions no specific aspect. Return one entry per input review."""

# Hand-labeled examples used for few-shot prompting. They are written to show
# the hard cases: mixed reviews, neutral reviews, and reviews with no aspects.
FEW_SHOT_REVIEWS = [
    {
        "review_id": "EX1",
        "text": "Great screen and the speakers are loud, but the battery dies by noon. "
        "Returned it after a week.",
    },
    {
        "review_id": "EX2",
        "text": "It works. Nothing special. Shipping took longer than promised.",
    },
    {
        "review_id": "EX3",
        "text": "Love it!!! Best purchase this year.",
    },
]

FEW_SHOT_ANSWER = {
    "reviews": [
        {
            "review_id": "EX1",
            "overall_sentiment": "negative",
            "aspects": [
                {"aspect": "screen", "sentiment": "positive", "evidence": "Great screen"},
                {
                    "aspect": "speakers",
                    "sentiment": "positive",
                    "evidence": "the speakers are loud",
                },
                {
                    "aspect": "battery life",
                    "sentiment": "negative",
                    "evidence": "the battery dies by noon",
                },
            ],
        },
        {
            "review_id": "EX2",
            "overall_sentiment": "neutral",
            "aspects": [
                {
                    "aspect": "shipping",
                    "sentiment": "negative",
                    "evidence": "Shipping took longer than promised",
                }
            ],
        },
        {"review_id": "EX3", "overall_sentiment": "positive", "aspects": []},
    ]
}


def format_reviews_block(reviews: list[dict]) -> str:
    """Wrap reviews in tags so the model can tell where each one starts and ends."""
    parts = []
    for review in reviews:
        parts.append(f'<review id="{review["review_id"]}">\n{review["text"]}\n</review>')
    return "\n\n".join(parts)


def build_extraction_messages(reviews: list[dict], few_shot: bool) -> list[dict]:
    """Chat messages for one extraction batch.

    With few_shot=True the labeled examples are shown first as a previous
    user/assistant exchange.
    """
    messages = []
    if few_shot:
        messages.append({"role": "user", "content": format_reviews_block(FEW_SHOT_REVIEWS)})
        messages.append({"role": "assistant", "content": json.dumps(FEW_SHOT_ANSWER)})
    messages.append({"role": "user", "content": format_reviews_block(reviews)})
    return messages


# ---------------------------------------------------------------------------
# Component 3: grounded aspect summarization (RAG)
# ---------------------------------------------------------------------------

SUMMARY_SYSTEM = """You write grounded summaries of customer reviews about one product aspect.

You receive the aspect name and a set of reviews, each with an ID. Using ONLY those
reviews, write:
- strengths: up to 3 things customers like about this aspect.
- complaints: up to 3 things customers dislike about this aspect.

Rules:
- Each claim is one specific sentence about the product, for example
  "The battery lasts a full day of heavy use." Write about the product,
  not about the reviewers, and do not use words like "many", "most" or "some reviewers".
- Each claim lists 1 to 3 review IDs whose text directly states it. Cite only IDs
  from the input.
- Do not add facts that no review states. If the reviews contain no strengths
  (or no complaints) about this aspect, return an empty list."""


def build_summary_messages(aspect: str, evidence: dict[str, str]) -> list[dict]:
    reviews = []
    for review_id, text in evidence.items():
        reviews.append({"review_id": review_id, "text": text})
    content = f"Aspect: {aspect}\n\nReviews:\n\n{format_reviews_block(reviews)}"
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# Component 4: claim verification (LLM judge)
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """You check whether summary claims are supported by the reviews they cite.

For each numbered claim, read only the reviews it cites. A claim is supported when
those reviews state it directly or it follows with no extra assumptions. A claim is
NOT supported when it exaggerates, adds details, reverses the meaning, or relies on
reviews it does not cite. Being on the same topic is not enough.

Return one verdict per claim with its claim_number, supported (true/false) and a
one-sentence reason."""


def build_judge_messages(claims: list[dict], evidence: dict[str, str]) -> list[dict]:
    """`claims` items have keys `text` and `review_ids`."""
    lines = ["Claims:"]
    for number, claim in enumerate(claims, start=1):
        cited = ", ".join(claim["review_ids"])
        lines.append(f"{number}. {claim['text']} (cites: {cited})")

    cited_ids = []
    for claim in claims:
        for review_id in claim["review_ids"]:
            if review_id not in cited_ids:
                cited_ids.append(review_id)

    reviews = []
    for review_id in cited_ids:
        reviews.append({"review_id": review_id, "text": evidence.get(review_id, "")})

    content = "\n".join(lines) + "\n\nCited reviews:\n\n" + format_reviews_block(reviews)
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# Component 5: evidence-based recommendations
# ---------------------------------------------------------------------------

RECOMMEND_SYSTEM = """You turn review analysis into practical recommendations.

You receive aspect statistics for one product and, when available, verified
claims from its reviews (each with the review IDs that support it). Write:
- buyer_tips: 2 to 4 tips that help a shopper decide whether this product fits
  them, or how to get the most out of it.
- team_actions: 2 to 4 concrete actions for the product team, ordered by priority.
  Priority is "high" for frequent, strongly negative issues, "medium" for
  moderate ones, "low" for minor improvements.

Rules:
- Base every recommendation on the statistics and verified claims given.
  Do not invent problems or features.
- For each item, list the aspects it concerns and the review IDs of the verified
  claims that back it (copy the IDs exactly; use an empty list when you have no claims).
- Keep each item to one or two sentences."""


def build_recommend_messages(stats_lines: list[str], claim_lines: list[str]) -> list[dict]:
    content = "Aspect statistics (mentions, positive %, negative %):\n"
    content += "\n".join(stats_lines)
    if claim_lines:
        content += "\n\nVerified claims:\n" + "\n".join(claim_lines)
    else:
        content += "\n\nVerified claims: none available."
    return [{"role": "user", "content": content}]
