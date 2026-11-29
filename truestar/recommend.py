"""Component 5: evidence-based recommendations.

The decoder reasons over two inputs: aspect statistics (how often each aspect
comes up and how positive or negative it is) and the verified summary claims
with their review IDs. It returns buyer tips and prioritized product-team
actions. In code, we then drop any cited review ID that does not belong to a
verified claim, so every recommendation links only to checked evidence.
"""

from truestar.llm import LLMClient, generate_structured
from truestar.prompts import RECOMMEND_SYSTEM, build_recommend_messages
from truestar.schemas import AspectStats, AspectSummary, Recommendations


def format_stats_lines(aspects: list[AspectStats]) -> list[str]:
    lines = []
    for aspect in aspects:
        positive_percent = round(aspect.positive_share * 100)
        negative_percent = round(aspect.negative_share * 100)
        lines.append(
            f"- {aspect.name}: {aspect.mentions} mentions, "
            f"{positive_percent}% positive, {negative_percent}% negative"
        )
    return lines


def format_claim_lines(summaries: list[AspectSummary]) -> list[str]:
    lines = []
    for summary in summaries:
        for claim in summary.claims_with_status("verified"):
            ids = ", ".join(claim.review_ids)
            lines.append(f"- [{summary.aspect} | {claim.kind}] {claim.text} (reviews: {ids})")
    return lines


def verified_review_ids(summaries: list[AspectSummary]) -> set[str]:
    ids = set()
    for summary in summaries:
        for claim in summary.claims_with_status("verified"):
            ids.update(claim.review_ids)
    return ids


def keep_allowed_ids(review_ids: list[str], allowed_ids: set[str]) -> list[str]:
    kept = []
    for review_id in review_ids:
        if review_id in allowed_ids and review_id not in kept:
            kept.append(review_id)
    return kept


def recommend(
    llm: LLMClient,
    aspects: list[AspectStats],
    summaries: list[AspectSummary],
    use_claims: bool = True,
    attempts: int = 3,
) -> Recommendations:
    """Produce recommendations.

    use_claims=False gives the evaluation baseline that sees only aspect counts.
    """
    stats_lines = format_stats_lines(aspects)
    claim_lines = []
    if use_claims:
        claim_lines = format_claim_lines(summaries)

    messages = build_recommend_messages(stats_lines, claim_lines)
    result = generate_structured(
        llm, RECOMMEND_SYSTEM, messages, Recommendations, max_tokens=4000, attempts=attempts
    )

    allowed_ids = set()
    if use_claims:
        allowed_ids = verified_review_ids(summaries)
    for tip in result.buyer_tips:
        tip.review_ids = keep_allowed_ids(tip.review_ids, allowed_ids)
    for action in result.team_actions:
        action.review_ids = keep_allowed_ids(action.review_ids, allowed_ids)

    priority_order = {"high": 0, "medium": 1, "low": 2}
    result.team_actions.sort(key=lambda action: priority_order[action.priority])
    return result
