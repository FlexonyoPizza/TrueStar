"""Component 4: claim verification (hallucination mitigation).

A retrieved review can be on topic without supporting a claim, so every
summary claim is checked against the reviews it cites:

1. Citation check: cited IDs must be among the reviews the summarizer saw.
   A claim with no valid citation is removed.
2. NLI check: an NLI cross-encoder scores whether each cited review entails
   the claim. The claim passes if its best-supported citation reaches the
   entailment threshold.
3. LLM judge: the decoder reads the claim and its cited reviews and says
   whether the claim is supported.

How the checks combine depends on `mode`:
* "both": both pass -> verified; one passes -> flagged; none -> removed.
* "nli" or "llm": the single check decides verified vs. removed.
"""

import logging

from truestar.encoders import NLIModel
from truestar.llm import LLMClient, LLMError, generate_structured
from truestar.prompts import JUDGE_SYSTEM, build_judge_messages
from truestar.schemas import AspectSummary, DraftClaim, JudgeResult, SummaryDraft, VerifiedClaim

logger = logging.getLogger(__name__)

VALID_MODES = ("both", "nli", "llm")


def keep_known_citations(claim: DraftClaim, evidence: dict[str, str]) -> list[str]:
    """Cited IDs that exist in the evidence, without duplicates, in citation order."""
    valid_ids = []
    for review_id in claim.review_ids:
        cleaned = review_id.strip()
        if cleaned in evidence and cleaned not in valid_ids:
            valid_ids.append(cleaned)
    return valid_ids


def nli_support_score(nli: NLIModel, claim_text: str, review_ids: list[str], evidence: dict[str, str]) -> float:
    """Highest entailment probability among the cited reviews."""
    premises = []
    for review_id in review_ids:
        premises.append(evidence[review_id])
    hypotheses = [claim_text] * len(premises)
    scores = nli.entailment_scores(premises, hypotheses)
    if len(scores) == 0:
        return 0.0
    return max(scores)


def judge_claims(
    llm: LLMClient, claims: list[VerifiedClaim], evidence: dict[str, str], attempts: int = 3
) -> dict[int, tuple[bool, str]]:
    """Ask the LLM judge about every claim at once.

    Returns claim position (0-based) -> (supported, reason). Claims the judge
    skipped are missing from the result.
    """
    claim_inputs = []
    for claim in claims:
        claim_inputs.append({"text": claim.text, "review_ids": claim.review_ids})
    messages = build_judge_messages(claim_inputs, evidence)
    result = generate_structured(
        llm, JUDGE_SYSTEM, messages, JudgeResult, max_tokens=4000, attempts=attempts
    )

    verdicts = {}
    for verdict in result.verdicts:
        position = verdict.claim_number - 1
        if 0 <= position < len(claims):
            verdicts[position] = (verdict.supported, verdict.reason)
    return verdicts


def decide_status(nli_passed: bool | None, judge_passed: bool | None, mode: str) -> str:
    """Combine the check results into verified / flagged / removed."""
    if mode == "nli":
        return "verified" if nli_passed else "removed"
    if mode == "llm":
        return "verified" if judge_passed else "removed"

    # mode == "both". A missing judge verdict counts as "not confirmed".
    passed_count = 0
    if nli_passed:
        passed_count += 1
    if judge_passed:
        passed_count += 1
    if passed_count == 2:
        return "verified"
    if passed_count == 1:
        return "flagged"
    return "removed"


def verify_summary(
    aspect: str,
    draft: SummaryDraft,
    evidence: dict[str, str],
    llm: LLMClient | None,
    nli: NLIModel | None,
    mode: str = "both",
    nli_threshold: float = 0.5,
    attempts: int = 3,
) -> AspectSummary:
    """Check every claim in a draft summary and attach a status to each."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    if mode in ("both", "nli") and nli is None:
        raise ValueError(f"mode {mode!r} needs an NLI model")
    if mode in ("both", "llm") and llm is None:
        raise ValueError(f"mode {mode!r} needs an LLM judge")

    # 1. Citation check
    claims: list[VerifiedClaim] = []
    for kind, draft_claims in [("strength", draft.strengths), ("complaint", draft.complaints)]:
        for draft_claim in draft_claims:
            valid_ids = keep_known_citations(draft_claim, evidence)
            claim = VerifiedClaim(
                text=draft_claim.text.strip(),
                kind=kind,
                review_ids=valid_ids,
                status="removed",
            )
            if len(valid_ids) == 0:
                claim.note = "No valid review citation."
            claims.append(claim)

    claims_to_check = []
    for claim in claims:
        if len(claim.review_ids) > 0:
            claims_to_check.append(claim)

    # 2. NLI check
    nli_results: dict[int, bool] = {}
    if mode in ("both", "nli"):
        for position, claim in enumerate(claims_to_check):
            score = nli_support_score(nli, claim.text, claim.review_ids, evidence)
            claim.nli_score = round(score, 3)
            nli_results[position] = score >= nli_threshold

    # 3. LLM judge
    judge_results: dict[int, tuple[bool, str]] = {}
    if mode in ("both", "llm") and len(claims_to_check) > 0:
        try:
            judge_results = judge_claims(llm, claims_to_check, evidence, attempts)
        except LLMError as error:
            logger.warning("LLM judge failed for aspect %r: %s", aspect, error)

    for position, claim in enumerate(claims_to_check):
        judge_passed = None
        if position in judge_results:
            judge_passed, reason = judge_results[position]
            claim.judge_supported = judge_passed
            claim.judge_reason = reason
        nli_passed = nli_results.get(position)
        claim.status = decide_status(nli_passed, judge_passed, mode)

    return AspectSummary(aspect=aspect, claims=claims, evidence=evidence)
