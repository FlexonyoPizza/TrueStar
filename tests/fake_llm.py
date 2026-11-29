"""A deterministic stand-in for a real LLM, so tests run offline and free.

It answers each schema with simple keyword rules:
* extraction: an aspect for each known keyword found in a review, quoting the
  sentence that contains it;
* summaries: one claim per side, copying a sentence from a cited review;
* judge: marks every claim supported;
* recommendations: one tip and one action.
"""

import re

from truestar.preprocess import split_sentences
from truestar.schemas import (
    AspectOpinion,
    BuyerTip,
    DraftClaim,
    ExtractionBatch,
    JudgeResult,
    JudgeVerdict,
    Recommendations,
    ReviewExtraction,
    SummaryDraft,
    TeamAction,
)

KEYWORDS = {
    "battery": "battery life",
    "charge": "battery life",
    "sound": "sound quality",
    "audio": "sound quality",
    "price": "price",
    "fit": "fit",
}
NEGATIVE_WORDS = ["bad", "poor", "dies", "terrible", "broke", "awful", "weak"]
REVIEW_PATTERN = re.compile(r'<review id="([^"]+)">\n(.*?)\n</review>', re.DOTALL)


def sentiment_of(text: str) -> str:
    lowered = text.lower()
    for word in NEGATIVE_WORDS:
        if word in lowered:
            return "negative"
    return "positive"


class FakeLLM:
    name = "fake/keyword-rules"

    def __init__(self):
        self.calls = 0

    def complete_json(self, system, messages, schema, max_tokens):
        self.calls += 1
        last_message = messages[-1]["content"]
        if schema is ExtractionBatch:
            return self._extract(last_message)
        if schema is SummaryDraft:
            return self._summarize(last_message)
        if schema is JudgeResult:
            return self._judge(last_message)
        if schema is Recommendations:
            return Recommendations(
                buyer_tips=[BuyerTip(tip="Check battery needs.", aspects=["battery life"], review_ids=["R0001", "NOPE"])],
                team_actions=[
                    TeamAction(
                        action="Improve the battery.",
                        priority="high",
                        rationale="Most complaints mention it.",
                        aspects=["battery life"],
                        review_ids=[],
                    )
                ],
            )
        raise AssertionError(f"FakeLLM got an unexpected schema: {schema}")

    def _extract(self, content):
        results = []
        for review_id, text in REVIEW_PATTERN.findall(content):
            aspects = []
            for sentence in split_sentences(text):
                for keyword, aspect in KEYWORDS.items():
                    if keyword in sentence.lower():
                        aspects.append(
                            AspectOpinion(aspect=aspect, sentiment=sentiment_of(sentence), evidence=sentence)
                        )
                        break
            results.append(
                ReviewExtraction(review_id=review_id, overall_sentiment=sentiment_of(text), aspects=aspects)
            )
        return ExtractionBatch(reviews=results)

    def _summarize(self, content):
        strengths = []
        complaints = []
        for review_id, text in REVIEW_PATTERN.findall(content):
            first_sentence = split_sentences(text)[0]
            claim = DraftClaim(text=first_sentence, review_ids=[review_id])
            if sentiment_of(text) == "positive" and len(strengths) == 0:
                strengths.append(claim)
            elif sentiment_of(text) == "negative" and len(complaints) == 0:
                complaints.append(claim)
        # One claim with a made-up citation, to exercise the citation check.
        complaints.append(DraftClaim(text="It explodes.", review_ids=["R9999"]))
        return SummaryDraft(strengths=strengths, complaints=complaints)

    def _judge(self, content):
        claim_count = len(re.findall(r"^\d+\. ", content, flags=re.MULTILINE))
        verdicts = []
        for number in range(1, claim_count + 1):
            verdicts.append(JudgeVerdict(claim_number=number, supported=True, reason="Stated directly."))
        return JudgeResult(verdicts=verdicts)
