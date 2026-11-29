"""Evaluate components 3 and 5: summaries and recommendations.

Summaries are compared in three conditions on the same products:
* plain:      the LLM summarizes a random sample of reviews for the whole
              product (no retrieval, no verification)
* rag:        TrueStar's per-aspect retrieval + summary, before verification
* rag_verify: the same claims after verification (removed claims dropped)

Recommendations are compared in two conditions:
* counts_only: the LLM sees only aspect statistics
* grounded:    the LLM also sees verified claims (TrueStar's approach)

Step 1 (prepare) generates everything and writes rating sheets:

    python -m evaluation.eval_generation prepare --products 20

  evaluation/labels/summary_ratings.csv          fill: supported (0/1), relevance (1-5)
  evaluation/labels/recommendation_ratings.csv   fill: grounded (1-5), actionable (1-5)

Rate blind if possible: hide the `condition` column while rating.
Aspect coverage (share of each product's top-5 aspects that the summaries
mention) is computed automatically and saved to results/coverage.csv.

Step 2 (score) averages the ratings per condition:

    python -m evaluation.eval_generation score
"""

import argparse
import json

import pandas as pd

from evaluation.common import LABELS_DIR, save_results
from truestar.config import load_settings
from truestar.encoders import NLIModel, TextEncoder
from truestar.llm import create_llm
from truestar.pipeline import build_index
from truestar.recommend import recommend
from truestar.schemas import AspectStats, Recommendations, SummaryDraft
from truestar.storage import load_bundle, load_catalog
from truestar.summarize import retrieve_evidence, write_summary
from truestar.verify import verify_summary

SUMMARY_SHEET = LABELS_DIR / "summary_ratings.csv"
RECOMMENDATION_SHEET = LABELS_DIR / "recommendation_ratings.csv"
TOP_ASPECTS_FOR_COVERAGE = 5
PLAIN_SAMPLE_SIZE = 30


def cited_text(review_ids: list[str], evidence: dict[str, str]) -> str:
    parts = []
    for review_id in review_ids:
        parts.append(f"[{review_id}] {evidence.get(review_id, '(not in evidence)')}")
    return "\n\n".join(parts)


def summary_row(condition: str, product_id: str, aspect: str, text: str, review_ids: list[str], evidence: dict) -> dict:
    return {
        "condition": condition,
        "product_id": product_id,
        "aspect": aspect,
        "claim": text,
        "review_ids": json.dumps(review_ids),
        "cited_reviews": cited_text(review_ids, evidence),
        "supported": "",
        "relevance": "",
    }


def draft_claims(draft: SummaryDraft) -> list:
    return list(draft.strengths) + list(draft.complaints)


def mentions_aspect(claims_text: str, aspect: AspectStats) -> bool:
    """True when the aspect name or any phrase grouped into it appears in the claims."""
    lowered = claims_text.lower()
    phrases = [aspect.name] + aspect.phrases
    for phrase in phrases:
        if phrase.lower() in lowered:
            return True
    return False


def coverage(claim_texts: list[str], top_aspects: list[AspectStats]) -> float:
    all_text = " ".join(claim_texts)
    covered = 0
    for aspect in top_aspects:
        if mentions_aspect(all_text, aspect):
            covered += 1
    return covered / max(len(top_aspects), 1)


def recommendation_rows(condition: str, product_id: str, recommendations: Recommendations) -> list[dict]:
    rows = []
    for tip in recommendations.buyer_tips:
        rows.append({"condition": condition, "product_id": product_id, "type": "buyer tip",
                     "text": tip.tip, "grounded": "", "actionable": ""})
    for action in recommendations.team_actions:
        text = f"[{action.priority}] {action.action} ({action.rationale})"
        rows.append({"condition": condition, "product_id": product_id, "type": "team action",
                     "text": text, "grounded": "", "actionable": ""})
    return rows


def prepare(product_count: int, seed: int) -> None:
    if SUMMARY_SHEET.exists() or RECOMMENDATION_SHEET.exists():
        raise SystemExit("Rating sheets already exist; delete them first to avoid losing ratings.")
    settings = load_settings()
    llm = create_llm(settings)
    encoder = TextEncoder(settings.embedding_model)
    nli = NLIModel(settings.nli_model)

    catalog = load_catalog()[:product_count]
    if len(catalog) == 0:
        raise SystemExit("No precomputed products found. Run scripts/precompute.py first.")

    summary_rows = []
    rec_rows = []
    coverage_rows = []
    for number, entry in enumerate(catalog, start=1):
        product_id = entry["product_id"]
        print(f"[{number}/{len(catalog)}] {product_id}")
        bundle = load_bundle(product_id)
        analysis = bundle.analysis
        index = build_index(bundle.chunks, bundle.chunk_embeddings(), bundle.reviews)
        top_aspects = analysis.aspects[:TOP_ASPECTS_FOR_COVERAGE]
        has_ratings = bool(bundle.reviews["rating"].notna().any())

        # Condition "plain": one product-level summary from a random sample.
        sample = bundle.reviews.sample(n=min(PLAIN_SAMPLE_SIZE, len(bundle.reviews)), random_state=seed)
        plain_evidence = {}
        for review in sample.itertuples(index=False):
            plain_evidence[review.review_id] = review.text
        plain_draft = write_summary(llm, "the product overall", plain_evidence)
        plain_texts = []
        for claim in draft_claims(plain_draft):
            plain_texts.append(claim.text)
            summary_rows.append(summary_row("plain", product_id, "overall", claim.text, claim.review_ids, plain_evidence))

        # Conditions "rag" and "rag_verify": fresh per-aspect summaries.
        rag_texts = []
        verified_texts = []
        verified_summaries = []
        for aspect in top_aspects:
            evidence = retrieve_evidence(aspect.name, index, encoder, settings.retrieval_k, has_ratings)
            draft = write_summary(llm, aspect.name, evidence)
            for claim in draft_claims(draft):
                rag_texts.append(claim.text)
                summary_rows.append(summary_row("rag", product_id, aspect.name, claim.text, claim.review_ids, evidence))
            verified = verify_summary(aspect.name, draft, evidence, llm=llm, nli=nli,
                                      mode=settings.verification_mode,
                                      nli_threshold=settings.nli_entailment_threshold)
            verified_summaries.append(verified)
            for claim in verified.claims:
                if claim.status == "removed":
                    continue
                verified_texts.append(claim.text)
                summary_rows.append(summary_row("rag_verify", product_id, aspect.name, claim.text, claim.review_ids, evidence))

        coverage_rows.append({
            "product_id": product_id,
            "plain": coverage(plain_texts, top_aspects),
            "rag": coverage(rag_texts, top_aspects),
            "rag_verify": coverage(verified_texts, top_aspects),
        })

        # Recommendations: counts only vs. grounded in verified claims.
        counts_only = recommend(llm, analysis.aspects[:10], verified_summaries, use_claims=False)
        grounded = recommend(llm, analysis.aspects[:10], verified_summaries, use_claims=True)
        rec_rows.extend(recommendation_rows("counts_only", product_id, counts_only))
        rec_rows.extend(recommendation_rows("grounded", product_id, grounded))

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    # Shuffle so the rater does not see conditions in blocks.
    pd.DataFrame(summary_rows).sample(frac=1, random_state=seed).to_csv(SUMMARY_SHEET, index=False)
    pd.DataFrame(rec_rows).sample(frac=1, random_state=seed).to_csv(RECOMMENDATION_SHEET, index=False)

    coverage_table = pd.DataFrame(coverage_rows)
    means = {"product_id": "MEAN"}
    for condition in ["plain", "rag", "rag_verify"]:
        means[condition] = round(coverage_table[condition].mean(), 3)
    coverage_table = pd.concat([coverage_table, pd.DataFrame([means])], ignore_index=True)
    save_results(coverage_table, "coverage")
    print(f"Wrote {SUMMARY_SHEET} and {RECOMMENDATION_SHEET}. Fill in the rating columns, then run `score`.")


def mean_of(column: pd.Series) -> float:
    numbers = pd.to_numeric(column, errors="coerce").dropna()
    if len(numbers) == 0:
        return float("nan")
    return round(float(numbers.mean()), 3)


def score() -> None:
    summaries = pd.read_csv(SUMMARY_SHEET)
    rows = []
    for condition, group in summaries.groupby("condition"):
        rows.append({
            "condition": condition,
            "claims": len(group),
            "supported_share": mean_of(group["supported"]),
            "mean_relevance": mean_of(group["relevance"]),
        })
    save_results(pd.DataFrame(rows), "summaries")

    recommendations = pd.read_csv(RECOMMENDATION_SHEET)
    rows = []
    for condition, group in recommendations.groupby("condition"):
        rows.append({
            "condition": condition,
            "items": len(group),
            "mean_grounded": mean_of(group["grounded"]),
            "mean_actionable": mean_of(group["actionable"]),
        })
    save_results(pd.DataFrame(rows), "recommendations")


def main() -> None:
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subcommands.add_parser("prepare")
    prepare_parser.add_argument("--products", type=int, default=20)
    prepare_parser.add_argument("--seed", type=int, default=21)
    subcommands.add_parser("score")
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args.products, args.seed)
    else:
        score()


if __name__ == "__main__":
    main()
