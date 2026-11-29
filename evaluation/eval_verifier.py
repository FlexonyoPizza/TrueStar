"""Evaluate component 4: does the verifier catch unsupported claims?

Two steps:

1. prepare: collect claims from the precomputed products and add about 50
   seeded false claims. Each false claim is a real claim rewritten by the LLM
   to contradict or go beyond its cited reviews, keeping the same citations.

       python -m evaluation.eval_verifier prepare --false-claims 50

   This writes evaluation/labels/verifier_claims.csv. Seeded false claims are
   pre-labeled gold_supported = 0. Check the original claims by hand and set
   gold_supported to 1 (supported) or 0 (not supported); also skim the seeded
   claims and fix any that came out true by accident.

2. score: run the NLI model alone, the LLM judge alone, and both, and report
   how many unsupported claims each catches (recall) and how many of its flags
   are correct (precision). A claim is "flagged" when it is not verified.

       python -m evaluation.eval_verifier score
"""

import argparse
import json
import random

import pandas as pd
from pydantic import BaseModel

from evaluation.common import LABELS_DIR, precision_recall_f1, save_results
from truestar.config import load_settings
from truestar.encoders import NLIModel
from truestar.llm import create_llm, generate_structured
from truestar.schemas import DraftClaim, SummaryDraft
from truestar.storage import load_bundle, load_catalog
from truestar.verify import verify_summary

CLAIMS_FILE = LABELS_DIR / "verifier_claims.csv"

FALSIFY_SYSTEM = """You create test cases for a fact-checking system.
Rewrite the given product-review claim so that it is NOT supported by the
reviews it cites. Either reverse its meaning, exaggerate it, or add a specific
detail (a number, a feature, a time period) that the original does not state.
Keep it one fluent sentence in the same style."""


class FalseClaim(BaseModel):
    text: str


def collect_claims() -> list[dict]:
    rows = []
    for entry in load_catalog():
        bundle = load_bundle(entry["product_id"])
        for summary in bundle.analysis.summaries:
            for claim in summary.claims:
                if len(claim.review_ids) == 0:
                    continue
                rows.append(
                    {
                        "product_id": entry["product_id"],
                        "aspect": summary.aspect,
                        "kind": claim.kind,
                        "text": claim.text,
                        "review_ids": json.dumps(claim.review_ids),
                        "seeded_false": 0,
                        "gold_supported": "",
                    }
                )
    return rows


def prepare(false_claim_count: int, seed: int) -> None:
    if CLAIMS_FILE.exists():
        raise SystemExit(f"{CLAIMS_FILE} already exists; delete it first to avoid losing labels.")
    settings = load_settings()
    llm = create_llm(settings)
    originals = collect_claims()
    if len(originals) == 0:
        raise SystemExit("No precomputed products found. Run scripts/precompute.py first.")

    random.seed(seed)
    to_falsify = random.sample(originals, min(false_claim_count, len(originals)))
    seeded = []
    for original in to_falsify:
        messages = [{"role": "user", "content": f"Claim: {original['text']}"}]
        rewritten = generate_structured(llm, FALSIFY_SYSTEM, messages, FalseClaim, max_tokens=1000)
        false_row = dict(original)
        false_row["text"] = rewritten.text
        false_row["seeded_false"] = 1
        false_row["gold_supported"] = 0
        seeded.append(false_row)

    sheet = pd.DataFrame(originals + seeded)
    sheet.insert(0, "claim_id", range(1, len(sheet) + 1))
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(CLAIMS_FILE, index=False)
    print(f"Wrote {len(originals)} original and {len(seeded)} seeded false claims to {CLAIMS_FILE}.")


def run_verifier(claims: pd.DataFrame, mode: str, nli, llm, threshold: float) -> list[bool]:
    """Return, for each claim, True if the verifier flags it (status is not 'verified')."""
    evidence_cache = {}
    flags = []
    for row in claims.itertuples(index=False):
        key = (row.product_id, row.aspect)
        if key not in evidence_cache:
            bundle = load_bundle(row.product_id)
            for summary in bundle.analysis.summaries:
                evidence_cache[(row.product_id, summary.aspect)] = summary.evidence
        evidence = evidence_cache[key]
        draft_claim = DraftClaim(text=row.text, review_ids=json.loads(row.review_ids))
        draft = SummaryDraft(strengths=[draft_claim], complaints=[])
        result = verify_summary(row.aspect, draft, evidence, llm=llm, nli=nli, mode=mode, nli_threshold=threshold)
        flags.append(result.claims[0].status != "verified")
    return flags


def score() -> None:
    claims = pd.read_csv(CLAIMS_FILE)
    claims["gold_supported"] = pd.to_numeric(claims["gold_supported"], errors="coerce")
    labeled = claims[claims["gold_supported"].isin([0, 1])].reset_index(drop=True)
    print(f"Scoring {len(labeled)} labeled claims ({int((labeled['gold_supported'] == 0).sum())} unsupported).")

    settings = load_settings()
    nli = NLIModel(settings.nli_model)
    llm = create_llm(settings)
    gold_unsupported = (labeled["gold_supported"] == 0).tolist()

    rows = []
    for mode, name in [("nli", "NLI model only"), ("llm", "LLM judge only"), ("both", "NLI + LLM judge")]:
        flags = run_verifier(labeled, mode, nli, llm, settings.nli_entailment_threshold)
        caught = 0
        for flagged, unsupported in zip(flags, gold_unsupported):
            if flagged and unsupported:
                caught += 1
        scores = precision_recall_f1(caught, sum(flags), sum(gold_unsupported))
        seeded_caught = 0
        seeded_total = 0
        for flagged, seeded in zip(flags, labeled["seeded_false"]):
            if seeded == 1:
                seeded_total += 1
                if flagged:
                    seeded_caught += 1
        rows.append(
            {
                "verifier": name,
                "flag_precision": scores["precision"],
                "unsupported_recall": scores["recall"],
                "f1": scores["f1"],
                "seeded_false_caught": f"{seeded_caught}/{seeded_total}",
            }
        )
    save_results(pd.DataFrame(rows), "verifier")


def main() -> None:
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subcommands.add_parser("prepare")
    prepare_parser.add_argument("--false-claims", type=int, default=50)
    prepare_parser.add_argument("--seed", type=int, default=13)
    subcommands.add_parser("score")
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args.false_claims, args.seed)
    else:
        score()


if __name__ == "__main__":
    main()
