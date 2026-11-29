"""Evaluate component 1: overall sentiment and aspect extraction.

Compares, on the hand-labeled reviews:
* sentiment: LLM (zero-shot / few-shot, per provider) vs. star rule, VADER, RoBERTa
* aspects:   precision / recall / F1 of extracted aspects, and accuracy of each
             matched aspect's sentiment

A predicted aspect matches a gold aspect when their names have cosine
similarity >= --match-threshold (so "battery" matches "battery life").
Each gold aspect can be matched at most once.

    python -m evaluation.eval_extraction --providers anthropic ollama
"""

import argparse
from dataclasses import replace

import pandas as pd

from evaluation.baselines import RobertaBaseline, VaderBaseline, star_rule
from evaluation.common import LABELS_DIR, parse_gold_aspects, precision_recall_f1, save_results, sentiment_scores
from truestar.config import load_settings
from truestar.encoders import TextEncoder
from truestar.extraction import extract_aspects
from truestar.llm import create_llm


def load_labels() -> pd.DataFrame:
    labels = pd.read_csv(LABELS_DIR / "review_labels.csv")
    labels["gold_sentiment"] = labels["gold_sentiment"].astype("string").str.strip().str.lower()
    labeled = labels[labels["gold_sentiment"].isin(["positive", "neutral", "negative"])].copy()
    if len(labeled) == 0:
        raise SystemExit("No labeled rows yet. Fill gold_sentiment in evaluation/labels/review_labels.csv.")
    # Review IDs repeat across products, so build a unique ID for the LLM.
    labeled["review_id"] = labeled["product_id"] + "-" + labeled["review_id"]
    return labeled.reset_index(drop=True)


def match_aspects(
    predicted: list[tuple[str, str]], gold: list[tuple[str, str]], encoder: TextEncoder, threshold: float
) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by name similarity. Returns (predicted_index, gold_index) pairs."""
    if len(predicted) == 0 or len(gold) == 0:
        return []
    predicted_vectors = encoder.encode([name for name, _ in predicted])
    gold_vectors = encoder.encode([name for name, _ in gold])
    similarity = predicted_vectors @ gold_vectors.T

    candidates = []
    for predicted_index in range(len(predicted)):
        for gold_index in range(len(gold)):
            score = float(similarity[predicted_index, gold_index])
            if score >= threshold:
                candidates.append((score, predicted_index, gold_index))
    candidates.sort(reverse=True)

    used_predicted = set()
    used_gold = set()
    matches = []
    for _, predicted_index, gold_index in candidates:
        if predicted_index in used_predicted or gold_index in used_gold:
            continue
        used_predicted.add(predicted_index)
        used_gold.add(gold_index)
        matches.append((predicted_index, gold_index))
    return matches


def score_aspects(labels: pd.DataFrame, opinions: pd.DataFrame, encoder: TextEncoder, threshold: float) -> dict:
    true_positives = 0
    predicted_total = 0
    gold_total = 0
    sentiment_correct = 0

    for row in labels.itertuples(index=False):
        gold = parse_gold_aspects(row.gold_aspects)
        review_opinions = opinions[opinions["review_id"] == row.review_id]
        predicted = []
        seen_names = set()
        for opinion in review_opinions.itertuples(index=False):
            if opinion.aspect_phrase not in seen_names:
                seen_names.add(opinion.aspect_phrase)
                predicted.append((opinion.aspect_phrase, opinion.sentiment))

        matches = match_aspects(predicted, gold, encoder, threshold)
        true_positives += len(matches)
        predicted_total += len(predicted)
        gold_total += len(gold)
        for predicted_index, gold_index in matches:
            if predicted[predicted_index][1] == gold[gold_index][1]:
                sentiment_correct += 1

    counts = precision_recall_f1(true_positives, predicted_total, gold_total)
    sentiment_accuracy = 0.0
    if true_positives > 0:
        sentiment_accuracy = round(sentiment_correct / true_positives, 3)
    return {
        "aspect_precision": counts["precision"],
        "aspect_recall": counts["recall"],
        "aspect_f1": counts["f1"],
        "aspect_sentiment_accuracy": sentiment_accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", nargs="+", default=["anthropic"], choices=["anthropic", "ollama"])
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--match-threshold", type=float, default=0.7)
    args = parser.parse_args()

    settings = load_settings()
    labels = load_labels()
    encoder = TextEncoder(settings.embedding_model)
    gold_sentiment = labels["gold_sentiment"].tolist()
    has_aspect_labels = labels["gold_aspects"].notna().any()
    rows = []

    if not args.skip_baselines:
        star_predictions = []
        for rating in labels["rating"]:
            star_predictions.append(star_rule(rating))
        rows.append({"method": "star rating rule", **sentiment_scores(gold_sentiment, star_predictions)})
        texts = labels["text"].tolist()
        rows.append({"method": "VADER", **sentiment_scores(gold_sentiment, VaderBaseline().predict(texts))})
        rows.append({"method": "RoBERTa", **sentiment_scores(gold_sentiment, RobertaBaseline().predict(texts))})

    for provider in args.providers:
        llm = create_llm(replace(settings, llm_provider=provider), provider)
        for few_shot in [False, True]:
            shot_name = "few-shot" if few_shot else "zero-shot"
            print(f"Running {llm.name} {shot_name}...")
            sentiments, opinions, report = extract_aspects(
                llm, labels[["review_id", "text"]], batch_size=settings.extraction_batch_size,
                few_shot=few_shot, max_workers=settings.llm_max_workers,
            )
            merged = labels.merge(sentiments, on="review_id", how="left")
            # A review the LLM failed on counts as wrong (predicted "missing").
            predicted = merged["overall_sentiment"].fillna("missing").tolist()
            row = {"method": f"{llm.name} {shot_name}", **sentiment_scores(gold_sentiment, predicted)}
            if has_aspect_labels:
                row.update(score_aspects(labels, opinions, encoder, args.match_threshold))
            row["failed_reviews"] = report.reviews_failed
            row["quotes_dropped"] = report.aspects_dropped_bad_quote
            rows.append(row)

    save_results(pd.DataFrame(rows), "extraction")


if __name__ == "__main__":
    main()
