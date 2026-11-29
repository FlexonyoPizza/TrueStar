"""Helpers shared by the evaluation scripts."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVAL_DIR = PROJECT_ROOT / "evaluation"
LABELS_DIR = EVAL_DIR / "labels"
RESULTS_DIR = EVAL_DIR / "results"
SUBSET_FILE = PROJECT_ROOT / "data" / "raw" / "reviews_subset.parquet"
SENTIMENT_LABELS = ["positive", "neutral", "negative"]


def sentiment_scores(gold: list[str], predicted: list[str]) -> dict[str, float]:
    return {
        "accuracy": round(accuracy_score(gold, predicted), 3),
        "macro_f1": round(f1_score(gold, predicted, labels=SENTIMENT_LABELS, average="macro", zero_division=0), 3),
    }


def precision_recall_f1(true_positives: int, predicted_total: int, gold_total: int) -> dict[str, float]:
    precision = true_positives / predicted_total if predicted_total else 0.0
    recall = true_positives / gold_total if gold_total else 0.0
    f1 = 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def save_results(table: pd.DataFrame, name: str) -> Path:
    """Write results as CSV and as a Markdown table (handy for the report)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"{name}.csv"
    table.to_csv(csv_path, index=False)
    (RESULTS_DIR / f"{name}.md").write_text(table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))
    print(f"\nSaved {csv_path} (and .md)")
    return csv_path


def parse_gold_aspects(cell) -> list[tuple[str, str]]:
    """'battery life:negative; screen:positive' -> [('battery life', 'negative'), ...]"""
    if cell is None or pd.isna(cell) or str(cell).strip() == "":
        return []
    pairs = []
    for part in str(cell).split(";"):
        if ":" not in part:
            continue
        aspect, sentiment = part.rsplit(":", 1)
        pairs.append((aspect.strip().lower(), sentiment.strip().lower()))
    return pairs
