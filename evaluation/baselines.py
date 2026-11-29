"""Sentiment baselines that TrueStar's LLM extraction is compared against."""

import pandas as pd


def star_rule(rating: float) -> str:
    """4-5 stars positive, 3 neutral, 1-2 negative."""
    if pd.isna(rating):
        return "neutral"
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return "neutral"


class VaderBaseline:
    """Lexicon-based sentiment (VADER), using its standard ±0.05 compound thresholds."""

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self._analyzer = SentimentIntensityAnalyzer()

    def predict(self, texts: list[str]) -> list[str]:
        labels = []
        for text in texts:
            compound = self._analyzer.polarity_scores(text)["compound"]
            if compound >= 0.05:
                labels.append("positive")
            elif compound <= -0.05:
                labels.append("negative")
            else:
                labels.append("neutral")
        return labels


class RobertaBaseline:
    """Pre-trained RoBERTa sentiment classifier from Hugging Face."""

    MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    def __init__(self):
        from transformers import pipeline

        self._classifier = pipeline("sentiment-analysis", model=self.MODEL_NAME, truncation=True, device="cpu")

    def predict(self, texts: list[str]) -> list[str]:
        outputs = self._classifier(texts, batch_size=16)
        labels = []
        for output in outputs:
            labels.append(output["label"].lower())
        return labels
