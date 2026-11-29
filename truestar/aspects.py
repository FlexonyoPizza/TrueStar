"""Component 2 (part 1): normalize aspect phrases into canonical aspects.

Different reviewers name the same aspect differently ("battery life",
"battery", "charge lasts"). We embed every distinct phrase and group phrases
whose embeddings are close (agglomerative clustering on cosine distance).
Each cluster becomes one canonical aspect, named after its most frequent phrase.

Embeddings put "battery is great" and "battery is terrible" close together, so
clustering is done on aspect *names* only; sentiment always comes from the
extraction step (component 1).
"""

from collections import Counter

import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from truestar.encoders import TextEncoder
from truestar.schemas import AspectStats, RepresentativeReview


def cluster_phrases(
    phrases: list[str], encoder: TextEncoder, similarity_threshold: float
) -> list[int]:
    """Return a cluster label for each phrase."""
    if len(phrases) == 1:
        return [0]
    embeddings = encoder.encode(phrases)
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=1.0 - similarity_threshold,
    )
    labels = clustering.fit_predict(embeddings)
    return [int(label) for label in labels]


def choose_canonical_name(phrases_in_cluster: list[str], phrase_counts: Counter) -> str:
    """Most frequent phrase wins; ties go to the shorter phrase."""
    best = phrases_in_cluster[0]
    for phrase in phrases_in_cluster[1:]:
        if phrase_counts[phrase] > phrase_counts[best]:
            best = phrase
        elif phrase_counts[phrase] == phrase_counts[best] and len(phrase) < len(best):
            best = phrase
    return best


def normalize_aspects(
    opinions: pd.DataFrame, encoder: TextEncoder, similarity_threshold: float
) -> pd.DataFrame:
    """Add an `aspect` column holding the canonical aspect for each opinion."""
    normalized = opinions.copy()
    if len(normalized) == 0:
        normalized["aspect"] = pd.Series(dtype="string")
        return normalized

    phrase_counts = Counter(normalized["aspect_phrase"])
    phrases = sorted(phrase_counts.keys())
    labels = cluster_phrases(phrases, encoder, similarity_threshold)

    phrases_by_label: dict[int, list[str]] = {}
    for phrase, label in zip(phrases, labels):
        phrases_by_label.setdefault(label, []).append(phrase)

    canonical_by_phrase = {}
    for cluster_phrases_list in phrases_by_label.values():
        canonical = choose_canonical_name(cluster_phrases_list, phrase_counts)
        for phrase in cluster_phrases_list:
            canonical_by_phrase[phrase] = canonical

    normalized["aspect"] = normalized["aspect_phrase"].map(canonical_by_phrase)
    return normalized


def pick_representative_reviews(
    aspect_opinions: pd.DataFrame, encoder: TextEncoder, per_sentiment: int = 2
) -> list[RepresentativeReview]:
    """Pick the opinions closest to the aspect's centroid, for each sentiment.

    The centroid is the mean embedding of all evidence quotes for the aspect,
    so the chosen reviews are the most typical way people talk about it.
    """
    # One opinion per review, so a single long review cannot fill every slot.
    unique_opinions = aspect_opinions.drop_duplicates(subset="review_id").reset_index(drop=True)
    evidence_texts = unique_opinions["evidence"].tolist()
    embeddings = encoder.encode(evidence_texts)
    centroid = embeddings.mean(axis=0)
    similarities = embeddings @ centroid

    unique_opinions = unique_opinions.assign(similarity=similarities)
    chosen = []
    for sentiment in ["positive", "negative"]:
        same_sentiment = unique_opinions[unique_opinions["sentiment"] == sentiment]
        closest = same_sentiment.sort_values("similarity", ascending=False).head(per_sentiment)
        for row in closest.itertuples(index=False):
            chosen.append(
                RepresentativeReview(
                    review_id=row.review_id, sentiment=row.sentiment, evidence=row.evidence
                )
            )
    return chosen


def compute_aspect_stats(
    opinions: pd.DataFrame, encoder: TextEncoder, top_n: int | None = None
) -> list[AspectStats]:
    """Count mentions and sentiment per canonical aspect, most mentioned first.

    A review that mentions an aspect twice counts once, using its first opinion.
    """
    if len(opinions) == 0:
        return []

    one_per_review = opinions.drop_duplicates(subset=["review_id", "aspect"], keep="first")
    mention_counts = one_per_review["aspect"].value_counts()

    stats = []
    for aspect, mentions in mention_counts.items():
        if top_n is not None and len(stats) >= top_n:
            break
        rows = one_per_review[one_per_review["aspect"] == aspect]
        sentiment_counts = rows["sentiment"].value_counts()
        phrases = sorted(opinions[opinions["aspect"] == aspect]["aspect_phrase"].unique())
        stats.append(
            AspectStats(
                name=str(aspect),
                mentions=int(mentions),
                positive=int(sentiment_counts.get("positive", 0)),
                neutral=int(sentiment_counts.get("neutral", 0)),
                negative=int(sentiment_counts.get("negative", 0)),
                phrases=[str(phrase) for phrase in phrases],
                representative_reviews=pick_representative_reviews(rows, encoder),
            )
        )
    return stats
