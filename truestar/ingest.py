"""Stage 1: load reviews from an uploaded CSV.

(Preloaded products are built offline by `scripts/build_dataset.py` and
`scripts/precompute.py`, and loaded with `truestar.storage`.)

The CSV needs a text column. Rating and date columns are optional. Common
column names are recognized, case-insensitively.
"""

import pandas as pd

TEXT_COLUMN_NAMES = ["text", "review", "review_text", "body", "content", "comment"]
RATING_COLUMN_NAMES = ["rating", "stars", "star_rating", "score"]
DATE_COLUMN_NAMES = ["date", "review_date", "timestamp", "created_at"]


class CSVFormatError(ValueError):
    """The uploaded file cannot be used as a review table."""


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    lowercase_to_original = {}
    for column in columns:
        lowercase_to_original[column.strip().lower()] = column
    for candidate in candidates:
        if candidate in lowercase_to_original:
            return lowercase_to_original[candidate]
    return None


def parse_reviews_csv(raw: pd.DataFrame) -> pd.DataFrame:
    """Map an uploaded table to TrueStar's review format.

    Returns columns: review_id, text, rating (float or NaN), date (string or "").
    Any other columns, including reviewer names or IDs, are dropped so no
    personal information goes further down the pipeline.
    """
    columns = list(raw.columns)
    text_column = _find_column(columns, TEXT_COLUMN_NAMES)
    if text_column is None:
        expected = ", ".join(TEXT_COLUMN_NAMES)
        raise CSVFormatError(f"No review text column found. Name one of: {expected}.")

    reviews = pd.DataFrame()
    reviews["text"] = raw[text_column].astype("string").fillna("")

    rating_column = _find_column(columns, RATING_COLUMN_NAMES)
    if rating_column is None:
        reviews["rating"] = float("nan")
    else:
        ratings = pd.to_numeric(raw[rating_column], errors="coerce")
        # Ratings outside 1-5 are treated as missing.
        ratings = ratings.where((ratings >= 1) & (ratings <= 5))
        reviews["rating"] = ratings

    date_column = _find_column(columns, DATE_COLUMN_NAMES)
    if date_column is None:
        reviews["date"] = ""
    else:
        reviews["date"] = raw[date_column].astype("string").fillna("")

    reviews.insert(0, "review_id", make_review_ids(len(reviews)))
    return reviews


def make_review_ids(count: int) -> list[str]:
    """Short, stable IDs (R0001, R0002, ...) that the LLM can cite."""
    width = max(4, len(str(count)))
    ids = []
    for number in range(1, count + 1):
        ids.append(f"R{number:0{width}d}")
    return ids


def limit_reviews(reviews: pd.DataFrame, max_reviews: int, seed: int = 42) -> pd.DataFrame:
    """Keep a random sample of at most `max_reviews` reviews, to bound LLM cost."""
    if len(reviews) <= max_reviews:
        return reviews
    sample = reviews.sample(n=max_reviews, random_state=seed)
    return sample.sort_index().reset_index(drop=True)
