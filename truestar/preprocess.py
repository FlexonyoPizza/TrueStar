"""Stage 2: clean reviews, count tokens and split long reviews into chunks.

Input is a DataFrame with at least `review_id` and `text` (and optionally
`rating` and `date`). Steps:

1. Drop empty reviews.
2. Drop duplicate reviews (same text after normalizing case and whitespace).
3. Drop non-English reviews (language detection skips very short texts,
   because detectors are unreliable on a few words).
4. Count subword tokens with the encoder's tokenizer and split reviews that
   are longer than the encoder's context window into sentence-aligned chunks.
"""

import re

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

from truestar.encoders import TextEncoder
from truestar.schemas import PreprocessReport

# Make language detection deterministic (it is randomized by default).
DetectorFactory.seed = 0

MIN_CHARS_FOR_LANGUAGE_CHECK = 40
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def normalize_for_matching(text: str) -> str:
    """Lowercase and collapse whitespace, used for duplicate and quote checks."""
    collapsed = re.sub(r"\s+", " ", text)
    return collapsed.strip().lower()


def is_english(text: str) -> bool:
    if len(text) < MIN_CHARS_FOR_LANGUAGE_CHECK:
        return True  # too short to judge reliably; keep it
    try:
        return detect(text) == "en"
    except LangDetectException:
        return True


def clean_reviews(reviews: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessReport]:
    """Remove empty, duplicate and non-English reviews."""
    report = PreprocessReport(input_reviews=len(reviews))
    cleaned = reviews.copy()
    cleaned["text"] = cleaned["text"].fillna("").astype(str).str.strip()

    # HTML line breaks are common in Amazon review text.
    cleaned["text"] = cleaned["text"].str.replace(r"<br\s*/?>", " ", regex=True)

    is_empty = cleaned["text"] == ""
    report.empty_removed = int(is_empty.sum())
    cleaned = cleaned[~is_empty]

    normalized = cleaned["text"].apply(normalize_for_matching)
    is_duplicate = normalized.duplicated(keep="first")
    report.duplicates_removed = int(is_duplicate.sum())
    cleaned = cleaned[~is_duplicate]

    english_mask = cleaned["text"].apply(is_english)
    report.non_english_removed = int((~english_mask).sum())
    cleaned = cleaned[english_mask]

    cleaned = cleaned.reset_index(drop=True)
    report.kept_reviews = len(cleaned)
    return cleaned, report


def split_sentences(text: str) -> list[str]:
    sentences = []
    for sentence in SENTENCE_BOUNDARY.split(text):
        sentence = sentence.strip()
        if sentence != "":
            sentences.append(sentence)
    return sentences


def split_long_sentence(sentence: str, encoder: TextEncoder, max_tokens: int) -> list[str]:
    """Split one over-long sentence on word boundaries."""
    pieces = []
    current_words: list[str] = []
    for word in sentence.split():
        candidate = " ".join(current_words + [word])
        if current_words and encoder.count_tokens(candidate) > max_tokens:
            pieces.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)
    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def split_into_chunks(text: str, encoder: TextEncoder, max_tokens: int) -> list[str]:
    """Split text into chunks of at most `max_tokens` tokens, keeping sentences whole."""
    if encoder.count_tokens(text) <= max_tokens:
        return [text]

    chunks = []
    current = ""
    for sentence in split_sentences(text):
        if encoder.count_tokens(sentence) > max_tokens:
            # Flush what we have, then cut the long sentence by words.
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_long_sentence(sentence, encoder, max_tokens))
            continue

        candidate = sentence if current == "" else current + " " + sentence
        if encoder.count_tokens(candidate) <= max_tokens:
            current = candidate
        else:
            chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)
    return chunks


def build_chunks(
    reviews: pd.DataFrame, encoder: TextEncoder, report: PreprocessReport
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count tokens per review and split long reviews into chunks.

    Returns (reviews with a `token_count` column, chunks DataFrame with
    columns chunk_id, review_id, text).
    """
    # Leave room for the [CLS] and [SEP] special tokens.
    max_tokens = encoder.max_tokens - 2

    token_counts = []
    chunk_rows = []
    for review in reviews.itertuples(index=False):
        token_counts.append(encoder.count_tokens(review.text))
        pieces = split_into_chunks(review.text, encoder, max_tokens)
        if len(pieces) > 1:
            report.reviews_split += 1
        for piece_number, piece in enumerate(pieces, start=1):
            chunk_rows.append(
                {
                    "chunk_id": f"{review.review_id}#{piece_number}",
                    "review_id": review.review_id,
                    "text": piece,
                }
            )

    reviews_with_tokens = reviews.copy()
    reviews_with_tokens["token_count"] = token_counts
    report.total_tokens = int(sum(token_counts))
    report.total_chunks = len(chunk_rows)

    chunks = pd.DataFrame(chunk_rows, columns=["chunk_id", "review_id", "text"])
    return reviews_with_tokens, chunks
