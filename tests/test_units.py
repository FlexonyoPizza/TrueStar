"""Fast unit tests that need no models and no network."""

import pandas as pd
import pytest

from truestar.extraction import make_batches, quote_appears_in
from truestar.ingest import CSVFormatError, limit_reviews, make_review_ids, parse_reviews_csv
from truestar.preprocess import clean_reviews, split_sentences
from truestar.recommend import keep_allowed_ids
from truestar.schemas import DraftClaim
from truestar.verify import decide_status, keep_known_citations


def test_parse_csv_finds_columns_case_insensitively_and_drops_others():
    raw = pd.DataFrame(
        {
            "Review": ["Great sound", "Battery is bad"],
            "Stars": [5, 9],
            "Reviewer": ["alice", "bob"],
        }
    )
    reviews = parse_reviews_csv(raw)
    assert list(reviews.columns) == ["review_id", "text", "rating", "date"]
    assert reviews["review_id"].tolist() == ["R0001", "R0002"]
    assert reviews["rating"].iloc[0] == 5
    assert pd.isna(reviews["rating"].iloc[1])  # 9 stars is out of range


def test_parse_csv_without_text_column_fails():
    with pytest.raises(CSVFormatError):
        parse_reviews_csv(pd.DataFrame({"stars": [5]}))


def test_review_ids_grow_with_count():
    assert make_review_ids(3) == ["R0001", "R0002", "R0003"]
    assert make_review_ids(12000)[-1] == "R12000"


def test_limit_reviews_keeps_order_and_size():
    reviews = pd.DataFrame({"review_id": make_review_ids(50), "text": ["x"] * 50})
    limited = limit_reviews(reviews, 10)
    assert len(limited) == 10
    assert limited["review_id"].tolist() == sorted(limited["review_id"].tolist())


def test_clean_reviews_removes_empty_duplicates_and_non_english():
    reviews = pd.DataFrame(
        {
            "review_id": ["R1", "R2", "R3", "R4", "R5"],
            "text": [
                "Great battery life, lasts two days.",
                "  ",
                "great battery   life, lasts two days.",
                "Este producto es excelente y la batería dura todo el día, lo recomiendo.",
                "Ok",
            ],
            "rating": [5, 3, 5, 5, 3],
            "date": [""] * 5,
        }
    )
    cleaned, report = clean_reviews(reviews)
    assert cleaned["review_id"].tolist() == ["R1", "R5"]
    assert report.empty_removed == 1
    assert report.duplicates_removed == 1
    assert report.non_english_removed == 1


def test_quote_check_ignores_case_and_spacing_but_rejects_paraphrase():
    review = "The battery  dies by noon. Screen is great!"
    assert quote_appears_in("the battery dies by noon", review)
    assert quote_appears_in("Screen is great!", review)
    assert not quote_appears_in("battery runs out quickly", review)
    assert not quote_appears_in("   ", review)


def test_split_sentences_and_batches():
    assert split_sentences("One. Two!  Three?") == ["One.", "Two!", "Three?"]
    assert make_batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]


def test_citation_check_drops_unknown_and_duplicate_ids():
    claim = DraftClaim(text="x", review_ids=["R1", " R1", "R7", "R2"])
    assert keep_known_citations(claim, {"R1": "a", "R2": "b"}) == ["R1", "R2"]


@pytest.mark.parametrize(
    "nli, judge, mode, expected",
    [
        (True, True, "both", "verified"),
        (True, False, "both", "flagged"),
        (False, None, "both", "removed"),
        (True, None, "nli", "verified"),
        (False, True, "nli", "removed"),
        (None, True, "llm", "verified"),
    ],
)
def test_decide_status(nli, judge, mode, expected):
    assert decide_status(nli, judge, mode) == expected


def test_keep_allowed_ids():
    assert keep_allowed_ids(["R1", "R9", "R1"], {"R1"}) == ["R1"]
