"""End-to-end pipeline test with real encoder models and a fake LLM.

The first run downloads the sentence encoder and NLI model from Hugging Face
(a few hundred MB), so these tests are slower than test_units.py.
"""

from dataclasses import replace

import pandas as pd
import pytest

from tests.fake_llm import FakeLLM
from truestar.config import Settings
from truestar.encoders import NLIModel, TextEncoder
from truestar.pipeline import run_pipeline
from truestar.storage import ProductBundle, load_bundle, load_catalog, save_bundle, update_catalog
from truestar.vector_index import ReviewIndex

REVIEWS = [
    ("The battery lasts two full days. Love it.", 5),
    ("Battery dies by noon, terrible.", 1),
    ("Sound is crisp and clear. Worth the price.", 5),
    ("The sound is weak at high volume.", 2),
    ("Battery life is great for travel.", 4),
    ("Poor fit, it keeps falling out of my ear.", 2),
    ("Great price for what you get.", 5),
    ("Charge holds well after a month.", 4),
]


@pytest.fixture(scope="module")
def encoder():
    return TextEncoder(Settings().embedding_model)


@pytest.fixture(scope="module")
def nli():
    return NLIModel(Settings().nli_model)


@pytest.fixture
def raw_reviews():
    rows = []
    for number, (text, rating) in enumerate(REVIEWS, start=1):
        rows.append({"review_id": f"R{number:04d}", "text": text, "rating": float(rating), "date": ""})
    return pd.DataFrame(rows)


def test_nli_scores_entailment_higher_than_contradiction(nli):
    premise = "The battery lasts two full days on a single charge."
    scores = nli.entailment_scores(
        [premise, premise], ["The battery lasts a long time.", "The battery dies quickly."]
    )
    assert scores[0] > 0.5
    assert scores[1] < 0.5


def test_vector_index_filters_by_rating(encoder):
    chunks = pd.DataFrame(
        {
            "chunk_id": ["A#1", "B#1"],
            "review_id": ["A", "B"],
            "text": ["battery is great", "battery is awful"],
        }
    )
    embeddings = encoder.encode(chunks["text"].tolist())
    index = ReviewIndex()
    index.add_chunks(chunks, embeddings, {"A": 5.0, "B": 1.0})
    query = encoder.encode(["battery"])[0]
    low_hits = index.search(query, k=5, max_rating=3)
    assert [hit.review_id for hit in low_hits] == ["B"]


def test_full_pipeline_with_fake_llm(raw_reviews, encoder, nli, tmp_path):
    settings = replace(Settings(), top_aspects=3, retrieval_k=2, llm_max_workers=2)
    llm = FakeLLM()
    messages = []

    result = run_pipeline(
        raw_reviews,
        product_id="TEST1",
        product_title="Test Earbuds",
        llm=llm,
        encoder=encoder,
        nli=nli,
        settings=settings,
        progress=lambda message, fraction: messages.append((message, fraction)),
    )
    analysis = result.analysis

    assert analysis.review_count == len(REVIEWS)
    assert sum(analysis.sentiment_counts.values()) == len(REVIEWS)
    aspect_names = [aspect.name for aspect in analysis.aspects]
    assert "battery life" in aspect_names
    assert messages[-1] == ("Done", 1.0)

    # The fake summarizer always adds one claim citing a review that does not exist.
    all_claims = [claim for summary in analysis.summaries for claim in summary.claims]
    bad_citation = [claim for claim in all_claims if claim.text == "It explodes."]
    assert bad_citation and all(claim.status == "removed" for claim in bad_citation)
    # Claims copied verbatim from a cited review pass both checks.
    assert any(claim.status == "verified" for claim in all_claims)

    # Recommendations keep only IDs that back verified claims.
    for tip in analysis.recommendations.buyer_tips:
        assert "NOPE" not in tip.review_ids

    # Save, reload and check round-trip.
    bundle = ProductBundle(analysis=analysis, reviews=result.reviews, opinions=result.opinions, chunks=result.chunks)
    save_bundle(bundle, tmp_path)
    update_catalog(analysis, tmp_path)
    loaded = load_bundle("TEST1", tmp_path)
    assert loaded.analysis == analysis
    assert loaded.chunk_embeddings().shape == (len(result.chunks), 384)
    assert load_catalog(tmp_path)[0]["title"] == "Test Earbuds"
