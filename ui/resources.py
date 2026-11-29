"""Cached loading of models and saved products.

`st.cache_resource` keeps one copy of each model per server process, so the
models load once instead of on every interaction.
"""

import streamlit as st

from truestar.config import Settings
from truestar.encoders import NLIModel, TextEncoder
from truestar.llm import LLMClient, create_llm
from truestar.pipeline import build_index
from truestar.storage import ProductBundle, load_bundle, load_catalog
from truestar.vector_index import ReviewIndex


@st.cache_resource(show_spinner="Loading the sentence encoder…")
def get_encoder(model_name: str) -> TextEncoder:
    return TextEncoder(model_name)


@st.cache_resource(show_spinner="Loading the NLI verifier…")
def get_nli(model_name: str) -> NLIModel:
    return NLIModel(model_name)


@st.cache_resource
def get_llm(settings: Settings) -> LLMClient:
    return create_llm(settings)


@st.cache_data
def get_catalog() -> list[dict]:
    return load_catalog()


@st.cache_resource(max_entries=8, show_spinner="Loading product…")
def get_product(product_id: str) -> tuple[ProductBundle, ReviewIndex]:
    """Load a preloaded product and rebuild its vector index from saved embeddings."""
    bundle = load_bundle(product_id)
    index = build_index(bundle.chunks, bundle.chunk_embeddings(), bundle.reviews)
    return bundle, index
