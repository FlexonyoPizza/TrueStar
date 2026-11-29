"""TrueStar Streamlit app.

Run locally with:  streamlit run app.py
"""

import logging
import os

import pandas as pd
import streamlit as st

from truestar.config import llm_is_configured, load_settings
from truestar.ingest import CSVFormatError, limit_reviews, parse_reviews_csv
from truestar.llm import LLMError
from truestar.pipeline import PipelineError, run_pipeline
from ui import resources, views

logging.basicConfig(level=logging.WARNING)

st.set_page_config(page_title="TrueStar · Review Insights", page_icon="⭐", layout="wide")


def export_secrets_to_environment() -> None:
    """Copy top-level Streamlit secrets into environment variables.

    TrueStar reads all settings (including ANTHROPIC_API_KEY) from the
    environment, so this makes secrets set on Streamlit Community Cloud work
    the same way as a local .env file. Existing variables are not overwritten.
    """
    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:
        return  # no secrets.toml: normal when running locally with .env
    for key, value in secrets.items():
        if isinstance(value, (str, int, float)) and key not in os.environ:
            os.environ[key] = str(value)


export_secrets_to_environment()
settings = load_settings()
SOURCE_PRELOADED = "Preloaded product"
SOURCE_UPLOAD = "Upload a CSV"


def sidebar() -> str:
    with st.sidebar:
        st.markdown("## ⭐ TrueStar")
        st.caption("Grounded, verified insights from product reviews.")
        source = st.radio("Data source", [SOURCE_PRELOADED, SOURCE_UPLOAD])
        st.divider()
        st.caption(
            "Data: Amazon Reviews 2023 (McAuley Lab, UC San Diego), used for non-commercial "
            "research. Reviews appear as short excerpts. Uploaded files stay in your session "
            "and are not stored."
        )
    return source


def show_preloaded_product() -> None:
    catalog = resources.get_catalog()
    if len(catalog) == 0:
        st.warning("No preloaded products found. Run `scripts/precompute.py` to create them, or upload a CSV.")
        return

    labels = []
    for entry in catalog:
        labels.append(f"{entry['title']} ({entry['review_count']} reviews)")
    with st.sidebar:
        chosen_label = st.selectbox("Product", labels)
    entry = catalog[labels.index(chosen_label)]

    bundle, index = resources.get_product(entry["product_id"])
    show_dashboard(bundle.analysis, bundle.reviews, index)


def show_upload_flow() -> None:
    st.title("Analyze your own reviews")
    st.write(
        "Upload a CSV with one review per row. It needs a **text** column; **rating** (1-5) "
        "and **date** columns are optional. A sample file is in the repository at "
        "`data/samples/sample_reviews.csv`."
    )

    uploaded = st.file_uploader("Reviews CSV", type=["csv"])
    if uploaded is None:
        show_previous_upload_result()
        return

    try:
        reviews = parse_reviews_csv(pd.read_csv(uploaded))
    except CSVFormatError as error:
        st.error(str(error))
        return
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        st.error(f"Could not read this file as a CSV: {error}")
        return

    product_name = st.text_input("Product name", value=uploaded.name.rsplit(".", 1)[0])
    st.write(f"Found **{len(reviews):,}** reviews.")
    if len(reviews) > settings.max_upload_reviews:
        st.info(
            f"To keep costs low, a random sample of {settings.max_upload_reviews} reviews will be analyzed."
        )
    st.dataframe(reviews.head(5), hide_index=True, width="stretch")

    if not llm_is_configured(settings):
        st.warning("Analyzing new reviews needs an LLM. Set ANTHROPIC_API_KEY (see the README).")
        return

    if st.button("Analyze reviews", type="primary"):
        sample = limit_reviews(reviews, settings.max_upload_reviews)
        run_upload_analysis(sample, product_name)

    show_previous_upload_result()


def run_upload_analysis(reviews: pd.DataFrame, product_name: str) -> None:
    encoder = resources.get_encoder(settings.embedding_model)
    nli = None
    if settings.verification_mode in ("both", "nli"):
        nli = resources.get_nli(settings.nli_model)
    llm = resources.get_llm(settings)

    with st.status("Analyzing reviews…", expanded=True) as status:
        progress_bar = st.progress(0.0)
        message_line = st.empty()

        def show_progress(message: str, fraction: float) -> None:
            progress_bar.progress(min(fraction, 1.0))
            message_line.write(message)

        try:
            result = run_pipeline(
                reviews,
                product_id="upload",
                product_title=product_name or "Uploaded reviews",
                llm=llm,
                encoder=encoder,
                nli=nli,
                settings=settings,
                progress=show_progress,
            )
        except (PipelineError, LLMError) as error:
            status.update(label="Analysis failed", state="error")
            st.error(str(error))
            return
        status.update(label="Analysis complete", state="complete", expanded=False)

    # Kept only in this browser session; never written to disk.
    st.session_state["upload_result"] = result


def show_previous_upload_result() -> None:
    result = st.session_state.get("upload_result")
    if result is None:
        return
    st.divider()
    show_dashboard(result.analysis, result.reviews, result.index)


def show_dashboard(analysis, reviews: pd.DataFrame, index) -> None:
    lookup = views.ReviewLookup(reviews)
    views.render_header(analysis)
    tabs = st.tabs(["Overview", "Aspects", "Summaries", "Recommendations", "Search reviews", "How it works"])
    with tabs[0]:
        views.render_overview(analysis, reviews)
    with tabs[1]:
        views.render_aspects(analysis, lookup)
    with tabs[2]:
        views.render_summaries(analysis, lookup)
    with tabs[3]:
        views.render_recommendations(analysis, lookup)
    with tabs[4]:
        encoder = resources.get_encoder(settings.embedding_model)
        views.render_search(index, encoder, lookup)
    with tabs[5]:
        views.render_how_it_works()


def main() -> None:
    source = sidebar()
    if source == SOURCE_PRELOADED:
        show_preloaded_product()
    else:
        show_upload_flow()


main()
