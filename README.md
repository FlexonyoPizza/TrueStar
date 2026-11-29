# TrueStar: Grounded Product Review Insights

TrueStar is a Streamlit app that reads hundreds of product reviews and explains
**why** people like or dislike a product. It goes beyond the star average. It
pulls out aspect-level opinions such as battery, fit, durability or support. It
writes summaries in which every claim cites the reviews behind it, and it
checks each claim before showing it.

**Live app:** https://YOUR-APP-NAME.streamlit.app <!-- replace after deploying (see "Deploying") -->

## 1. Overview and main features

Shoppers skim a few reviews and miss recurring problems. Product teams read
reviews by hand or use keyword dashboards that miss context. TrueStar is
built for both groups:

- **Pick a product or upload your own reviews.** Choose one of 30 preloaded
  products (18,000 Amazon reviews, analyzed ahead of time), or upload a CSV of
  reviews and analyze it live.
- **Sentiment overview.** Shows overall sentiment as judged from the review
  text, the star-rating distribution, and reviews whose text contradicts their
  stars.
- **Aspect analysis.** A diverging chart of positive and negative mentions per
  aspect, the most praised and most criticized aspects, and representative
  reviews for each aspect.
- **Grounded summaries.** Strengths and complaints for the top aspects. Each
  claim cites review IDs and is marked ✅ verified, ⚠️ flagged, or 🚫 removed,
  with the evidence one click away.
- **Recommendations.** Tips for buyers and prioritized actions for the product
  team, each linked to verified evidence.
- **Semantic search.** Finds reviews by meaning ("stopped charging after a
  month"), with optional positive or critical filters.

## 2. GenAI components and architecture

```mermaid
flowchart LR
    A[Review data<br/>dataset or CSV] --> B[Preprocess<br/>clean, tokenize, chunk]
    B --> C[1 · Extract<br/>decoder, few-shot JSON]
    B --> D[2 · Embed + index<br/>encoder → ChromaDB]
    C --> E[2 · Normalize aspects<br/>cluster phrase embeddings]
    D --> F[3 · RAG summarize<br/>top-k reviews → decoder]
    E --> F
    F --> G[4 · Verify claims<br/>NLI + LLM judge]
    G --> H[5 · Recommend<br/>buyer + team actions]
    H --> I[Streamlit dashboard]
    G -. unsupported claims flagged or removed .-> I
```

An **encoder** (BERT-family) handles embeddings, retrieval and NLI. A
**decoder** (Claude Haiku 5.5, or Llama 3.1 8B through Ollama for comparison)
handles extraction and generation, so each model family does the job it is
built for.

| # | Component | Techniques | Where in the code |
|---|---|---|---|
| 1 | Aspect-based sentiment extraction | LLM classification, information extraction, few-shot prompting, structured output | [truestar/extraction.py](truestar/extraction.py), [truestar/prompts.py](truestar/prompts.py) |
| 2 | Semantic aspect normalization and search | Embeddings, cosine similarity, clustering, vector database | [truestar/aspects.py](truestar/aspects.py), [truestar/vector_index.py](truestar/vector_index.py) |
| 3 | Grounded aspect summarization | Retrieval-augmented generation, LLM summarization | [truestar/summarize.py](truestar/summarize.py) |
| 4 | Claim verification | Hallucination mitigation: NLI cross-encoder plus LLM-as-judge | [truestar/verify.py](truestar/verify.py) |
| 5 | Evidence-based recommendations | LLM reasoning over statistics and verified evidence | [truestar/recommend.py](truestar/recommend.py) |

The pipeline stages, all in [truestar/pipeline.py](truestar/pipeline.py):

1. **Ingest** ([ingest.py](truestar/ingest.py)): load a preloaded product or a
   CSV with text, rating and date. Reviewer identities and any other columns
   are dropped.
2. **Preprocess** ([preprocess.py](truestar/preprocess.py)): remove empty,
   duplicate and non-English reviews. Count subword tokens with the encoder's
   own tokenizer, and split reviews longer than its 256-token window at
   sentence boundaries.
3. **Extract (component 1)**: the decoder reads batches of 8 reviews, with
   three hand-labeled few-shot examples. It returns JSON with the overall
   sentiment and a list of `{aspect, sentiment, evidence}`. A Pydantic schema
   validates every reply, and malformed replies are retried. An evidence quote
   that is not found verbatim in the review counts as invented, so that
   opinion is dropped.
4. **Embed and index (component 2)**: `all-MiniLM-L6-v2` embeds each chunk.
   The vectors go into ChromaDB (cosine distance) with rating metadata.
5. **Normalize aspects (component 2)**: aspect phrases are embedded and
   grouped with agglomerative clustering (cosine similarity ≥ 0.70), so
   "battery", "battery life" and "charge" become one aspect. Embeddings place
   "battery is great" next to "battery is terrible", so sentiment always comes
   from step 3, never from the vectors. Representative reviews are the
   opinions closest to each aspect's centroid.
6. **RAG summarize (component 3)**: for each of the top 6 aspects, the 5 closest
   positive (4–5★) and 5 closest critical (1–3★) reviews are retrieved and
   placed in the decoder's context. It writes up to 3 strengths and 3
   complaints, and every claim cites review IDs.
7. **Verify (component 4)**: citations must point to reviews the summarizer
   actually saw. A DeBERTa-v3 NLI cross-encoder scores whether each cited
   review entails the claim, and an LLM judge gives its own verdict. If both
   agree, the claim is verified. If only one agrees, it is flagged. If
   neither does, it is removed.
8. **Recommend (component 5)**: the decoder combines aspect statistics with
   the verified claims into buyer tips and high/medium/low-priority team
   actions. Review IDs that do not back a verified claim are stripped.

### Technology

| Layer | Choice |
|---|---|
| Language | Python 3.12 (3.11+ works) |
| UI | Streamlit, Plotly |
| Hosted LLM | Claude Haiku 5.5 (`claude-haiku-5-5`) through the Anthropic SDK with structured outputs |
| Open-weight LLM | Llama 3.1 8B through Ollama (local comparison) |
| Structured output | Pydantic schemas |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Clustering | scikit-learn agglomerative clustering |
| Verification | `cross-encoder/nli-deberta-v3-small` plus an LLM judge |
| Baselines | Star-rating rule, VADER, `cardiffnlp/twitter-roberta-base-sentiment-latest` |

## 3. Installation and running locally

Requires Python 3.11 or newer and a few GB of free disk space for the dependencies and models.

```bash
git clone https://github.com/YOUR-USERNAME/truestar.git
cd truestar
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # add -r requirements-dev.txt for tests and evaluation

echo "ANTHROPIC_API_KEY=sk-ant-..." > .env   # use your real key
streamlit run app.py
```

Optional settings can go in the same `.env` file, one per line (defaults shown):

```bash
TRUESTAR_LLM_PROVIDER=anthropic          # or "ollama" for the open-weight model
TRUESTAR_ANTHROPIC_MODEL=claude-haiku-5-5
TRUESTAR_OLLAMA_MODEL=llama3.1:8b
TRUESTAR_VERIFICATION_MODE=both          # both | nli | llm
TRUESTAR_MAX_UPLOAD_REVIEWS=300
```

The full list is in [truestar/config.py](truestar/config.py).

The app opens at http://localhost:8501. The preloaded products work without
an API key. Only analyzing an uploaded CSV calls the LLM. The encoder models
(several hundred MB) download from Hugging Face on first use.

**API keys** are read from environment variables: `.env` locally, and the
Secrets panel on Streamlit Cloud. `.env` and `.streamlit/secrets.toml` are
listed in `.gitignore`, so keys never enter the repository.

**Using the open-weight model:** install [Ollama](https://ollama.com), run
`ollama pull llama3.1:8b`, and set `TRUESTAR_LLM_PROVIDER=ollama` in `.env`.

**Tests:**

```bash
pip install -r requirements-dev.txt
pytest            # unit tests, plus an end-to-end pipeline test with a fake LLM (no API calls)
```

### Rebuilding the preloaded data

```bash
python scripts/build_dataset.py   # downloads ~1 GB of Amazon Reviews 2023, keeps 30 products × 600 reviews
python scripts/precompute.py      # runs the full pipeline on each product (uses your API key)
```

`build_dataset.py` writes `data/raw/reviews_subset.parquet`, which is
committed. `precompute.py` writes one folder per product to `data/products/`.
Each folder holds the analysis, reviews, opinions and chunk embeddings, so the
deployed app can rebuild its ChromaDB index at startup without calling any
model. Use `--limit 3` to try a few products first. The run prints an estimate
and asks for confirmation before spending credits.

## 4. Deployed application

**https://YOUR-APP-NAME.streamlit.app** (replace with your link)

### Deploying to Streamlit Community Cloud

1. Push this repository to GitHub, including `data/products/`.
2. At https://share.streamlit.io choose **Create app**, then select the
   repository, branch `main`, and main file `app.py`.
3. Under **Advanced settings**, pick Python 3.12 and paste the contents of
   [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) with
   your real key.
4. Deploy. The first start installs CPU-only PyTorch and downloads the encoder
   models, which takes a few minutes.

## 5. Sample inputs and usage

**Preloaded products:** pick one in the sidebar, for example *Anker PowerCore
10000 Portable Charger* or *iOttie Easy One Touch 4 car mount*. Then:

- **Aspects:** see which features draw the most complaints and read the
  representative reviews for each one.
- **Summaries:** open **Evidence and checks** under any claim to see the cited
  review excerpts, the NLI score and the judge's reasoning.
- **Search reviews:** try `stopped working after a few weeks`,
  `easy to install`, or `falls off the vent` with the **Critical** filter.

**Uploading a CSV:** switch the data source to **Upload a CSV** and use
[data/samples/sample_reviews.csv](data/samples/sample_reviews.csv), which holds
80 reviews of a gooseneck phone holder. Your own file needs a text column
(named `text`, `review`, `review_text`, `body`, `content` or `comment`) and can
include `rating` (1–5) and `date`:

```csv
text,rating,date
"Great screen, but the battery dies by noon.",3,2024-05-01
"Fits perfectly and feels sturdy.",5,2024-05-03
```

Files over 300 reviews are randomly sampled down to 300 to limit cost. An
analysis of 300 reviews takes a few minutes.

## Evaluation

The evaluation tests one main claim: grounding and verification make summaries
more trustworthy than a plain LLM summary, without losing coverage. The
scripts live in [evaluation/](evaluation/) and write tables to
`evaluation/results/`.

| What is tested | Script | Compared against |
|---|---|---|
| Sentiment (accuracy, macro-F1) and aspect extraction (P/R/F1, aspect-sentiment accuracy) | `python -m evaluation.eval_extraction --providers anthropic ollama` | Star rule, VADER, RoBERTa; zero-shot vs. few-shot; hosted vs. open-weight |
| Claim verifier (recall on unsupported claims, flag precision) | `python -m evaluation.eval_verifier prepare`, then `score` | NLI only vs. LLM judge only vs. both, with 50 seeded false claims |
| Summaries (supported share, top-5 aspect coverage, relevance 1–5) | `python -m evaluation.eval_generation prepare`, then `score` | Plain LLM vs. RAG vs. RAG + verification |
| Recommendations (grounded and actionable, 1–5) | same script | Aspect counts alone vs. counts + verified claims |

Human labels go in `evaluation/labels/`. The 300-review sheet
(`review_labels.csv`) is already drawn from 10 products, 6 reviews per star
level each. Fill in `gold_sentiment` and `gold_aspects`
(e.g. `battery life:negative; screen:positive`).

## 6. Known limitations

- **No temperature 0 on Claude.** The proposal planned greedy decoding.
  Current Claude models do not accept sampling parameters, so TrueStar relies
  on structured outputs and low effort instead. Labels are stable but can
  differ slightly between runs. The Ollama path does run at temperature 0.
- **Token counts come from the encoder's tokenizer.** It drives chunking for
  the embedding model's 256-token window. Claude uses a different tokenizer,
  so cost estimates are approximate.
- **The dataset is a sample.** The 30 products come from the first ~1 GB of
  the Cell Phones & Accessories file, with up to 600 reviews sampled each.
  They represent that window, not the whole category, and the reviews skew
  positive (69% are 5★).
- **English only.** Non-English reviews are removed. Language detection skips
  texts under 40 characters, so very short foreign-language reviews can slip
  through.
- **Verification is conservative but not perfect.** The NLI model can reject
  a correct paraphrase, which shows up as ⚠️ flagged. Both checks can also
  pass a claim that is true of the cited review but rare overall. Claims
  describe what the cited reviews say, not how common an opinion is; the
  aspect statistics show frequency.
- **Aspect grouping uses a single similarity threshold.** Some related
  phrases stay separate and some distinct ones merge.
- **Retrieval relies on star ratings** to fetch both positive and critical
  reviews. Without ratings it falls back to plain similarity, which can
  return one-sided evidence.
- **Uploads are capped and cost money.** Each uploaded analysis calls the LLM
  about 50 times on the deployer's key. Anyone with the public link can
  trigger it, so lower `TRUESTAR_MAX_UPLOAD_REVIEWS` or remove the key if
  that is a concern.
- **Cold starts on the free tier.** Streamlit Community Cloud puts idle apps
  to sleep. The first visit after that reloads the models, which can take a minute or more,
  and memory is limited, so very large uploads are not supported.
- **The open-weight comparison runs locally only.** It needs Ollama, which
  Streamlit Cloud cannot run.

## Project structure

```
app.py                  Streamlit entry point
truestar/               Pipeline package (one module per stage/component)
ui/                     Dashboard views, charts and cached resources
scripts/                build_dataset.py, precompute.py
evaluation/             Evaluation scripts, labels/ and results/
data/raw/               reviews_subset.parquet (the 18k-review working subset)
data/products/          Precomputed analyses for the preloaded products
data/samples/           Sample CSV for the upload flow
tests/                  pytest suite (uses a fake LLM; no API calls)
```

## Data and privacy

Reviews come from **Amazon Reviews 2023** (Hou et al., *Bridging Language and
Items for Retrieval and Recommendation*, 2024; https://amazon-reviews-2023.github.io/),
released for academic research. They are used only for this non-commercial
course project. Reviewer IDs are dropped at load time. Only review text and
ratings are sent to the LLM, and the UI shows short excerpts rather than full
reviews. Uploaded CSVs are processed in the browser session and are not
stored.
