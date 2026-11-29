"""Encoder (BERT-family) models: sentence embeddings and NLI.

* `TextEncoder` wraps a sentence-transformers model. It turns text into
  normalized embedding vectors and counts subword tokens with the model's own
  tokenizer.
* `NLIModel` wraps a cross-encoder trained for natural language inference.
  It scores how strongly a premise (a review) entails a hypothesis (a claim).

Both models are downloaded from Hugging Face on first use and cached locally.
"""

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers.utils import logging as transformers_logging

# Counting tokens of a long review triggers a "longer than the maximum
# sequence length" warning. Counting is exactly how we find reviews to split,
# so the warning is expected and only adds noise.
transformers_logging.set_verbosity_error()


class TextEncoder:
    """Sentence embedding model (all-MiniLM-L6-v2 by default)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._tokenizer = self._model.tokenizer

    @property
    def max_tokens(self) -> int:
        """Longest input (in subword tokens) the model reads before truncating."""
        return int(self._model.max_seq_length)

    def count_tokens(self, text: str) -> int:
        """Number of subword tokens, without the special [CLS]/[SEP] tokens."""
        token_ids = self._tokenizer.encode(text, add_special_tokens=False)
        return len(token_ids)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Embed texts as unit-length vectors, so a dot product is cosine similarity."""
        if len(texts) == 0:
            dimension = self._model.get_sentence_embedding_dimension()
            return np.zeros((0, dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


class NLIModel:
    """NLI cross-encoder (DeBERTa-v3 by default)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = CrossEncoder(model_name, device="cpu")
        self._entailment_index = self._find_entailment_index()

    def _find_entailment_index(self) -> int:
        """Find which output column means 'entailment' from the model config."""
        id2label = self._model.model.config.id2label
        for index, label in id2label.items():
            if str(label).lower() == "entailment":
                return int(index)
        raise ValueError(f"{self.model_name} has no 'entailment' label: {id2label}")

    def entailment_scores(self, premises: list[str], hypotheses: list[str]) -> list[float]:
        """Probability that each premise entails the matching hypothesis."""
        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must have the same length")
        if len(premises) == 0:
            return []
        pairs = list(zip(premises, hypotheses))
        probabilities = self._model.predict(pairs, apply_softmax=True, show_progress_bar=False)
        scores = []
        for row in probabilities:
            scores.append(float(row[self._entailment_index]))
        return scores
