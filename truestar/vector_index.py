"""Stage 4: store review-chunk embeddings in ChromaDB and search them.

We compute embeddings ourselves (with `TextEncoder`) and hand them to Chroma,
so Chroma never downloads its own embedding model. The collection uses cosine
distance; `similarity = 1 - distance`.
"""

import math
import uuid
from dataclasses import dataclass

import chromadb
import numpy as np
import pandas as pd


@dataclass
class SearchHit:
    chunk_id: str
    review_id: str
    text: str
    rating: float | None
    similarity: float


class ReviewIndex:
    """A ChromaDB collection holding one product's review chunks."""

    def __init__(self, persist_path: str = "", collection_name: str | None = None):
        if persist_path:
            self._client = chromadb.PersistentClient(path=persist_path)
        else:
            self._client = chromadb.EphemeralClient()
        name = collection_name or f"reviews-{uuid.uuid4().hex[:12]}"
        # Start from an empty collection so re-running a product never mixes old data.
        existing_names = []
        for collection in self._client.list_collections():
            existing_names.append(collection.name)
        if name in existing_names:
            self._client.delete_collection(name)
        self._collection = self._client.create_collection(
            name=name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

    def add_chunks(
        self, chunks: pd.DataFrame, embeddings: np.ndarray, ratings_by_review: dict[str, float]
    ) -> None:
        """Add chunks (columns chunk_id, review_id, text) with their embeddings."""
        ids = []
        documents = []
        metadatas = []
        for chunk in chunks.itertuples(index=False):
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadata = {"review_id": chunk.review_id}
            rating = ratings_by_review.get(chunk.review_id)
            # Chroma metadata cannot hold None/NaN, so missing ratings are left out.
            if rating is not None and not math.isnan(rating):
                metadata["rating"] = float(rating)
            metadatas.append(metadata)

        batch_size = self._client.get_max_batch_size()
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end].tolist(),
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

    def count(self) -> int:
        return self._collection.count()

    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
        min_rating: float | None = None,
        max_rating: float | None = None,
    ) -> list[SearchHit]:
        """Return up to k chunks nearest the query, optionally filtered by star rating."""
        if self.count() == 0:
            return []

        conditions = []
        if min_rating is not None:
            conditions.append({"rating": {"$gte": min_rating}})
        if max_rating is not None:
            conditions.append({"rating": {"$lte": max_rating}})
        where = None
        if len(conditions) == 1:
            where = conditions[0]
        elif len(conditions) > 1:
            where = {"$and": conditions}

        result = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for index in range(len(result["ids"][0])):
            metadata = result["metadatas"][0][index]
            hits.append(
                SearchHit(
                    chunk_id=result["ids"][0][index],
                    review_id=str(metadata["review_id"]),
                    text=result["documents"][0][index],
                    rating=metadata.get("rating"),
                    similarity=1.0 - float(result["distances"][0][index]),
                )
            )
        return hits


def keep_best_hit_per_review(hits: list[SearchHit]) -> list[SearchHit]:
    """Several chunks of one review can match; keep only the closest one."""
    best: dict[str, SearchHit] = {}
    for hit in hits:
        current = best.get(hit.review_id)
        if current is None or hit.similarity > current.similarity:
            best[hit.review_id] = hit
    ordered = sorted(best.values(), key=lambda hit: hit.similarity, reverse=True)
    return ordered
