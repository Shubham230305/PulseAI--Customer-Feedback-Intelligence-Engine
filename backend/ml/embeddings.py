"""Semantic embedding engine with persistent disk caching and cosine similarity search.

Uses Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2` by default)
for CPU-friendly dense vector generation supporting:
- Semantic similarity search / related feedback retrieval
- Near-duplicate complaint identification
- Unsupervised clustering and topic modeling
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ml.preprocessing import preprocess_for_transformer

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _hash_key(model_name: str, text: str) -> str:
    payload = f"{model_name}::{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


class EmbeddingEngine:
    """Lazy-loading SentenceTransformer wrapper with NPZ disk cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_path: str | Path | None = "data/cache/embeddings_cache.npz",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_path = Path(cache_path) if cache_path else None
        self._model: Any = None
        self._cache: dict[str, np.ndarray] = {}
        self._cache_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_cache(self) -> None:
        if self._cache_loaded or self.cache_path is None:
            return
        self._cache_loaded = True
        if not self.cache_path.exists():
            return
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                keys = data["keys"]
                vectors = data["vectors"]
                for k, v in zip(keys, vectors):
                    self._cache[str(k)] = np.asarray(v, dtype=np.float32)
            logger.info("Loaded %d cached embeddings from %s", len(self._cache), self.cache_path)
        except Exception as exc:
            logger.warning("Could not load embedding cache (%s); starting fresh.", exc)
            self._cache = {}

    def _save_cache(self) -> None:
        if self.cache_path is None or not self._cache:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            keys = np.array(list(self._cache.keys()))
            vectors = np.stack(list(self._cache.values()), axis=0).astype(np.float32)
            np.savez_compressed(self.cache_path, keys=keys, vectors=vectors)
        except Exception as exc:
            logger.warning("Failed to persist embedding cache: %s", exc)

    def load(self) -> "EmbeddingEngine":
        if self._model is not None:
            return self
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device="cpu")
            return self
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer model '{self.model_name}'. "
                "Ensure internet access on first run or run `python scripts/download_models.py`. "
                f"Original error: {exc}"
            ) from exc

    def encode(self, texts: Sequence[str], normalize: bool = True) -> np.ndarray:
        """Return L2-normalized float32 embeddings (N, D), reusing cached vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        self._load_cache()
        prepared = [preprocess_for_transformer(t) or " " for t in texts]
        keys = [_hash_key(self.model_name, t) for t in prepared]

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for idx, (key, text) in enumerate(zip(keys, prepared)):
            if key not in self._cache:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            self.load()
            new_vecs = self._model.encode(
                missing_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
            )
            new_vecs = np.asarray(new_vecs, dtype=np.float32)
            for idx, vec in zip(missing_indices, new_vecs):
                self._cache[keys[idx]] = vec
            self._save_cache()

        matrix = np.stack([self._cache[k] for k in keys], axis=0).astype(np.float32)
        if normalize:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            matrix = matrix / norms
        return matrix


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Compute cosine similarity between rows of `a` and rows of `b` (or `a` with itself)."""
    if a.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    b_mat = a if b is None else b
    if b_mat.size == 0:
        return np.empty((a.shape[0], 0), dtype=np.float32)

    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b_mat, axis=1, keepdims=True)
    a_unit = a / np.where(a_norm == 0, 1.0, a_norm)
    b_unit = b_mat / np.where(b_norm == 0, 1.0, b_norm)
    return np.clip(a_unit @ b_unit.T, -1.0, 1.0)


def search_similar(
    query_embedding: np.ndarray,
    corpus_embeddings: np.ndarray,
    records: Sequence[dict[str, Any]],
    top_k: int = 5,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """Return top-k most semantically similar feedback records for a query embedding."""
    if corpus_embeddings.size == 0 or not records:
        return []
    q = query_embedding.reshape(1, -1)
    sims = cosine_similarity_matrix(q, corpus_embeddings)[0]
    order = np.argsort(-sims)
    results: list[dict[str, Any]] = []
    for idx in order:
        score = float(sims[idx])
        if score < min_score:
            continue
        item = dict(records[int(idx)])
        item["similarity_score"] = round(score, 4)
        results.append(item)
        if len(results) >= top_k:
            break
    return results


def find_near_duplicates(
    embeddings: np.ndarray,
    records: Sequence[dict[str, Any]],
    threshold: float = 0.88,
    max_pairs: int = 50,
) -> list[dict[str, Any]]:
    """Identify near-duplicate complaint pairs using cosine similarity."""
    n = len(records)
    if n < 2 or embeddings.size == 0:
        return []
    sim_mat = cosine_similarity_matrix(embeddings)
    pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_mat[i, j])
            if score >= threshold:
                pairs.append(
                    {
                        "source_id": records[i].get("feedback_id", str(i)),
                        "target_id": records[j].get("feedback_id", str(j)),
                        "source_text": records[i].get("feedback_text", ""),
                        "target_text": records[j].get("feedback_text", ""),
                        "similarity_score": round(score, 4),
                    }
                )
    pairs.sort(key=lambda p: p["similarity_score"], reverse=True)
    return pairs[:max_pairs]
