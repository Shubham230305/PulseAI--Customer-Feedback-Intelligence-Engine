"""Unsupervised semantic clustering engine for PulseAI.

Clusters dense sentence embeddings using:
- K-Means (configurable number of clusters, deterministic random seed)
- HDBSCAN (via scikit-learn's built-in implementation — no Windows C++ build needed)

Provides 2D projections via PCA or UMAP, TF-IDF cluster keywords, dominant
sentiment, representative feedback nearest to centroid, and silhouette score
where mathematically valid.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from ml.preprocessing import preprocess_for_classical_ml

logger = logging.getLogger(__name__)


@dataclass
class ClusterResult:
    """Structured output for a clustering run."""

    method: str
    projection_method: str
    labels: list[int]
    coordinates_2d: list[list[float]]
    clusters: list[dict[str, Any]] = field(default_factory=list)
    silhouette_score: float | None = None
    noise_count: int = 0
    insufficient_data: bool = False
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "projection_method": self.projection_method,
            "labels": self.labels,
            "coordinates_2d": self.coordinates_2d,
            "clusters": self.clusters,
            "silhouette_score": self.silhouette_score,
            "noise_count": self.noise_count,
            "insufficient_data": self.insufficient_data,
            "message": self.message,
        }


def _extract_cluster_keywords(
    texts: Sequence[str],
    labels: Sequence[int],
    top_n: int = 6,
) -> dict[int, list[str]]:
    """Extract distinctive TF-IDF terms per cluster."""
    cleaned = [preprocess_for_classical_ml(t, remove_stopwords=True) for t in texts]
    unique_labels = sorted(set(labels))
    keywords_map: dict[int, list[str]] = {lbl: [] for lbl in unique_labels}
    non_empty = [c for c in cleaned if c.strip()]
    if len(non_empty) < 2:
        return keywords_map

    try:
        vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=1)
        mat = vectorizer.fit_transform([c if c.strip() else "feedback" for c in cleaned])
        vocab = vectorizer.get_feature_names_out()
        for lbl in unique_labels:
            if lbl == -1:
                continue
            idxs = [i for i, a in enumerate(labels) if a == lbl]
            if not idxs:
                continue
            mean_weights = np.asarray(mat[idxs].mean(axis=0)).ravel()
            top_idx = np.argsort(-mean_weights)[:top_n]
            keywords_map[lbl] = [str(vocab[i]) for i in top_idx if mean_weights[i] > 0]
    except Exception as exc:
        logger.warning("Cluster keyword extraction failed: %s", exc)
    return keywords_map


def _project_2d(
    embeddings: np.ndarray,
    method: Literal["pca", "umap"] = "pca",
    random_state: int = 42,
) -> tuple[np.ndarray, str]:
    """Project high-dimensional embeddings into 2D coordinates."""
    n = embeddings.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float32), method
    if n == 1:
        return np.zeros((1, 2), dtype=np.float32), "trivial"
    if method == "umap" and n >= 10:
        try:
            from umap import UMAP

            reducer = UMAP(
                n_components=2,
                n_neighbors=max(3, min(15, n // 4)),
                min_dist=0.1,
                metric="cosine",
                random_state=random_state,
            )
            coords = reducer.fit_transform(embeddings)
            return np.asarray(coords, dtype=np.float32), "umap"
        except Exception as exc:
            logger.warning("UMAP projection unavailable (%s); falling back to PCA.", exc)

    n_comp = min(2, embeddings.shape[1], n)
    pca = PCA(n_components=n_comp, random_state=random_state)
    coords = pca.fit_transform(embeddings)
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 1))])
    return np.asarray(coords, dtype=np.float32), "pca"


def _compute_safe_silhouette(embeddings: np.ndarray, labels: Sequence[int]) -> float | None:
    """Compute silhouette score only when mathematically valid (>=2 non-noise clusters)."""
    arr = np.asarray(labels)
    valid_mask = arr != -1
    if valid_mask.sum() < 3:
        return None
    valid_labels = arr[valid_mask]
    n_clusters = len(set(valid_labels.tolist()))
    if n_clusters < 2 or n_clusters >= len(valid_labels):
        return None
    try:
        return round(float(silhouette_score(embeddings[valid_mask], valid_labels, metric="cosine")), 4)
    except Exception:
        try:
            return round(float(silhouette_score(embeddings[valid_mask], valid_labels)), 4)
        except Exception:
            return None


def run_clustering(
    texts: Sequence[str],
    embeddings: np.ndarray,
    sentiments: Sequence[str | None] | None = None,
    method: Literal["kmeans", "hdbscan"] = "kmeans",
    n_clusters: int = 6,
    projection_method: Literal["pca", "umap"] = "pca",
    min_cluster_size: int | None = None,
    random_state: int = 42,
) -> ClusterResult:
    """Cluster sentence embeddings and compute rich cluster summaries."""
    n = len(texts)
    if n < 3 or embeddings.size == 0 or embeddings.shape[0] != n:
        return ClusterResult(
            method=method,
            projection_method=projection_method,
            labels=[-1] * n,
            coordinates_2d=[[0.0, 0.0] for _ in range(n)],
            clusters=[],
            silhouette_score=None,
            noise_count=n,
            insufficient_data=True,
            message=f"At least 3 feedback records with embeddings are required for clustering (received {n}).",
        )

    if method == "kmeans":
        eff_k = max(2, min(n_clusters, n - 1))
        km = KMeans(n_clusters=eff_k, random_state=random_state, n_init="auto")
        raw_labels = km.fit_predict(embeddings)
        labels = [int(lbl) for lbl in raw_labels]
    elif method == "hdbscan":
        eff_min = min_cluster_size or max(3, min(8, n // 18))
        hdb = HDBSCAN(
            min_cluster_size=max(2, eff_min),
            min_samples=max(2, eff_min // 2),
            metric="euclidean",
            cluster_selection_method="eom",
        )
        raw_labels = hdb.fit_predict(embeddings)
        labels = [int(lbl) for lbl in raw_labels]
    else:
        raise ValueError(f"Unsupported clustering method: {method!r}. Use 'kmeans' or 'hdbscan'.")

    coords_2d, actual_proj = _project_2d(embeddings, method=projection_method, random_state=random_state)
    sil = _compute_safe_silhouette(embeddings, labels)
    keywords_map = _extract_cluster_keywords(texts, labels)

    summaries: list[dict[str, Any]] = []
    for lbl in sorted(set(labels)):
        idxs = [i for i, a in enumerate(labels) if a == lbl]
        sub_embs = embeddings[idxs]
        centroid = sub_embs.mean(axis=0, keepdims=True)
        # Find up to 3 texts closest to cluster centroid
        dists = np.linalg.norm(sub_embs - centroid, axis=1)
        nearest_order = np.argsort(dists)[:3]
        reps = [texts[idxs[int(k)]] for k in nearest_order]

        sent_counts: dict[str, int] = {"Positive": 0, "Neutral": 0, "Negative": 0}
        if sentiments is not None:
            for i in idxs:
                s = sentiments[i]
                if s in sent_counts:
                    sent_counts[s] += 1
        dominant = (
            max(sent_counts, key=sent_counts.get)  # type: ignore[arg-type]
            if sum(sent_counts.values()) > 0
            else "Unknown"
        )
        kws = keywords_map.get(lbl, [])
        label_name = (
            "Noise / Unclustered"
            if lbl == -1
            else (" / ".join(w.title() for w in kws[:3]) or f"Cluster {lbl}")
        )
        summaries.append(
            {
                "cluster_id": int(lbl),
                "name": label_name,
                "size": len(idxs),
                "is_noise": int(lbl) == -1,
                "keywords": kws,
                "dominant_sentiment": dominant,
                "sentiment_distribution": sent_counts,
                "representative_feedback": reps,
            }
        )

    summaries.sort(key=lambda c: (c["is_noise"], -c["size"], c["cluster_id"]))
    noise_count = sum(1 for a in labels if a == -1)
    non_noise = len([s for s in summaries if not s["is_noise"]])
    sil_text = f"{sil:.3f}" if sil is not None else "N/A"
    return ClusterResult(
        method=method,
        projection_method=actual_proj,
        labels=labels,
        coordinates_2d=[[round(float(x), 4), round(float(y), 4)] for x, y in coords_2d],
        clusters=summaries,
        silhouette_score=sil,
        noise_count=noise_count,
        insufficient_data=False,
        message=(
            f"Grouped {n} records into {non_noise} cluster(s) using {method.upper()} "
            f"(silhouette={sil_text}, noise={noise_count})."
        ),
    )
