"""Topic modeling engine for PulseAI.

Implements two genuine unsupervised topic modeling approaches:
1. BERTopic using precomputed Sentence Transformer embeddings, UMAP reduction,
   scikit-learn HDBSCAN (avoiding Windows native build issues), and c-TF-IDF
   keyword extraction.
2. TF-IDF + Non-negative Matrix Factorization (NMF) as a fast, low-resource
   comparison alternative.

Topics are never hardcoded. Small datasets are handled gracefully by adjusting
parameters or clearly reporting insufficient records.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from ml.preprocessing import preprocess_for_classical_ml

logger = logging.getLogger(__name__)


@dataclass
class TopicResult:
    """Output container for a topic modeling run."""

    method: str
    assignments: list[int]  # topic_id per document (-1 = outlier)
    topics: list[dict[str, Any]] = field(default_factory=list)
    outlier_count: int = 0
    insufficient_data: bool = False
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "assignments": self.assignments,
            "topics": self.topics,
            "outlier_count": self.outlier_count,
            "insufficient_data": self.insufficient_data,
            "message": self.message,
        }


def _make_readable_name(keywords: Sequence[str], topic_id: int) -> str:
    if topic_id == -1:
        return "Unassigned / Outlier Feedback"
    top = [kw.strip().title() for kw in keywords[:3] if kw.strip()]
    if not top:
        return f"Topic {topic_id}"
    return " / ".join(top)


def _summarize_topics(
    texts: Sequence[str],
    assignments: Sequence[int],
    keywords_map: dict[int, list[str]],
    sentiments: Sequence[str | None] | None = None,
    max_representatives: int = 3,
) -> list[dict[str, Any]]:
    """Build rich per-topic summaries with keywords, counts, sentiment split, and examples."""
    topic_ids = sorted(set(assignments))
    summaries: list[dict[str, Any]] = []
    for tid in topic_ids:
        idxs = [i for i, a in enumerate(assignments) if a == tid]
        keywords = keywords_map.get(tid, [])
        sent_counts: dict[str, int] = {"Positive": 0, "Neutral": 0, "Negative": 0}
        if sentiments is not None:
            for i in idxs:
                s = sentiments[i]
                if s in sent_counts:
                    sent_counts[s] += 1
        total_sent = sum(sent_counts.values())
        neg_ratio = round(sent_counts["Negative"] / total_sent, 4) if total_sent > 0 else 0.0
        reps = [texts[i] for i in idxs[:max_representatives]]
        summaries.append(
            {
                "topic_id": int(tid),
                "name": _make_readable_name(keywords, int(tid)),
                "keywords": keywords[:8],
                "count": len(idxs),
                "is_outlier": int(tid) == -1,
                "sentiment_distribution": sent_counts,
                "negative_ratio": neg_ratio,
                "representative_feedback": reps,
            }
        )
    # Sort regular topics by count descending; keep outlier topic at end
    summaries.sort(key=lambda t: (t["is_outlier"], -t["count"], t["topic_id"]))
    return summaries


def run_nmf_topics(
    texts: Sequence[str],
    sentiments: Sequence[str | None] | None = None,
    n_topics: int = 6,
    top_n_words: int = 8,
    random_state: int = 42,
) -> TopicResult:
    """Discover topics using TF-IDF + NMF (fast low-resource baseline)."""
    n_docs = len(texts)
    if n_docs < 5:
        return TopicResult(
            method="nmf",
            assignments=[-1] * n_docs,
            topics=[],
            outlier_count=n_docs,
            insufficient_data=True,
            message="At least 5 feedback records are required for NMF topic modeling.",
        )

    cleaned = [preprocess_for_classical_ml(t, remove_stopwords=True) for t in texts]
    # Keep non-empty texts safe
    safe_docs = [c if c.strip() else "feedback" for c in cleaned]

    effective_topics = max(2, min(n_topics, n_docs // 2, 12))
    min_df = 2 if n_docs >= 20 else 1

    try:
        vectorizer = TfidfVectorizer(
            max_features=3000,
            min_df=min_df,
            ngram_range=(1, 2),
        )
        tfidf = vectorizer.fit_transform(safe_docs)
        if tfidf.shape[1] < 2:
            return TopicResult(
                method="nmf",
                assignments=[-1] * n_docs,
                topics=[],
                outlier_count=n_docs,
                insufficient_data=True,
                message="Insufficient vocabulary diversity to extract NMF topics.",
            )
        effective_topics = min(effective_topics, tfidf.shape[1])
        nmf = NMF(
            n_components=effective_topics,
            random_state=random_state,
            init="nndsvda",
            max_iter=400,
        )
        doc_topic = nmf.fit_transform(tfidf)
        feature_names = vectorizer.get_feature_names_out()

        assignments: list[int] = []
        for row in doc_topic:
            if float(np.max(row)) <= 1e-6:
                assignments.append(-1)
            else:
                assignments.append(int(np.argmax(row)))

        keywords_map: dict[int, list[str]] = {}
        for tid in range(effective_topics):
            weights = nmf.components_[tid]
            top_indices = np.argsort(-weights)[:top_n_words]
            keywords_map[tid] = [str(feature_names[i]) for i in top_indices]

        summaries = _summarize_topics(
            texts=texts,
            assignments=assignments,
            keywords_map=keywords_map,
            sentiments=sentiments,
        )
        outlier_count = sum(1 for a in assignments if a == -1)
        return TopicResult(
            method="nmf",
            assignments=assignments,
            topics=summaries,
            outlier_count=outlier_count,
            insufficient_data=False,
            message=f"Extracted {len([s for s in summaries if not s['is_outlier']])} topics using TF-IDF + NMF.",
        )
    except Exception as exc:
        raise RuntimeError(f"NMF topic modeling failed: {exc}") from exc


def run_bertopic(
    texts: Sequence[str],
    embeddings: np.ndarray | None = None,
    sentiments: Sequence[str | None] | None = None,
    min_topic_size: int | None = None,
    min_records: int = 15,
    random_state: int = 42,
) -> TopicResult:
    """Discover topics using BERTopic with scikit-learn HDBSCAN compatibility."""
    n_docs = len(texts)
    if n_docs < min_records:
        return TopicResult(
            method="bertopic",
            assignments=[-1] * n_docs,
            topics=[],
            outlier_count=n_docs,
            insufficient_data=True,
            message=(
                f"BERTopic requires at least {min_records} records for stable semantic clustering "
                f"(received {n_docs}). Add more feedback or switch to TF-IDF + NMF."
            ),
        )

    if embeddings is None or embeddings.shape[0] != n_docs:
        raise ValueError("Precomputed embeddings matching len(texts) are required for BERTopic.")

    try:
        from bertopic import BERTopic
        from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
        from umap import UMAP
    except ImportError as exc:
        raise RuntimeError(
            f"BERTopic dependencies are missing ({exc}). "
            "Install `bertopic` and `umap-learn` or select the NMF topic modeling method."
        ) from exc

    # Adaptive parameters for small vs medium datasets
    eff_min_topic = min_topic_size or max(3, min(10, n_docs // 18))
    eff_neighbors = max(3, min(15, n_docs // 4))
    eff_components = max(2, min(5, n_docs - 2))

    umap_model = UMAP(
        n_neighbors=eff_neighbors,
        n_components=eff_components,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
    )
    hdbscan_model = SklearnHDBSCAN(
        min_cluster_size=eff_min_topic,
        min_samples=max(2, eff_min_topic // 2),
        metric="euclidean",
        cluster_selection_method="eom",
    )
    vectorizer_model = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1 if n_docs < 40 else 2,
    )

    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        calculate_probabilities=False,
        verbose=False,
    )

    raw_topics, _ = topic_model.fit_transform(list(texts), embeddings=embeddings)
    assignments = [int(t) for t in raw_topics]

    keywords_map: dict[int, list[str]] = {}
    for tid in sorted(set(assignments)):
        if tid == -1:
            keywords_map[-1] = []
        else:
            words_scores = topic_model.get_topic(tid) or []
            keywords_map[tid] = [str(w) for w, _ in words_scores[:8]]

    summaries = _summarize_topics(
        texts=texts,
        assignments=assignments,
        keywords_map=keywords_map,
        sentiments=sentiments,
    )
    non_outliers = [s for s in summaries if not s["is_outlier"]]
    outlier_count = sum(1 for a in assignments if a == -1)

    return TopicResult(
        method="bertopic",
        assignments=assignments,
        topics=summaries,
        outlier_count=outlier_count,
        insufficient_data=False,
        message=(
            f"Discovered {len(non_outliers)} semantic topic(s) via BERTopic "
            f"({outlier_count} outlier record(s))."
        ),
    )


def run_topic_modeling(
    texts: Sequence[str],
    method: Literal["bertopic", "nmf"] = "bertopic",
    embeddings: np.ndarray | None = None,
    sentiments: Sequence[str | None] | None = None,
    n_topics: int = 6,
    min_records_bertopic: int = 15,
    random_state: int = 42,
) -> TopicResult:
    """Dispatch topic modeling to BERTopic or TF-IDF + NMF."""
    if method == "nmf":
        return run_nmf_topics(
            texts=texts,
            sentiments=sentiments,
            n_topics=n_topics,
            random_state=random_state,
        )
    if method == "bertopic":
        return run_bertopic(
            texts=texts,
            embeddings=embeddings,
            sentiments=sentiments,
            min_records=min_records_bertopic,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported topic modeling method: {method!r}")
