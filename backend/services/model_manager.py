"""Lazy-loading, cached manager for expensive ML/NLP engines."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from config import Settings
from ml.embeddings import EmbeddingEngine
from ml.priority_prediction import SupervisedPriorityClassifier
from ml.sentiment import ClassicalSentimentEngine, TransformerSentimentEngine

logger = logging.getLogger(__name__)


class ModelManager:
    """Thread-safe singleton cache for transformer, embedding, and classical ML models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._transformer: TransformerSentimentEngine | None = None
        self._embedder: EmbeddingEngine | None = None
        self._classical: dict[str, ClassicalSentimentEngine] = {}
        self._priority_clf: SupervisedPriorityClassifier | None = None

    def get_transformer_sentiment(self) -> TransformerSentimentEngine:
        with self._lock:
            if self._transformer is None:
                self._transformer = TransformerSentimentEngine(
                    model_name=self.settings.pulseai_sentiment_model,
                    max_length=self.settings.pulseai_max_seq_length,
                    batch_size=self.settings.pulseai_batch_size,
                )
            return self._transformer

    def get_embedder(self) -> EmbeddingEngine:
        with self._lock:
            if self._embedder is None:
                cache_path = self.settings.data_dir / "cache" / "embeddings_cache.npz"
                self._embedder = EmbeddingEngine(
                    model_name=self.settings.pulseai_embedding_model,
                    cache_path=cache_path,
                    batch_size=32,
                )
            return self._embedder

    def get_classical_sentiment(
        self,
        model_key: str = "logistic_regression",
        training_texts: list[str] | None = None,
        training_labels: list[str] | None = None,
    ) -> ClassicalSentimentEngine:
        with self._lock:
            if model_key in self._classical:
                return self._classical[model_key]

            saved_path: Path = self.settings.models_dir / f"sentiment_{model_key}.joblib"
            if saved_path.exists():
                try:
                    engine = ClassicalSentimentEngine.load(saved_path)
                    self._classical[model_key] = engine
                    return engine
                except Exception as exc:
                    logger.warning("Failed loading saved model %s: %s", saved_path, exc)

            if training_texts and training_labels and len(set(training_labels)) >= 2:
                engine = ClassicalSentimentEngine(
                    model_key=model_key,
                    random_state=self.settings.pulseai_random_seed,
                )
                engine.fit(training_texts, training_labels)
                self._classical[model_key] = engine
                return engine

            raise RuntimeError(
                f"Classical sentiment model '{model_key}' is not trained yet. "
                "Run `python scripts/train_models.py` or upload labeled feedback data."
            )

    def get_priority_classifier(
        self,
        training_texts: list[str] | None = None,
        training_labels: list[str] | None = None,
        uses_synthetic_labels: bool = False,
    ) -> SupervisedPriorityClassifier:
        with self._lock:
            if self._priority_clf is not None:
                return self._priority_clf
            saved_path: Path = self.settings.models_dir / "priority_classifier.joblib"
            if saved_path.exists():
                try:
                    clf = SupervisedPriorityClassifier.load(saved_path)
                    self._priority_clf = clf
                    return clf
                except Exception as exc:
                    logger.warning("Failed loading priority classifier %s: %s", saved_path, exc)
            if training_texts and training_labels and len(set(training_labels)) >= 2:
                clf = SupervisedPriorityClassifier(random_state=self.settings.pulseai_random_seed)
                clf.fit(training_texts, training_labels, uses_synthetic_labels=uses_synthetic_labels)
                self._priority_clf = clf
                return clf
            raise RuntimeError(
                "Supervised priority classifier is not trained yet. "
                "Run `python scripts/train_models.py` or upload labeled priority data."
            )

    def reset_classical_cache(self) -> None:
        with self._lock:
            self._classical.clear()
            self._priority_clf = None

    def status(self) -> dict[str, Any]:
        saved_classical = sorted(
            p.stem.replace("sentiment_", "")
            for p in self.settings.models_dir.glob("sentiment_*.joblib")
        ) if self.settings.models_dir.exists() else []
        prio_disk = (self.settings.models_dir / "priority_classifier.joblib").exists()
        return {
            "sentiment_model_name": self.settings.pulseai_sentiment_model,
            "transformer_loaded": bool(self._transformer and self._transformer.is_loaded),
            "embedding_model_name": self.settings.pulseai_embedding_model,
            "embedder_loaded": bool(self._embedder and self._embedder.is_loaded),
            "classical_models_cached": sorted(self._classical.keys()),
            "classical_models_on_disk": saved_classical,
            "priority_model_on_disk": prio_disk,
            "priority_model_uses_synthetic_labels": (
                self._priority_clf.uses_synthetic_labels if self._priority_clf is not None else None
            ),
        }
