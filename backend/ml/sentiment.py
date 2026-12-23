"""Sentiment classification engine for PulseAI.

Implements two complementary approaches:
1. Traditional Machine Learning (TF-IDF + Logistic Regression, Multinomial NB,
   and Linear Support Vector Machine / LinearSVC with calibrated probabilities).
2. Pretrained 3-class BERT-family Transformer sentiment analysis using Hugging Face
   (default: `cardiffnlp/twitter-roberta-base-sentiment-latest`).

Important scientific guarantee:
- The transformer wrapper strictly verifies that the loaded model genuinely outputs
  all three sentiment classes (Negative, Neutral, Positive). Binary models are
  rejected instead of artificially fabricating a Neutral class.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.preprocessing import preprocess_for_classical_ml, preprocess_for_transformer

logger = logging.getLogger(__name__)

SENTIMENT_CLASSES: tuple[str, ...] = ("Negative", "Neutral", "Positive")
DEFAULT_TRANSFORMER_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

_LABEL_ALIASES: dict[str, str] = {
    "negative": "Negative",
    "neg": "Negative",
    "label_0": "Negative",  # Used by cardiffnlp 3-class models when unlabeled
    "neutral": "Neutral",
    "neu": "Neutral",
    "label_1": "Neutral",
    "positive": "Positive",
    "pos": "Positive",
    "label_2": "Positive",
}


@dataclass
class SentimentPrediction:
    """Structured sentiment prediction for one feedback text."""

    label: str
    confidence: float
    scores: dict[str, float]
    model_name: str
    model_type: str  # "transformer" or "classical_ml"

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "scores": {k: round(float(v), 4) for k, v in self.scores.items()},
            "model_name": self.model_name,
            "model_type": self.model_type,
        }


def build_classical_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Create unfitted sklearn TF-IDF + classifier pipelines.

    Fitting happens strictly on training splits inside training/evaluation code
    to avoid data leakage.
    """
    vectorizer_params = dict(
        ngram_range=(1, 2),
        min_df=1,
        max_features=10000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_params)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "multinomial_nb": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_params)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_params)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(
                            class_weight="balanced",
                            random_state=random_state,
                            max_iter=2000,
                        ),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
    }


class ClassicalSentimentEngine:
    """Wrapper for training, persisting, loading, and predicting with classical ML models."""

    def __init__(self, model_key: str = "logistic_regression", random_state: int = 42) -> None:
        self.model_key = model_key
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.classes_: list[str] = []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "ClassicalSentimentEngine":
        pipelines = build_classical_pipelines(random_state=self.random_state)
        if self.model_key not in pipelines:
            raise ValueError(
                f"Unknown classical model '{self.model_key}'. Choose from {list(pipelines)}."
            )
        cleaned = [preprocess_for_classical_ml(t) for t in texts]
        label_list = list(labels)
        unique_classes = sorted(set(label_list))
        if len(unique_classes) < 2:
            raise ValueError(
                f"Need at least 2 sentiment classes to train '{self.model_key}', found {unique_classes}."
            )
        pipe = pipelines[self.model_key]
        # Adjust CalibratedClassifierCV folds safely if a class has fewer than 3 training samples
        if self.model_key == "linear_svm":
            min_count = min(label_list.count(c) for c in unique_classes)
            if min_count < 3:
                cv_folds = max(2, min_count) if min_count >= 2 else None
                if cv_folds is None:
                    pipe = Pipeline(
                        [
                            ("tfidf", pipe.named_steps["tfidf"]),
                            ("clf", LinearSVC(class_weight="balanced", random_state=self.random_state)),
                        ]
                    )
                else:
                    pipe = Pipeline(
                        [
                            ("tfidf", pipe.named_steps["tfidf"]),
                            (
                                "clf",
                                CalibratedClassifierCV(
                                    LinearSVC(class_weight="balanced", random_state=self.random_state),
                                    cv=cv_folds,
                                    method="sigmoid",
                                ),
                            ),
                        ]
                    )
        pipe.fit(cleaned, label_list)
        self.pipeline = pipe
        self.classes_ = [str(c) for c in pipe.classes_]
        return self

    def predict(self, texts: Sequence[str]) -> list[SentimentPrediction]:
        if self.pipeline is None:
            raise RuntimeError(f"Classical model '{self.model_key}' is not trained or loaded.")
        if not texts:
            return []
        cleaned = [preprocess_for_classical_ml(t) for t in texts]
        preds = self.pipeline.predict(cleaned)
        has_proba = hasattr(self.pipeline, "predict_proba")
        probs = self.pipeline.predict_proba(cleaned) if has_proba else None

        results: list[SentimentPrediction] = []
        for idx, pred_label in enumerate(preds):
            if probs is not None:
                row_probs = probs[idx]
                scores = {str(cls): float(row_probs[i]) for i, cls in enumerate(self.classes_)}
                confidence = float(max(row_probs))
            else:
                scores = {cls: (1.0 if cls == str(pred_label) else 0.0) for cls in self.classes_}
                confidence = 1.0
            results.append(
                SentimentPrediction(
                    label=str(pred_label),
                    confidence=confidence,
                    scores=scores,
                    model_name=self.model_key,
                    model_type="classical_ml",
                )
            )
        return results

    def save(self, path: str | Path) -> Path:
        if self.pipeline is None:
            raise RuntimeError("Cannot save an unfitted ClassicalSentimentEngine.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_key": self.model_key,
                "random_state": self.random_state,
                "classes_": self.classes_,
                "pipeline": self.pipeline,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ClassicalSentimentEngine":
        payload = joblib.load(Path(path))
        engine = cls(model_key=payload["model_key"], random_state=payload.get("random_state", 42))
        engine.pipeline = payload["pipeline"]
        engine.classes_ = list(payload["classes_"])
        return engine


def _canonicalize_model_labels(id2label: dict[int, str]) -> dict[int, str]:
    """Validate that a Hugging Face model genuinely supports 3-class sentiment."""
    mapped: dict[int, str] = {}
    for idx, raw_label in id2label.items():
        key = str(raw_label).strip().lower()
        if key in _LABEL_ALIASES:
            mapped[int(idx)] = _LABEL_ALIASES[key]
        else:
            mapped[int(idx)] = str(raw_label).strip().title()

    unique_mapped = set(mapped.values())
    required = set(SENTIMENT_CLASSES)
    if not required.issubset(unique_mapped):
        raise ValueError(
            f"Transformer model id2label {id2label} maps to {sorted(unique_mapped)}, "
            f"which does not genuinely support all 3 required classes {sorted(required)}. "
            "Binary-to-3-class conversion is intentionally disallowed."
        )
    return mapped


class TransformerSentimentEngine:
    """Lazy-loading, CPU-friendly batched 3-class Hugging Face sentiment classifier."""

    def __init__(
        self,
        model_name: str = DEFAULT_TRANSFORMER_MODEL,
        max_length: int = 256,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_map: dict[int, str] = {}
        self._torch: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> "TransformerSentimentEngine":
        """Load tokenizer and model lazily onto CPU."""
        if self.is_loaded:
            return self
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            logger.info("Loading sentiment transformer: %s", self.model_name)
            start = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            model.eval()
            label_map = _canonicalize_model_labels(model.config.id2label)

            self._torch = torch
            self._tokenizer = tokenizer
            self._model = model
            self._label_map = label_map
            logger.info(
                "Loaded %s in %.2fs (labels: %s)",
                self.model_name,
                time.perf_counter() - start,
                label_map,
            )
            return self
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load transformer sentiment model '{self.model_name}'. "
                "Ensure internet access on first run or run `python scripts/download_models.py`. "
                f"Original error: {exc}"
            ) from exc

    def predict(self, texts: Sequence[str]) -> list[SentimentPrediction]:
        if not texts:
            return []
        self.load()
        torch = self._torch
        prepared = [preprocess_for_transformer(t) for t in texts]
        results: list[SentimentPrediction] = []

        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start : start + self.batch_size]
            # Handle empty strings cleanly without breaking tokenizer
            safe_batch = [b if b else " " for b in batch]
            encoded = self._tokenizer(
                safe_batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**encoded).logits
                probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()

            for row_idx, row_probs in enumerate(probs):
                if not batch[row_idx]:
                    results.append(
                        SentimentPrediction(
                            label="Neutral",
                            confidence=0.0,
                            scores={"Negative": 0.0, "Neutral": 1.0, "Positive": 0.0},
                            model_name=self.model_name,
                            model_type="transformer",
                        )
                    )
                    continue
                scores = {
                    self._label_map[i]: float(row_probs[i])
                    for i in range(len(row_probs))
                }
                best_label = max(scores, key=scores.get)  # type: ignore[arg-type]
                results.append(
                    SentimentPrediction(
                        label=best_label,
                        confidence=scores[best_label],
                        scores=scores,
                        model_name=self.model_name,
                        model_type="transformer",
                    )
                )
        return results
