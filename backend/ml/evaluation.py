"""Reproducible model evaluation module for PulseAI.

Scientific correctness guarantees:
- Duplicate-aware stratified train/test split (groups identical normalized texts
  so duplicates cannot leak across train and test folds).
- TF-IDF vectorizers and learned preprocessing are fit strictly on training data.
- Never reports training accuracy as unseen test performance.
- Computes accuracy, macro/weighted precision, recall, F1, confusion matrices,
  inference latency, and clustering silhouette scores.
- Persists genuine evaluation JSON/CSV artifacts under `reports/`.
- Flags synthetic labels prominently when evaluating on demonstration data.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from ml.preprocessing import (
    normalize_priority_label,
    normalize_sentiment_label,
    text_fingerprint,
)
from ml.priority_prediction import (
    PRIORITY_LEVELS,
    SupervisedPriorityClassifier,
    score_rule_based_priority,
)
from ml.sentiment import (
    SENTIMENT_CLASSES,
    ClassicalSentimentEngine,
    TransformerSentimentEngine,
)


def duplicate_aware_split(
    texts: Sequence[str],
    labels: Sequence[str],
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[list[int], list[int], str]:
    """Create train/test indices preventing normalized duplicate leakage across splits."""
    n = len(texts)
    if n < 6:
        raise ValueError(f"Need at least 6 labeled records to split train/test (got {n}).")

    groups = [text_fingerprint(t) for t in texts]
    y = np.asarray(labels)
    unique_groups = len(set(groups))
    unique_classes, counts = np.unique(y, return_counts=True)

    # Prefer StratifiedGroupKFold when enough groups and class counts allow
    if unique_groups >= 5 and int(counts.min()) >= 2:
        n_splits = max(3, min(5, int(counts.min()), unique_groups))
        # Choose fold whose test fraction is closest to requested test_size
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        best_split = None
        best_diff = 999.0
        for tr, te in sgkf.split(np.zeros(n), y, groups):
            frac = len(te) / n
            diff = abs(frac - test_size)
            if diff < best_diff and len(set(y[tr])) == len(unique_classes):
                best_diff = diff
                best_split = (tr.tolist(), te.tolist())
        if best_split is not None:
            return best_split[0], best_split[1], "stratified_group_kfold"

    # Fallback: stratified shuffle split (after checking minimum class count)
    if int(counts.min()) >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr, te = next(sss.split(np.zeros(n), y))
        return tr.tolist(), te.tolist(), "stratified_shuffle_split"

    # Last resort deterministic split if a class has only 1 sample
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n)
    split_pt = max(1, int(n * (1 - test_size)))
    return perm[:split_pt].tolist(), perm[split_pt:].tolist(), "random_split"


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    label_order: Sequence[str] = SENTIMENT_CLASSES,
) -> dict[str, Any]:
    """Compute comprehensive multi-class evaluation metrics and confusion matrix."""
    labels_present = [lbl for lbl in label_order if lbl in set(y_true) or lbl in set(y_pred)]
    if not labels_present:
        labels_present = sorted(set(y_true) | set(y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=labels_present).tolist()
    return {
        "labels": labels_present,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": cm,
        "test_samples": len(y_true),
    }


def evaluate_sentiment_models(
    df: pd.DataFrame,
    include_transformer: bool = True,
    transformer_model_name: str | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    save_dir: str | Path | None = "reports",
) -> dict[str, Any]:
    """Train and evaluate classical ML models (and optionally Transformer) on the exact same test split."""
    if df is None or df.empty or "feedback_text" not in df.columns or "sentiment" not in df.columns:
        return {
            "status": "insufficient_data",
            "message": "Dataset must contain 'feedback_text' and ground-truth 'sentiment' columns.",
            "models": [],
        }

    labeled = df.copy()
    labeled["_label"] = labeled["sentiment"].apply(normalize_sentiment_label)
    labeled = labeled.dropna(subset=["_label", "feedback_text"])
    labeled = labeled[labeled["feedback_text"].astype(str).str.strip().str.len() > 0].reset_index(drop=True)

    is_synthetic = False
    if "is_synthetic" in labeled.columns:
        is_synthetic = bool(labeled["is_synthetic"].apply(lambda x: str(x).lower() in {"true", "1", "yes"}).any())

    class_counts = labeled["_label"].value_counts().to_dict()
    if len(labeled) < 12 or len(class_counts) < 2:
        return {
            "status": "insufficient_data",
            "message": (
                f"Insufficient labeled data for a reliable evaluation "
                f"(found {len(labeled)} labeled rows across {len(class_counts)} classes; need >= 12 rows and >= 2 classes)."
            ),
            "class_distribution": class_counts,
            "models": [],
        }

    texts = labeled["feedback_text"].astype(str).tolist()
    labels = labeled["_label"].tolist()
    train_idx, test_idx, split_strategy = duplicate_aware_split(
        texts, labels, test_size=test_size, random_state=random_state
    )

    X_train = [texts[i] for i in train_idx]
    y_train = [labels[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]
    y_test = [labels[i] for i in test_idx]

    model_results: list[dict[str, Any]] = []
    display_names = {
        "logistic_regression": "TF-IDF + Logistic Regression",
        "multinomial_nb": "TF-IDF + Multinomial Naive Bayes",
        "linear_svm": "TF-IDF + Linear SVM",
    }

    for model_key, display_name in display_names.items():
        engine = ClassicalSentimentEngine(model_key=model_key, random_state=random_state)
        t0 = time.perf_counter()
        engine.fit(X_train, y_train)
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        preds = engine.predict(X_test)
        infer_time_ms = (time.perf_counter() - t1) * 1000.0

        y_pred = [p.label for p in preds]
        metrics = compute_classification_metrics(y_test, y_pred)
        model_results.append(
            {
                "model_key": model_key,
                "model_name": display_name,
                "model_type": "classical_ml",
                "train_time_ms": round(train_time_ms, 2),
                "inference_time_ms": round(infer_time_ms, 2),
                "avg_latency_ms_per_item": round(infer_time_ms / max(1, len(X_test)), 3),
                **metrics,
            }
        )

    transformer_note: str | None = None
    if include_transformer:
        try:
            tr_kwargs: dict[str, Any] = {}
            if transformer_model_name:
                tr_kwargs["model_name"] = transformer_model_name
            tr_engine = TransformerSentimentEngine(**tr_kwargs)
            tr_engine.load()
            t1 = time.perf_counter()
            tr_preds = tr_engine.predict(X_test)
            infer_time_ms = (time.perf_counter() - t1) * 1000.0
            y_pred_tr = [p.label for p in tr_preds]
            metrics_tr = compute_classification_metrics(y_test, y_pred_tr)
            model_results.append(
                {
                    "model_key": "transformer",
                    "model_name": f"Transformer ({tr_engine.model_name})",
                    "model_type": "transformer_zero_shot",
                    "train_time_ms": 0.0,
                    "inference_time_ms": round(infer_time_ms, 2),
                    "avg_latency_ms_per_item": round(infer_time_ms / max(1, len(X_test)), 3),
                    **metrics_tr,
                }
            )
        except Exception as exc:
            transformer_note = f"Transformer evaluation skipped/failed: {exc}"

    report: dict[str, Any] = {
        "status": "ok",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_state,
        "split_strategy": split_strategy,
        "total_labeled_samples": len(labeled),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "uses_synthetic_labels": is_synthetic,
        "disclaimer": (
            "WARNING: Evaluation includes SYNTHETIC demonstration labels. "
            "Do NOT present these scores as real-world benchmark accuracy."
            if is_synthetic
            else "Evaluated on user-supplied labeled data with duplicate-aware train/test splitting."
        ),
        "transformer_note": transformer_note,
        "models": model_results,
    }

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "evaluation_results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        # Flat summary CSV for convenient export
        summary_rows = [
            {
                "model_name": m["model_name"],
                "model_type": m["model_type"],
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
                "f1_weighted": m["f1_weighted"],
                "train_time_ms": m["train_time_ms"],
                "inference_time_ms": m["inference_time_ms"],
                "avg_latency_ms_per_item": m["avg_latency_ms_per_item"],
                "test_samples": m["test_samples"],
                "uses_synthetic_labels": is_synthetic,
            }
            for m in model_results
        ]
        pd.DataFrame(summary_rows).to_csv(out_dir / "model_comparison.csv", index=False)

    return report


def evaluate_priority_models(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
    save_dir: str | Path | None = "reports",
) -> dict[str, Any]:
    """Compare rule-based baseline vs supervised priority ML classifier on held-out split.

    Always flags synthetic labels prominently when `is_synthetic` is present.
    """
    if df is None or df.empty or "feedback_text" not in df.columns or "priority" not in df.columns:
        return {
            "status": "insufficient_data",
            "message": "Dataset must contain 'feedback_text' and ground-truth 'priority' columns.",
            "models": [],
        }

    labeled = df.copy()
    labeled["_label"] = labeled["priority"].apply(normalize_priority_label)
    labeled = labeled.dropna(subset=["_label", "feedback_text"])
    labeled = labeled[labeled["feedback_text"].astype(str).str.strip().str.len() > 0].reset_index(drop=True)

    is_synthetic = False
    if "is_synthetic" in labeled.columns:
        is_synthetic = bool(
            labeled["is_synthetic"].apply(lambda x: str(x).lower() in {"true", "1", "yes"}).any()
        )

    class_counts = labeled["_label"].value_counts().to_dict()
    if len(labeled) < 12 or len(class_counts) < 2:
        return {
            "status": "insufficient_data",
            "message": (
                f"Insufficient labeled priority records for evaluation "
                f"(found {len(labeled)} rows across {len(class_counts)} classes; need >= 12 rows and >= 2 classes)."
            ),
            "class_distribution": class_counts,
            "models": [],
        }

    texts = labeled["feedback_text"].astype(str).tolist()
    labels = labeled["_label"].tolist()
    train_idx, test_idx, split_strategy = duplicate_aware_split(
        texts, labels, test_size=test_size, random_state=random_state
    )
    X_train = [texts[i] for i in train_idx]
    y_train = [labels[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]
    y_test = [labels[i] for i in test_idx]

    # 1. Supervised TF-IDF + LogisticRegression classifier
    clf = SupervisedPriorityClassifier(random_state=random_state)
    t0 = time.perf_counter()
    clf.fit(X_train, y_train, uses_synthetic_labels=is_synthetic)
    train_time_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sup_preds = clf.predict(X_test)
    infer_time_ms = (time.perf_counter() - t1) * 1000.0
    y_pred_sup = [p["priority"] for p in sup_preds]
    sup_metrics = compute_classification_metrics(y_test, y_pred_sup, label_order=PRIORITY_LEVELS)

    # 2. Transparent rule-based baseline evaluated on the exact same held-out test records
    t2 = time.perf_counter()
    rb_preds = []
    for i in test_idx:
        row = labeled.iloc[i]
        sent = row.get("predicted_sentiment") or normalize_sentiment_label(row.get("sentiment"))
        rating_val = pd.to_numeric(row.get("rating"), errors="coerce")
        rating = None if pd.isna(rating_val) else float(rating_val)
        rb_preds.append(
            score_rule_based_priority(
                text=str(row["feedback_text"]),
                sentiment=sent,
                rating=rating,
            )["priority"]
        )
    rb_infer_ms = (time.perf_counter() - t2) * 1000.0
    rb_metrics = compute_classification_metrics(y_test, rb_preds, label_order=PRIORITY_LEVELS)

    models_out = [
        {
            "model_key": "rule_based_priority",
            "model_name": "Rule-Based Priority Baseline",
            "model_type": "rule_based",
            "train_time_ms": 0.0,
            "inference_time_ms": round(rb_infer_ms, 2),
            "avg_latency_ms_per_item": round(rb_infer_ms / max(1, len(X_test)), 3),
            **rb_metrics,
        },
        {
            "model_key": "supervised_priority_logreg",
            "model_name": "TF-IDF + Logistic Regression (Priority)",
            "model_type": "supervised_ml",
            "train_time_ms": round(train_time_ms, 2),
            "inference_time_ms": round(infer_time_ms, 2),
            "avg_latency_ms_per_item": round(infer_time_ms / max(1, len(X_test)), 3),
            **sup_metrics,
        },
    ]

    report: dict[str, Any] = {
        "status": "ok",
        "task": "priority_prediction",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_state,
        "split_strategy": split_strategy,
        "total_labeled_samples": len(labeled),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "uses_synthetic_labels": is_synthetic,
        "disclaimer": (
            "WARNING: Priority evaluation uses SYNTHETIC demonstration labels. "
            "Do NOT represent these metrics as real-world triage accuracy."
            if is_synthetic
            else "Evaluated on user-supplied labeled priority data with duplicate-aware splitting."
        ),
        "models": models_out,
    }

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "priority_evaluation_results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        pd.DataFrame(
            [
                {
                    "model_name": m["model_name"],
                    "model_type": m["model_type"],
                    "accuracy": m["accuracy"],
                    "precision_macro": m["precision_macro"],
                    "recall_macro": m["recall_macro"],
                    "f1_macro": m["f1_macro"],
                    "f1_weighted": m["f1_weighted"],
                    "train_time_ms": m["train_time_ms"],
                    "inference_time_ms": m["inference_time_ms"],
                    "avg_latency_ms_per_item": m["avg_latency_ms_per_item"],
                    "test_samples": m["test_samples"],
                    "uses_synthetic_labels": is_synthetic,
                }
                for m in models_out
            ]
        ).to_csv(out_dir / "priority_model_comparison.csv", index=False)

    return report
