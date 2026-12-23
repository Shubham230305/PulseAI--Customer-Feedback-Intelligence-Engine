"""Train and persist classical ML sentiment models (TF-IDF + LogReg, MultinomialNB, LinearSVC).

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --data data/my_labeled_feedback.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from ml.preprocessing import validate_and_prepare_dataframe
from ml.priority_prediction import SupervisedPriorityClassifier
from ml.sentiment import ClassicalSentimentEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PulseAI classical ML sentiment models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT_DIR / "data" / "sample_feedback.csv",
        help="Path to labeled CSV containing feedback_text and sentiment columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "models",
        help="Directory to save trained .joblib model pipelines.",
    )
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Training dataset not found: {args.data}")

    raw_df = pd.read_csv(args.data)
    df, report = validate_and_prepare_dataframe(raw_df, is_synthetic_default=False)
    if not report.is_valid:
        raise ValueError(f"Invalid dataset: {report.errors}")

    labeled = df.dropna(subset=["sentiment"]).copy()
    if len(labeled) < 10 or labeled["sentiment"].nunique() < 2:
        raise ValueError("Need at least 10 labeled rows across >=2 sentiment classes.")

    is_synth = bool(labeled["is_synthetic"].any())
    if is_synth:
        print("[NOTICE] Training on dataset that includes SYNTHETIC demonstration labels.")

    texts = labeled["feedback_text"].tolist()
    labels = labeled["sentiment"].tolist()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for model_key in ("logistic_regression", "multinomial_nb", "linear_svm"):
        engine = ClassicalSentimentEngine(model_key=model_key, random_state=42)
        engine.fit(texts, labels)
        out_path = engine.save(args.output_dir / f"sentiment_{model_key}.joblib")
        print(f"Saved {model_key} -> {out_path} (classes: {engine.classes_})")

    # Optional: train supervised priority classifier when labeled priority data exists
    prio_labeled = df.dropna(subset=["priority"]).copy()
    if len(prio_labeled) >= 12 and prio_labeled["priority"].nunique() >= 2:
        prio_synth = bool(prio_labeled["is_synthetic"].any())
        if prio_synth:
            print("[NOTICE] Training supervised priority model on SYNTHETIC demonstration labels.")
        prio_clf = SupervisedPriorityClassifier(random_state=42)
        prio_clf.fit(
            prio_labeled["feedback_text"].tolist(),
            prio_labeled["priority"].tolist(),
            uses_synthetic_labels=prio_synth,
        )
        prio_path = prio_clf.save(args.output_dir / "priority_classifier.joblib")
        print(f"Saved priority_classifier -> {prio_path} (classes: {prio_clf.classes_}, synthetic={prio_synth})")
    else:
        print("[SKIP] Insufficient labeled priority rows to train supervised priority model.")


if __name__ == "__main__":
    main()
