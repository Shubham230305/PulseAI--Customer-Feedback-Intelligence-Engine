"""Run reproducible model evaluation and save reports under `reports/`.

Usage:
    python scripts/evaluate_models.py
    python scripts/evaluate_models.py --include-transformer
    python scripts/evaluate_models.py --data data/my_real_labeled_data.csv --include-transformer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from config import get_settings
from ml.evaluation import evaluate_priority_models, evaluate_sentiment_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PulseAI sentiment models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT_DIR / "data" / "sample_feedback.csv",
        help="Path to labeled CSV containing feedback_text and sentiment columns.",
    )
    parser.add_argument(
        "--include-transformer",
        action="store_true",
        help="Also benchmark the pretrained Hugging Face 3-class transformer on the exact same test split.",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data}")

    df = pd.read_csv(args.data)
    report = evaluate_sentiment_models(
        df=df,
        include_transformer=args.include_transformer,
        transformer_model_name=settings.pulseai_sentiment_model,
        test_size=args.test_size,
        random_state=args.seed,
        save_dir=settings.reports_dir,
    )

    if report.get("status") != "ok":
        print(f"[INSUFFICIENT DATA] {report.get('message')}")
        return

    print(f"Split strategy : {report['split_strategy']} (seed={report['random_seed']})")
    print(f"Train / Test   : {report['train_samples']} / {report['test_samples']}")
    print(f"Synthetic data : {report['uses_synthetic_labels']}")
    print(f"Disclaimer     : {report['disclaimer']}")
    if report.get("transformer_note"):
        print(f"Note           : {report['transformer_note']}")
    print("-" * 78)
    print(f"{'Model':<46} {'Acc':>6} {'MacF1':>6} {'WgtF1':>6} {'ms/item':>8}")
    print("-" * 78)
    for m in report["models"]:
        print(
            f"{m['model_name'][:45]:<46} "
            f"{m['accuracy']:>6.3f} "
            f"{m['f1_macro']:>6.3f} "
            f"{m['f1_weighted']:>6.3f} "
            f"{m['avg_latency_ms_per_item']:>8.3f}"
        )
    print("-" * 78)
    print(f"Saved JSON & CSV reports to {settings.reports_dir}")

    # Also evaluate priority prediction (rule-based baseline vs supervised ML)
    prio_report = evaluate_priority_models(
        df=df,
        test_size=args.test_size,
        random_state=args.seed,
        save_dir=settings.reports_dir,
    )
    print("\n=== Priority Prediction Evaluation ===")
    if prio_report.get("status") != "ok":
        print(f"[INSUFFICIENT DATA] {prio_report.get('message')}")
        return
    print(f"Split strategy : {prio_report['split_strategy']} (seed={prio_report['random_seed']})")
    print(f"Train / Test   : {prio_report['train_samples']} / {prio_report['test_samples']}")
    print(f"Synthetic data : {prio_report['uses_synthetic_labels']}")
    print(f"Disclaimer     : {prio_report['disclaimer']}")
    print("-" * 78)
    print(f"{'Model':<46} {'Acc':>6} {'MacF1':>6} {'WgtF1':>6} {'ms/item':>8}")
    print("-" * 78)
    for m in prio_report["models"]:
        print(
            f"{m['model_name'][:45]:<46} "
            f"{m['accuracy']:>6.3f} "
            f"{m['f1_macro']:>6.3f} "
            f"{m['f1_weighted']:>6.3f} "
            f"{m['avg_latency_ms_per_item']:>8.3f}"
        )
    print("-" * 78)


if __name__ == "__main__":
    main()
