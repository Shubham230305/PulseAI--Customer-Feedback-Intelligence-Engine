"""Pre-download lightweight pretrained Hugging Face models for offline/fast CPU startup.

Downloads:
1. 3-class sentiment transformer (default: cardiffnlp/twitter-roberta-base-sentiment-latest)
2. Sentence embedding model (default: sentence-transformers/all-MiniLM-L6-v2)
3. Optional NLTK stopwords & wordnet corpora
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_settings


def main() -> None:
    settings = get_settings()
    print("=== PulseAI Model Download Helper ===")

    # 1. NLTK lightweight resources (optional; module has built-in fallbacks)
    try:
        import nltk

        for pkg in ("stopwords", "wordnet", "omw-1.4"):
            print(f"Downloading NLTK corpus: {pkg} ...")
            nltk.download(pkg, quiet=True)
        print("[OK] NLTK corpora ready.")
    except Exception as exc:
        print(f"[WARN] NLTK download skipped: {exc}")

    # 2. Pretrained 3-class sentiment transformer
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        print(f"Downloading sentiment model: {settings.pulseai_sentiment_model} ...")
        AutoTokenizer.from_pretrained(settings.pulseai_sentiment_model)
        model = AutoModelForSequenceClassification.from_pretrained(settings.pulseai_sentiment_model)
        print(f"[OK] Sentiment model cached (id2label={model.config.id2label}).")
    except Exception as exc:
        print(f"[ERROR] Could not download sentiment transformer: {exc}")

    # 3. SentenceTransformer embedding model
    try:
        from sentence_transformers import SentenceTransformer

        print(f"Downloading embedding model: {settings.pulseai_embedding_model} ...")
        SentenceTransformer(settings.pulseai_embedding_model, device="cpu")
        print("[OK] Embedding model cached.")
    except Exception as exc:
        print(f"[ERROR] Could not download embedding model: {exc}")


if __name__ == "__main__":
    main()
