"""Reusable text preprocessing and CSV validation module for PulseAI.

Maintains separate preprocessing strategies for:
1. Transformer-based models (minimal cleaning; preserves punctuation, casing,
   and negation so pretrained subword tokenizers keep full context).
2. Traditional ML models (lowercasing, optional stopword removal with negation
   preservation, optional lemmatization, light punctuation stripping).

Original `feedback_text` is always preserved for visualization and inspection.
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

# Regex patterns compiled once for speed
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_WHITESPACE_RE = re.compile(r"\s+")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NON_WORD_RE = re.compile(r"[^a-z0-9\s'!?-]")
_TOKEN_RE = re.compile(r"[a-z0-9']+")

# Negation tokens that MUST be kept for sentiment-sensitive tasks
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "none",
        "nobody",
        "nothing",
        "nowhere",
        "neither",
        "hardly",
        "scarcely",
        "barely",
        "without",
        "cannot",
        "can't",
        "cant",
        "won't",
        "wont",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "didn't",
        "didnt",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "wasn't",
        "wasnt",
        "weren't",
        "werent",
        "haven't",
        "havent",
        "hasn't",
        "hasnt",
        "hadn't",
        "wouldn't",
        "couldn't",
        "shouldn't",
        "ain't",
    }
)

# Built-in fallback English stopwords (used if NLTK corpus is unavailable offline)
_FALLBACK_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
        "for", "from", "has", "have", "had", "he", "her", "hers", "him",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
        "me", "my", "of", "on", "or", "our", "ours", "she", "so", "some",
        "such", "than", "that", "the", "their", "theirs", "them", "then",
        "there", "these", "they", "this", "those", "to", "too", "up", "us",
        "very", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "would", "you", "your",
        "yours", "am", "do", "does", "did", "doing", "get", "got", "also",
    }
) - NEGATION_WORDS

EXPECTED_COLUMNS: tuple[str, ...] = (
    "feedback_id",
    "feedback_text",
    "date",
    "product",
    "category",
    "rating",
    "sentiment",
    "priority",
)

VALID_SENTIMENTS: dict[str, str] = {
    "positive": "Positive",
    "pos": "Positive",
    "negative": "Negative",
    "neg": "Negative",
    "neutral": "Neutral",
    "neu": "Neutral",
}

VALID_PRIORITIES: dict[str, str] = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "med": "Medium",
    "low": "Low",
}


def _load_stopwords() -> frozenset[str]:
    """Load NLTK English stopwords if available, always preserving negations."""
    try:
        from nltk.corpus import stopwords  # type: ignore

        words = set(stopwords.words("english"))
        return frozenset(words - NEGATION_WORDS)
    except Exception:
        return _FALLBACK_STOPWORDS


def _get_lemmatizer() -> Any | None:
    """Return an NLTK WordNetLemmatizer if corpora are ready, else None."""
    try:
        from nltk.stem import WordNetLemmatizer  # type: ignore

        lem = WordNetLemmatizer()
        # Probe once to ensure WordNet data exists locally
        lem.lemmatize("running")
        return lem
    except Exception:
        return None


@dataclass
class ValidationReport:
    """Summary of CSV/DataFrame schema validation and cleaning."""

    is_valid: bool
    total_rows_input: int = 0
    valid_rows_output: int = 0
    missing_text_dropped: int = 0
    duplicate_rows_detected: int = 0
    invalid_dates_count: int = 0
    invalid_ratings_count: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    present_columns: list[str] = field(default_factory=list)
    missing_optional_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_rows_input": self.total_rows_input,
            "valid_rows_output": self.valid_rows_output,
            "missing_text_dropped": self.missing_text_dropped,
            "duplicate_rows_detected": self.duplicate_rows_detected,
            "invalid_dates_count": self.invalid_dates_count,
            "invalid_ratings_count": self.invalid_ratings_count,
            "warnings": self.warnings,
            "errors": self.errors,
            "present_columns": self.present_columns,
            "missing_optional_columns": self.missing_optional_columns,
        }


def clean_text_base(text: Any) -> str:
    """Basic safe cleanup: decode HTML entities, strip tags/URLs/emails, normalize spaces."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text)
    s = html.unescape(s)
    s = _CTRL_CHARS_RE.sub(" ", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _EMAIL_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def preprocess_for_transformer(text: Any) -> str:
    """Light preprocessing suited for BERT/RoBERTa and Sentence Transformers.

    Keeps casing, punctuation, and negation intact because pretrained tokenizers
    rely on them for nuanced sentiment and semantic meaning.
    """
    return clean_text_base(text)


def preprocess_for_classical_ml(
    text: Any,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
    stopwords_set: frozenset[str] | None = None,
    lemmatizer: Any | None = None,
) -> str:
    """Preprocessing tailored for TF-IDF and traditional ML classifiers.

    Never removes negation words (e.g. 'not', 'never', "don't", 'without').
    """
    cleaned = clean_text_base(text).lower()
    if not cleaned:
        return ""
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not remove_stopwords and not lemmatize:
        return cleaned

    tokens = _TOKEN_RE.findall(cleaned)
    if remove_stopwords:
        sw = stopwords_set if stopwords_set is not None else _load_stopwords()
        tokens = [tok for tok in tokens if tok not in sw or tok in NEGATION_WORDS]

    if lemmatize:
        lem = lemmatizer if lemmatizer is not None else _get_lemmatizer()
        if lem is not None:
            tokens = [lem.lemmatize(tok) for tok in tokens]

    return " ".join(tokens).strip()


def preprocess_text(
    text: Any,
    strategy: Literal["transformer", "classical_ml"] = "transformer",
    remove_stopwords: bool = False,
    lemmatize: bool = False,
) -> str:
    """Unified entry point supporting either transformer or classical ML strategy."""
    if strategy == "transformer":
        return preprocess_for_transformer(text)
    if strategy == "classical_ml":
        return preprocess_for_classical_ml(
            text,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
        )
    raise ValueError(f"Unsupported preprocessing strategy: {strategy!r}")


def text_fingerprint(text: str) -> str:
    """Normalized SHA-256 fingerprint for exact/normalized duplicate detection."""
    norm = re.sub(r"[^a-z0-9]+", " ", clean_text_base(text).lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def normalize_date_value(value: Any) -> str | None:
    """Normalize diverse date strings into ISO `YYYY-MM-DD`, returning None if invalid."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() in {"nan", "nat", "none", "null"}:
        return None
    parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def normalize_sentiment_label(value: Any) -> str | None:
    """Normalize optional ground-truth sentiment labels to Positive/Neutral/Negative."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip().lower()
    return VALID_SENTIMENTS.get(s)


def normalize_priority_label(value: Any) -> str | None:
    """Normalize optional ground-truth priority labels to Critical/High/Medium/Low."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip().lower()
    return VALID_PRIORITIES.get(s)


def validate_and_prepare_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = False,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
    is_synthetic_default: bool = False,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate uploaded/loaded feedback data and enrich with preprocessed columns.

    Only `feedback_text` is mandatory. Original text is preserved in `feedback_text`.
    Adds: `text_transformer`, `text_classical`, `text_hash`, `is_duplicate`, `is_synthetic`.
    """
    report = ValidationReport(is_valid=True, total_rows_input=len(df))

    if df is None or len(df.columns) == 0:
        report.is_valid = False
        report.errors.append("Uploaded dataset is empty or has no readable columns.")
        return pd.DataFrame(), report

    # Normalize column headers safely (strip BOM/whitespace, lowercase)
    working = df.copy()
    working.columns = [
        str(c).replace("\ufeff", "").strip().lower().replace(" ", "_")
        for c in working.columns
    ]
    report.present_columns = list(working.columns)

    if "feedback_text" not in working.columns:
        report.is_valid = False
        report.errors.append(
            "Missing mandatory column 'feedback_text'. "
            "Please use the downloadable CSV template or rename your feedback column."
        )
        return pd.DataFrame(), report

    report.missing_optional_columns = [
        col for col in EXPECTED_COLUMNS if col != "feedback_text" and col not in working.columns
    ]
    if report.missing_optional_columns:
        report.warnings.append(
            f"Optional columns not provided (handled gracefully): "
            f"{', '.join(report.missing_optional_columns)}"
        )

    # Ensure required feedback_text values are strings & drop blank/missing texts
    working["feedback_text"] = working["feedback_text"].apply(
        lambda x: "" if (x is None or (isinstance(x, float) and pd.isna(x))) else str(x).strip()
    )
    empty_mask = working["feedback_text"].str.len() == 0
    report.missing_text_dropped = int(empty_mask.sum())
    if report.missing_text_dropped > 0:
        report.warnings.append(
            f"Dropped {report.missing_text_dropped} row(s) with empty feedback_text."
        )
        working = working.loc[~empty_mask].copy()

    if working.empty:
        report.is_valid = False
        report.errors.append("No valid feedback rows remain after removing empty feedback_text.")
        return pd.DataFrame(), report

    # Create preprocessing columns while preserving original feedback_text
    sw = _load_stopwords() if remove_stopwords else None
    lem = _get_lemmatizer() if lemmatize else None

    working["text_transformer"] = working["feedback_text"].apply(preprocess_for_transformer)
    working["text_classical"] = working["feedback_text"].apply(
        lambda t: preprocess_for_classical_ml(
            t,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
            stopwords_set=sw,
            lemmatizer=lem,
        )
    )
    working["text_hash"] = working["feedback_text"].apply(text_fingerprint)

    # Detect normalized duplicates (do not silently hide them)
    working["is_duplicate"] = working["text_hash"].duplicated(keep="first")
    report.duplicate_rows_detected = int(working["is_duplicate"].sum())
    if report.duplicate_rows_detected > 0:
        if drop_duplicates:
            working = working.loc[~working["is_duplicate"]].copy()
            report.warnings.append(
                f"Removed {report.duplicate_rows_detected} duplicate feedback row(s)."
            )
        else:
            report.warnings.append(
                f"Detected {report.duplicate_rows_detected} duplicate feedback row(s) (flagged in is_duplicate)."
            )

    # Optional field normalization
    if "feedback_id" not in working.columns:
        working["feedback_id"] = [f"FB-{i:05d}" for i in range(1, len(working) + 1)]
    else:
        working["feedback_id"] = working["feedback_id"].apply(
            lambda x: None if (x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() == "") else str(x).strip()
        )
        missing_ids = working["feedback_id"].isna()
        if missing_ids.any():
            for idx in working.index[missing_ids]:
                working.at[idx, "feedback_id"] = f"FB-AUTO-{idx}"

    # Date normalization (never fabricate missing dates!)
    if "date" in working.columns:
        raw_non_empty = working["date"].apply(
            lambda x: bool(x is not None and not (isinstance(x, float) and pd.isna(x)) and str(x).strip() != "")
        )
        working["date"] = working["date"].apply(normalize_date_value)
        invalid_dates = raw_non_empty & working["date"].isna()
        report.invalid_dates_count = int(invalid_dates.sum())
        if report.invalid_dates_count > 0:
            report.warnings.append(
                f"{report.invalid_dates_count} unparseable date value(s) were set to null (no dates fabricated)."
            )
    else:
        working["date"] = None

    # Product & category defaults
    for col in ("product", "category"):
        if col in working.columns:
            working[col] = working[col].apply(
                lambda x: "Unspecified"
                if (x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() == "")
                else str(x).strip()
            )
        else:
            working[col] = "Unspecified"

    # Rating validation (keep valid numbers in [1, 5], coerce invalid to None)
    if "rating" in working.columns:
        raw_rating_present = working["rating"].apply(
            lambda x: bool(x is not None and not (isinstance(x, float) and pd.isna(x)) and str(x).strip() != "")
        )
        numeric_ratings = pd.to_numeric(working["rating"], errors="coerce")
        in_range = numeric_ratings.between(1, 5)
        invalid_ratings = raw_rating_present & ~in_range.fillna(False)
        report.invalid_ratings_count = int(invalid_ratings.sum())
        if report.invalid_ratings_count > 0:
            report.warnings.append(
                f"{report.invalid_ratings_count} rating value(s) outside 1-5 or non-numeric were set to null."
            )
        working["rating"] = numeric_ratings.where(in_range, other=None)
    else:
        working["rating"] = None

    # Optional ground-truth sentiment / priority
    if "sentiment" in working.columns:
        working["sentiment"] = working["sentiment"].apply(normalize_sentiment_label)
    else:
        working["sentiment"] = None

    if "priority" in working.columns:
        working["priority"] = working["priority"].apply(normalize_priority_label)
    else:
        working["priority"] = None

    # Preserve synthetic marker explicitly
    if "is_synthetic" in working.columns:
        working["is_synthetic"] = working["is_synthetic"].apply(
            lambda x: str(x).strip().lower() in {"true", "1", "yes"}
        )
    else:
        working["is_synthetic"] = is_synthetic_default

    working = working.reset_index(drop=True)
    report.valid_rows_output = len(working)
    return working, report
