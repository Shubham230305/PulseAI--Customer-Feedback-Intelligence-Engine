"""Unit tests for text preprocessing and CSV schema validation."""

from __future__ import annotations

import pandas as pd

from ml.preprocessing import (
    preprocess_for_classical_ml,
    preprocess_for_transformer,
    validate_and_prepare_dataframe,
)


def test_transformer_preprocessing_preserves_negation_and_casing():
    raw = "<b>Do NOT</b> buy this! Visit https://example.com &amp; check test@a.com"
    cleaned = preprocess_for_transformer(raw)
    assert "<b>" not in cleaned
    assert "https://example.com" not in cleaned
    assert "test@a.com" not in cleaned
    assert "Do NOT buy this!" in cleaned
    assert "&" in cleaned


def test_classical_preprocessing_keeps_negation_even_with_stopwords():
    raw = "This app is not working and I don't like the very slow checkout."
    cleaned = preprocess_for_classical_ml(raw, remove_stopwords=True)
    assert "not" in cleaned
    assert "don't" in cleaned or "dont" in cleaned
    assert "very" not in cleaned


def test_validate_dataframe_missing_mandatory_column():
    df = pd.DataFrame({"comment": ["hello"]})
    clean, report = validate_and_prepare_dataframe(df)
    assert not report.is_valid
    assert clean.empty
    assert any("feedback_text" in e for e in report.errors)


def test_validate_dataframe_handles_optional_fields_duplicates_and_bad_dates():
    df = pd.DataFrame(
        {
            "feedback_text": [
                "Great product!",
                "Great product!",
                "   ",
                "Late delivery again.",
            ],
            "date": ["2026-12-01", "not-a-date", "2026-12-02", "2026/12/05"],
            "rating": [5, 10, 3, "bad"],
        }
    )
    clean, report = validate_and_prepare_dataframe(df, drop_duplicates=False)
    assert report.is_valid
    assert report.missing_text_dropped == 1
    assert report.duplicate_rows_detected == 1
    assert report.invalid_dates_count == 1
    assert report.invalid_ratings_count == 2
    assert len(clean) == 3
    assert clean.loc[0, "date"] == "2026-12-01"
    assert pd.isna(clean.loc[1, "date"])  # Never fabricated
    assert clean.loc[2, "date"] == "2026-12-05"
    assert bool(clean.loc[1, "is_duplicate"]) is True
    # Original text preserved
    assert clean.loc[0, "feedback_text"] == "Great product!"
