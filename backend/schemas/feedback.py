"""Pydantic schemas for PulseAI REST APIs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class FeedbackCreateRequest(BaseModel):
    feedback_id: str | None = Field(default=None, description="Optional unique ID")
    feedback_text: str = Field(..., min_length=1, max_length=5000, description="Mandatory customer feedback text")
    date: str | None = Field(default=None, description="Optional ISO date (YYYY-MM-DD)")
    product: str | None = Field(default="Unspecified")
    category: str | None = Field(default="Unspecified")
    rating: float | None = Field(default=None, ge=1, le=5)
    sentiment: str | None = Field(default=None, description="Optional ground-truth sentiment label")
    priority: str | None = Field(default=None, description="Optional ground-truth priority label")
    analyze_immediately: bool = Field(
        default=True,
        description="Run sentiment and priority scoring immediately on submit",
    )
    sentiment_engine: Literal["transformer", "classical_ml"] = Field(default="transformer")

    @field_validator("feedback_text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("feedback_text must not be empty or whitespace only.")
        return value.strip()


class SentimentPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=200)
    engine: Literal["transformer", "classical_ml"] = Field(default="transformer")
    classical_model: Literal["logistic_regression", "multinomial_nb", "linear_svm"] = Field(
        default="logistic_regression"
    )


class AnalyzeRequest(BaseModel):
    sentiment_engine: Literal["transformer", "classical_ml"] = Field(default="transformer")
    classical_model: Literal["logistic_regression", "multinomial_nb", "linear_svm"] = Field(
        default="logistic_regression"
    )
    topic_method: Literal["bertopic", "nmf"] = Field(default="bertopic")
    n_topics: int = Field(default=6, ge=2, le=20)
    cluster_method: Literal["kmeans", "hdbscan"] = Field(default="kmeans")
    n_clusters: int = Field(default=6, ge=2, le=20)
    projection_method: Literal["pca", "umap"] = Field(default="pca")
    trend_granularity: Literal["daily", "weekly", "monthly"] = Field(default="weekly")
    emerging_window_days: int = Field(default=14, ge=3, le=90)
    emerging_min_count: int = Field(default=3, ge=2, le=50)
    emerging_z_threshold: float = Field(default=1.5, ge=0.5, le=5.0)
    emerging_pct_threshold: float = Field(default=50.0, ge=10.0, le=500.0)
    include_embeddings: bool = Field(default=True)
    use_transformer_for_aspects: bool = Field(default=False)
    priority_method: Literal["rule_based", "supervised_ml"] = Field(default="rule_based")


class SimilaritySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)


class EvaluateRequest(BaseModel):
    include_transformer: bool = Field(default=False)
    test_size: float = Field(default=0.25, ge=0.1, le=0.5)
    random_state: int = Field(default=42)
