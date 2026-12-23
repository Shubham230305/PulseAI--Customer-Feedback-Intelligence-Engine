"""HTTP client wrapping the PulseAI FastAPI backend with clear error handling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass

DEFAULT_API_BASE = os.getenv("PULSEAI_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class APIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


class PulseAIClient:
    def __init__(self, base_url: str = DEFAULT_API_BASE, timeout: int = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        timeout: int | None = None,
        expect_bytes: bool = False,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            resp = requests.request(
                method,
                url,
                params={k: v for k, v in (params or {}).items() if v is not None},
                json=json_body,
                files=files,
                timeout=timeout or self.timeout,
            )
        except requests.exceptions.ConnectionError as exc:
            raise APIError(
                f"Cannot reach PulseAI backend at {self.base_url}. "
                "Make sure FastAPI is running (`uvicorn backend.main:app --port 8000`)."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise APIError(
                f"Request to {path} timed out after {timeout or self.timeout}s. "
                "First-time model downloads or large BERTopic runs can take longer on CPU."
            ) from exc

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise APIError(f"API error ({resp.status_code}) on {path}: {detail}")

        if expect_bytes:
            return resp.content
        return resp.json()

    def health(self, timeout: int = 4) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=timeout)

    def get_summary(self) -> dict[str, Any]:
        return self._request("GET", "/summary", timeout=15)

    def list_feedback(self, **filters: Any) -> dict[str, Any]:
        return self._request("GET", "/feedback", params=filters, timeout=30)

    def create_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/feedback", json_body=payload, timeout=90)

    def upload_csv(
        self,
        filename: str,
        file_bytes: bytes,
        drop_duplicates: bool = False,
        remove_stopwords: bool = False,
        lemmatize: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/feedback/upload",
            params={
                "drop_duplicates": drop_duplicates,
                "remove_stopwords": remove_stopwords,
                "lemmatize": lemmatize,
            },
            files={"file": (filename, file_bytes, "text/csv")},
            timeout=60,
        )

    def download_template(self) -> bytes:
        return self._request("GET", "/feedback/template", expect_bytes=True, timeout=15)

    def load_sample_data(self, replace_existing: bool = True) -> dict[str, Any]:
        return self._request(
            "POST",
            "/feedback/load-sample",
            params={"replace_existing": replace_existing},
            timeout=30,
        )

    def clear_feedback(self) -> dict[str, Any]:
        return self._request("POST", "/feedback/clear", timeout=15)

    def run_analysis(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/analyze", json_body=payload, timeout=300)

    def predict_sentiment(self, texts: list[str], engine: str = "transformer", classical_model: str = "logistic_regression") -> dict[str, Any]:
        return self._request(
            "POST",
            "/sentiment/predict",
            json_body={
                "texts": texts,
                "engine": engine,
                "classical_model": classical_model,
            },
            timeout=120,
        )

    def similarity_search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> dict[str, Any]:
        return self._request(
            "POST",
            "/similarity/search",
            json_body={"query": query, "top_k": top_k, "min_score": min_score},
            timeout=120,
        )

    def get_topics(self) -> dict[str, Any]:
        return self._request("GET", "/topics", timeout=15)

    def get_clusters(self) -> dict[str, Any]:
        return self._request("GET", "/clusters", timeout=15)

    def get_aspects(self) -> dict[str, Any]:
        return self._request("GET", "/aspects", timeout=20)

    def get_trends(self, **filters: Any) -> dict[str, Any]:
        return self._request("GET", "/trends", params=filters, timeout=20)

    def get_emerging_issues(self, **params: Any) -> dict[str, Any]:
        return self._request("GET", "/emerging-issues", params=params, timeout=20)

    def get_priorities(self, priority: str | None = None, product: str | None = None) -> dict[str, Any]:
        return self._request(
            "GET",
            "/priorities",
            params={"priority": priority, "product": product},
            timeout=20,
        )

    def get_metrics(self) -> dict[str, Any]:
        return self._request("GET", "/metrics", timeout=15)

    def run_evaluation(self, include_transformer: bool = False, test_size: float = 0.25) -> dict[str, Any]:
        return self._request(
            "POST",
            "/metrics/evaluate",
            json_body={"include_transformer": include_transformer, "test_size": test_size},
            timeout=300,
        )

    def export_report(self, report_type: str, fmt: str = "csv") -> bytes:
        return self._request(
            "GET",
            "/reports/export",
            params={"report_type": report_type, "fmt": fmt},
            expect_bytes=True,
            timeout=30,
        )


def get_client() -> PulseAIClient:
    return PulseAIClient()
