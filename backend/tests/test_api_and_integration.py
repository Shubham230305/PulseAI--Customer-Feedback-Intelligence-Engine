"""Unit and integration tests for SQLite persistence, FastAPI endpoints, and end-to-end pipeline."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

from database import Database
from main import create_app
from ml.evaluation import evaluate_sentiment_models
from tests.conftest import FakeEmbedder, FakeTransformerSentiment


def test_database_crud(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    counts = db.upsert_feedback_records(
        [
            {"feedback_id": "DB-1", "feedback_text": "Hello world", "product": "P1", "date": "2026-12-01"},
            {"feedback_id": "DB-2", "feedback_text": "Crash error", "product": "P2", "date": "2026-12-02"},
        ]
    )
    assert counts["inserted"] == 2
    assert db.count_feedback() == 2
    assert len(db.list_feedback(product="P1")) == 1
    assert db.delete_feedback("DB-1") is True
    assert db.count_feedback() == 1
    assert db.clear_feedback() == 1
    assert db.count_feedback() == 0


def test_api_end_to_end_pipeline(tmp_path: Path, sample_df):
    db_file = str(tmp_path / "api_test.db")
    app = create_app(db_path=db_file)
    # Inject lightweight test doubles so CI/unit tests stay fast & offline
    app.state.models._embedder = FakeEmbedder()
    app.state.models._transformer = FakeTransformerSentiment()

    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "healthy"

        # 2. CSV template download
        tpl = client.get("/feedback/template")
        assert tpl.status_code == 200
        assert b"feedback_text" in tpl.content

        # 3. Invalid CSV rejected cleanly
        bad = client.post(
            "/feedback/upload",
            files={"file": ("bad.csv", b"wrong_col\nhello\n", "text/csv")},
        )
        assert bad.status_code == 400

        # 4. Bulk upload valid CSV subset
        csv_buf = io.BytesIO()
        sample_df.head(60).to_csv(csv_buf, index=False)
        up = client.post(
            "/feedback/upload",
            files={"file": ("subset.csv", csv_buf.getvalue(), "text/csv")},
        )
        assert up.status_code == 200
        assert up.json()["counts"]["inserted"] == 60

        # 5. Individual feedback entry
        single = client.post(
            "/feedback",
            json={
                "feedback_text": "Checkout payment failed and charged me twice!",
                "product": "PulsePay",
                "rating": 1,
                "date": "2026-12-20",
            },
        )
        assert single.status_code == 200
        assert single.json()["prediction"]["sentiment"]["label"] == "Negative"
        assert single.json()["prediction"]["priority"]["priority"] in {"Critical", "High"}

        # 6. Full end-to-end analysis pipeline (NMF + KMeans + ABSA + Trends + Emerging + Priority)
        an = client.post(
            "/analyze",
            json={
                "sentiment_engine": "transformer",
                "topic_method": "nmf",
                "n_topics": 4,
                "cluster_method": "kmeans",
                "n_clusters": 4,
                "include_embeddings": True,
            },
        )
        assert an.status_code == 200
        body = an.json()
        assert body["status"] == "ok"
        assert body["summary"]["total_feedback"] == 61

        # 7. Verify all analytics GET endpoints return genuine persisted results
        assert client.get("/topics").status_code == 200
        assert len(client.get("/topics").json()["topics"]) >= 1
        assert client.get("/clusters").status_code == 200
        assert len(client.get("/clusters").json()["points"]) == 61
        assert client.get("/trends").status_code == 200
        assert client.get("/emerging-issues").status_code == 200
        assert client.get("/priorities").status_code == 200
        assert client.get("/aspects").status_code == 200

        # 8. Semantic similarity search
        sim = client.post("/similarity/search", json={"query": "checkout payment error", "top_k": 3})
        assert sim.status_code == 200
        assert len(sim.json()["results"]) == 3

        # 9. Sentiment predict endpoint
        sp = client.post("/sentiment/predict", json={"texts": ["Love this product!"], "engine": "transformer"})
        assert sp.status_code == 200
        assert sp.json()["predictions"][0]["label"] == "Positive"

        # 10. Evaluation endpoint (classical ML on held-out duplicate-aware split)
        ev = client.post("/metrics/evaluate", json={"include_transformer": False, "test_size": 0.25})
        assert ev.status_code == 200
        ev_data = ev.json()
        assert ev_data["status"] == "ok"
        assert len(ev_data["models"]) == 3

        # 11. Metrics & exports
        m = client.get("/metrics")
        assert m.status_code == 200
        assert m.json()["has_evaluation"] is True
        assert m.json()["has_priority_evaluation"] is True

        # 12. Supervised priority inference via /analyze
        sup = client.post(
            "/analyze",
            json={
                "sentiment_engine": "transformer",
                "topic_method": "nmf",
                "n_topics": 4,
                "cluster_method": "kmeans",
                "n_clusters": 4,
                "priority_method": "supervised_ml",
                "include_embeddings": True,
            },
        )
        assert sup.status_code == 200
        assert sup.json()["priorities"]["method"] == "supervised_logistic_regression"

        for rtype in ("feedback", "emerging_issues", "topics", "evaluation", "priority_evaluation", "summary"):
            exp = client.get(f"/reports/export?report_type={rtype}&fmt=csv")
            assert exp.status_code == 200
            assert len(exp.content) > 0


def test_duplicate_aware_evaluation_flags_synthetic(sample_df, tmp_path: Path):
    report = evaluate_sentiment_models(
        sample_df,
        include_transformer=False,
        save_dir=tmp_path / "reports",
    )
    assert report["status"] == "ok"
    assert report["uses_synthetic_labels"] is True
    assert "SYNTHETIC" in report["disclaimer"]
    assert (tmp_path / "reports" / "evaluation_results.json").exists()
    assert (tmp_path / "reports" / "model_comparison.csv").exists()
