"""Analysis, sentiment prediction, semantic search, topics, clusters, trends, emerging issues & priority routes."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request

from schemas.feedback import (
    AnalyzeRequest,
    SentimentPredictRequest,
    SimilaritySearchRequest,
)
from ml.aspect_analysis import analyze_aspect_sentiment
from ml.embeddings import search_similar
from ml.emerging_issues import detect_emerging_issues
from ml.trend_analysis import compute_trends

router = APIRouter(tags=["Analysis"])


@router.post("/analyze")
def run_analysis(payload: AnalyzeRequest, request: Request) -> dict[str, Any]:
    pipeline = request.app.state.pipeline
    try:
        result = pipeline.run_full_analysis(payload)
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis pipeline failed: {exc}") from exc


@router.post("/sentiment/predict")
def predict_sentiment(payload: SentimentPredictRequest, request: Request) -> dict[str, Any]:
    models = request.app.state.models
    db = request.app.state.db
    try:
        if payload.engine == "transformer":
            engine = models.get_transformer_sentiment()
            preds = engine.predict(payload.texts)
        else:
            records = db.list_feedback()
            labeled_t = [r["feedback_text"] for r in records if r.get("sentiment")]
            labeled_y = [r["sentiment"] for r in records if r.get("sentiment")]
            engine = models.get_classical_sentiment(
                model_key=payload.classical_model,
                training_texts=labeled_t if labeled_t else None,
                training_labels=labeled_y if labeled_y else None,
            )
            preds = engine.predict(payload.texts)
        return {
            "status": "ok",
            "engine": payload.engine,
            "predictions": [p.to_dict() for p in preds],
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sentiment prediction failed: {exc}") from exc


@router.post("/similarity/search")
def similarity_search(payload: SimilaritySearchRequest, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    models = request.app.state.models
    records = db.list_feedback()
    if not records:
        return {
            "status": "ok",
            "query": payload.query,
            "results": [],
            "message": "No feedback records in database to search.",
        }
    try:
        embedder = models.get_embedder()
        texts = [str(r["feedback_text"]) for r in records]
        corpus_embs = embedder.encode(texts)
        query_emb = embedder.encode([payload.query])[0]
        matches = search_similar(
            query_embedding=query_emb,
            corpus_embeddings=corpus_embs,
            records=records,
            top_k=payload.top_k,
            min_score=payload.min_score,
        )
        return {
            "status": "ok",
            "query": payload.query,
            "model": embedder.model_name,
            "count": len(matches),
            "results": matches,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Semantic search failed: {exc}") from exc


@router.get("/topics")
def get_topics(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    snap = db.get_latest_snapshot()
    if snap is None:
        return {
            "status": "no_analysis",
            "message": "No analysis run found yet. Call POST /analyze first.",
            "topics": [],
        }
    return {
        "status": "ok",
        "snapshot_id": snap["id"],
        "created_at": snap["created_at"],
        **snap.get("topics", {}),
    }


@router.get("/clusters")
def get_clusters(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    snap = db.get_latest_snapshot()
    if snap is None:
        return {
            "status": "no_analysis",
            "message": "No analysis run found yet. Call POST /analyze first.",
            "clusters": [],
            "points": [],
        }
    return {
        "status": "ok",
        "snapshot_id": snap["id"],
        "created_at": snap["created_at"],
        **snap.get("clusters", {}),
    }


@router.get("/aspects")
def get_aspects(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    snap = db.get_latest_snapshot()
    if snap is not None and snap.get("aspects"):
        return {
            "status": "ok",
            "snapshot_id": snap["id"],
            "created_at": snap["created_at"],
            **snap["aspects"],
        }
    # Compute rule-based aspect summary live if records exist
    records = db.list_feedback()
    if not records:
        return {"status": "ok", "aspects": [], "message": "No feedback records available."}
    res = analyze_aspect_sentiment(records)
    res.pop("record_aspects", None)
    return {"status": "ok", **res}


@router.get("/trends")
def get_trends(
    request: Request,
    granularity: Literal["daily", "weekly", "monthly"] = Query(default="weekly"),
    date_start: str | None = Query(default=None),
    date_end: str | None = Query(default=None),
    sentiment: str | None = Query(default=None),
    product: str | None = Query(default=None),
    topic_name: str | None = Query(default=None),
    priority: str | None = Query(default=None),
) -> dict[str, Any]:
    db = request.app.state.db
    records = db.list_feedback()
    result = compute_trends(
        records,
        granularity=granularity,
        date_start=date_start,
        date_end=date_end,
        sentiment=sentiment,
        product=product,
        topic_name=topic_name,
        priority=priority,
    )
    return {"status": "ok", **result}


@router.get("/emerging-issues")
def get_emerging_issues(
    request: Request,
    window_days: int = Query(default=14, ge=3, le=90),
    min_count: int = Query(default=3, ge=2, le=50),
    z_threshold: float = Query(default=1.5, ge=0.5, le=5.0),
    pct_threshold: float = Query(default=50.0, ge=10.0, le=500.0),
    product: str | None = Query(default=None),
) -> dict[str, Any]:
    db = request.app.state.db
    records = db.list_feedback(product=product) if product and product != "All" else db.list_feedback()
    result = detect_emerging_issues(
        records,
        window_days=window_days,
        min_count=min_count,
        z_threshold=z_threshold,
        pct_threshold=pct_threshold,
    )
    return {"status": "ok", **result}


@router.get("/priorities")
def get_priorities(
    request: Request,
    priority: str | None = Query(default=None),
    product: str | None = Query(default=None),
) -> dict[str, Any]:
    db = request.app.state.db
    snap = db.get_latest_snapshot()
    if snap is not None and snap.get("priorities"):
        data = dict(snap["priorities"])
        items = data.get("items", [])
        if priority and priority != "All":
            items = [i for i in items if i.get("predicted_priority") == priority]
        if product and product != "All":
            items = [i for i in items if i.get("product") == product]
        data["items"] = items
        return {"status": "ok", "snapshot_id": snap["id"], **data}

    records = db.list_feedback(priority=priority, product=product)
    return {
        "status": "no_analysis",
        "method": "none",
        "distribution": {},
        "items": records,
        "message": "Run POST /analyze to generate full priority scores and factor explanations.",
    }


@router.get("/summary")
def get_latest_summary(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    snap = db.get_latest_snapshot()
    if snap is None:
        return {
            "status": "no_analysis",
            "total_feedback": db.count_feedback(),
            "message": "No full analysis snapshot yet. Run analysis from the dashboard or POST /analyze.",
        }
    return {
        "status": "ok",
        "snapshot_id": snap["id"],
        "created_at": snap["created_at"],
        "summary": snap["summary"],
    }
