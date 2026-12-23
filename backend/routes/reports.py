"""Model evaluation metrics and downloadable CSV/JSON report export routes."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from schemas.feedback import EvaluateRequest
from ml.evaluation import evaluate_priority_models, evaluate_sentiment_models

router = APIRouter(tags=["Metrics & Reports"])


@router.get("/metrics")
def get_metrics(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    snap = db.get_latest_snapshot()
    eval_report = db.get_latest_evaluation()

    # Fallback to reports/evaluation_results.json if created by CLI script
    if eval_report is None:
        report_file: Path = settings.reports_dir / "evaluation_results.json"
        if report_file.exists():
            try:
                eval_report = json.loads(report_file.read_text(encoding="utf-8"))
            except Exception:
                eval_report = None

    prio_eval: dict[str, Any] | None = None
    prio_file: Path = settings.reports_dir / "priority_evaluation_results.json"
    if prio_file.exists():
        try:
            prio_eval = json.loads(prio_file.read_text(encoding="utf-8"))
        except Exception:
            prio_eval = None
    if eval_report and eval_report.get("priority_evaluation"):
        prio_eval = eval_report["priority_evaluation"]

    return {
        "status": "ok",
        "has_evaluation": eval_report is not None and eval_report.get("status") == "ok",
        "evaluation": eval_report,
        "has_priority_evaluation": prio_eval is not None and prio_eval.get("status") == "ok",
        "priority_evaluation": prio_eval,
        "clustering_metrics": {
            "method": snap["clusters"].get("method") if snap else None,
            "silhouette_score": snap["clusters"].get("silhouette_score") if snap else None,
            "noise_count": snap["clusters"].get("noise_count") if snap else None,
            "projection_method": snap["clusters"].get("projection_method") if snap else None,
        }
        if snap and snap.get("clusters")
        else None,
    }


@router.post("/metrics/evaluate")
def run_evaluation(payload: EvaluateRequest, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    records = db.list_feedback()
    if not records:
        raise HTTPException(status_code=400, detail="No feedback records in database to evaluate.")

    df = pd.DataFrame(records)
    report = evaluate_sentiment_models(
        df=df,
        include_transformer=payload.include_transformer,
        transformer_model_name=settings.pulseai_sentiment_model,
        test_size=payload.test_size,
        random_state=payload.random_state,
        save_dir=settings.reports_dir,
    )
    prio_report = evaluate_priority_models(
        df=df,
        test_size=payload.test_size,
        random_state=payload.random_state,
        save_dir=settings.reports_dir,
    )
    report["priority_evaluation"] = prio_report
    if report.get("status") == "ok":
        db.save_evaluation(report)
    return report


@router.get("/reports/export")
def export_report(
    request: Request,
    report_type: Literal["feedback", "emerging_issues", "evaluation", "priority_evaluation", "topics", "summary"] = Query(
        default="feedback"
    ),
    fmt: Literal["csv", "json"] = Query(default="csv"),
) -> Any:
    db = request.app.state.db
    settings = request.app.state.settings
    snap = db.get_latest_snapshot()

    if report_type == "feedback":
        rows = db.list_feedback()
        if fmt == "json":
            return JSONResponse(content={"records": rows})
        df = pd.DataFrame(rows)
        # Drop verbose nested dicts for clean CSV columns
        for col in ("sentiment_scores", "priority_factors", "aspects"):
            if col in df.columns:
                df[col] = df[col].apply(lambda v: json.dumps(v) if v is not None else "")
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=pulseai_feedback_analysis.csv"},
        )

    if report_type == "emerging_issues":
        alerts = snap["emerging"].get("alerts", []) if snap and snap.get("emerging") else []
        if fmt == "json":
            return JSONResponse(content={"alerts": alerts})
        flat = []
        for a in alerts:
            flat.append(
                {
                    "issue_title": a.get("issue_title"),
                    "related_topic": a.get("related_topic"),
                    "severity": a.get("severity"),
                    "alert_type": a.get("alert_type"),
                    "current_count": a.get("current_count"),
                    "historical_count": a.get("historical_count"),
                    "change_percentage": a.get("change_percentage"),
                    "z_score": a.get("z_score"),
                    "negative_sentiment_ratio": a.get("negative_sentiment_ratio"),
                    "detection_explanation": a.get("detection_explanation"),
                }
            )
        buf = io.StringIO()
        pd.DataFrame(flat).to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=pulseai_emerging_issues.csv"},
        )

    if report_type == "topics":
        topics = snap["topics"].get("topics", []) if snap and snap.get("topics") else []
        if fmt == "json":
            return JSONResponse(content={"topics": topics})
        flat = []
        for t in topics:
            dist = t.get("sentiment_distribution", {})
            flat.append(
                {
                    "topic_id": t.get("topic_id"),
                    "name": t.get("name"),
                    "count": t.get("count"),
                    "negative_ratio": t.get("negative_ratio"),
                    "positive": dist.get("Positive", 0),
                    "neutral": dist.get("Neutral", 0),
                    "negative": dist.get("Negative", 0),
                    "keywords": ", ".join(t.get("keywords", [])),
                }
            )
        buf = io.StringIO()
        pd.DataFrame(flat).to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=pulseai_topics.csv"},
        )

    if report_type == "evaluation":
        eval_report = db.get_latest_evaluation()
        if eval_report is None:
            f = settings.reports_dir / "evaluation_results.json"
            if f.exists():
                eval_report = json.loads(f.read_text(encoding="utf-8"))
        if not eval_report:
            raise HTTPException(
                status_code=404,
                detail="No evaluation report found. Run model evaluation first.",
            )
        if fmt == "json":
            return JSONResponse(content=eval_report)
        rows = eval_report.get("models", [])
        flat = [
            {
                "model_name": m.get("model_name"),
                "model_type": m.get("model_type"),
                "accuracy": m.get("accuracy"),
                "precision_macro": m.get("precision_macro"),
                "recall_macro": m.get("recall_macro"),
                "f1_macro": m.get("f1_macro"),
                "f1_weighted": m.get("f1_weighted"),
                "train_time_ms": m.get("train_time_ms"),
                "inference_time_ms": m.get("inference_time_ms"),
                "avg_latency_ms_per_item": m.get("avg_latency_ms_per_item"),
                "test_samples": m.get("test_samples"),
                "uses_synthetic_labels": eval_report.get("uses_synthetic_labels"),
            }
            for m in rows
        ]
        buf = io.StringIO()
        pd.DataFrame(flat).to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=pulseai_model_evaluation.csv"},
        )

    if report_type == "priority_evaluation":
        prio_report = None
        f = settings.reports_dir / "priority_evaluation_results.json"
        if f.exists():
            prio_report = json.loads(f.read_text(encoding="utf-8"))
        if not prio_report:
            ev = db.get_latest_evaluation()
            prio_report = ev.get("priority_evaluation") if ev else None
        if not prio_report or prio_report.get("status") != "ok":
            raise HTTPException(
                status_code=404,
                detail="No priority evaluation report found. Run model evaluation first.",
            )
        if fmt == "json":
            return JSONResponse(content=prio_report)
        rows = prio_report.get("models", [])
        flat = [
            {
                "model_name": m.get("model_name"),
                "model_type": m.get("model_type"),
                "accuracy": m.get("accuracy"),
                "precision_macro": m.get("precision_macro"),
                "recall_macro": m.get("recall_macro"),
                "f1_macro": m.get("f1_macro"),
                "f1_weighted": m.get("f1_weighted"),
                "train_time_ms": m.get("train_time_ms"),
                "inference_time_ms": m.get("inference_time_ms"),
                "avg_latency_ms_per_item": m.get("avg_latency_ms_per_item"),
                "test_samples": m.get("test_samples"),
                "uses_synthetic_labels": prio_report.get("uses_synthetic_labels"),
            }
            for m in rows
        ]
        buf = io.StringIO()
        pd.DataFrame(flat).to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=pulseai_priority_evaluation.csv"},
        )

    # summary
    summary = snap["summary"] if snap else {"total_feedback": db.count_feedback()}
    if fmt == "json":
        return JSONResponse(content=summary)
    buf = io.StringIO()
    pd.DataFrame([{"metric": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v} for k, v in summary.items()]).to_csv(
        buf, index=False
    )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pulseai_summary.csv"},
    )
