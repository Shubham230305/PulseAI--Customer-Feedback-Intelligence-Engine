"""Feedback CRUD, CSV upload, sample loading, and template download endpoints."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from schemas.feedback import FeedbackCreateRequest
from ml.preprocessing import validate_and_prepare_dataframe
from ml.priority_prediction import score_rule_based_priority

router = APIRouter(prefix="/feedback", tags=["Feedback"])


@router.get("/template")
def download_csv_template(request: Request) -> FileResponse:
    settings = request.app.state.settings
    template_path = settings.data_dir / "feedback_template.csv"
    if not template_path.exists():
        raise HTTPException(status_code=404, detail="CSV template file not found.")
    return FileResponse(
        path=str(template_path),
        media_type="text/csv",
        filename="feedback_template.csv",
    )


@router.post("/load-sample")
def load_sample_dataset(
    request: Request,
    replace_existing: bool = Query(default=False, description="Clear existing records before loading sample data"),
) -> dict[str, Any]:
    settings = request.app.state.settings
    db = request.app.state.db
    sample_path: Path = settings.data_dir / "sample_feedback.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Built-in sample_feedback.csv not found.")

    raw_df = pd.read_csv(sample_path)
    clean_df, report = validate_and_prepare_dataframe(raw_df, is_synthetic_default=True)
    if not report.is_valid:
        raise HTTPException(status_code=400, detail={"errors": report.errors})

    if replace_existing:
        db.clear_feedback()

    records = clean_df.where(pd.notna(clean_df), None).to_dict(orient="records")
    counts = db.upsert_feedback_records(records)
    return {
        "status": "ok",
        "message": (
            f"Loaded {len(records)} SYNTHETIC demonstration records "
            f"(inserted={counts['inserted']}, updated={counts['updated']})."
        ),
        "is_synthetic": True,
        "validation": report.to_dict(),
        "counts": counts,
    }


@router.post("")
def create_feedback(payload: FeedbackCreateRequest, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    models = request.app.state.models

    fid = payload.feedback_id or f"FB-IND-{db.count_feedback() + 1:05d}"
    raw_df = pd.DataFrame(
        [
            {
                "feedback_id": fid,
                "feedback_text": payload.feedback_text,
                "date": payload.date,
                "product": payload.product,
                "category": payload.category,
                "rating": payload.rating,
                "sentiment": payload.sentiment,
                "priority": payload.priority,
                "is_synthetic": False,
            }
        ]
    )
    clean_df, report = validate_and_prepare_dataframe(raw_df, is_synthetic_default=False)
    if not report.is_valid:
        raise HTTPException(status_code=400, detail={"errors": report.errors})

    rec = clean_df.where(pd.notna(clean_df), None).to_dict(orient="records")[0]

    prediction_info: dict[str, Any] = {}
    if payload.analyze_immediately:
        try:
            if payload.sentiment_engine == "transformer":
                pred = models.get_transformer_sentiment().predict([rec["feedback_text"]])[0]
            else:
                pred = models.get_classical_sentiment("logistic_regression").predict([rec["feedback_text"]])[0]
            rec["predicted_sentiment"] = pred.label
            rec["sentiment_confidence"] = round(float(pred.confidence), 4)
            rec["sentiment_scores"] = pred.to_dict()["scores"]
            rec["sentiment_model"] = pred.model_name
            prediction_info["sentiment"] = pred.to_dict()
        except Exception as exc:
            prediction_info["sentiment_error"] = str(exc)

        prio = score_rule_based_priority(
            text=rec["feedback_text"],
            sentiment=rec.get("predicted_sentiment") or rec.get("sentiment"),
            rating=rec.get("rating"),
        )
        rec["predicted_priority"] = prio["priority"]
        rec["priority_score"] = prio["priority_score"]
        rec["priority_explanation"] = prio["explanation"]
        rec["priority_factors"] = prio["factors"]
        prediction_info["priority"] = prio

    db.upsert_feedback_records([rec])
    return {
        "status": "ok",
        "message": f"Saved feedback '{fid}'.",
        "feedback": rec,
        "prediction": prediction_info,
    }


@router.post("/upload")
async def upload_feedback_csv(
    request: Request,
    file: UploadFile = File(...),
    drop_duplicates: bool = Query(default=False),
    remove_stopwords: bool = Query(default=False),
    lemmatize: bool = Query(default=False),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        raw_df = pd.read_csv(io.BytesIO(contents))
    except UnicodeDecodeError:
        try:
            raw_df = pd.read_csv(io.BytesIO(contents), encoding="latin-1")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode CSV: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

    clean_df, report = validate_and_prepare_dataframe(
        raw_df,
        drop_duplicates=drop_duplicates,
        remove_stopwords=remove_stopwords,
        lemmatize=lemmatize,
        is_synthetic_default=False,
    )
    if not report.is_valid:
        raise HTTPException(
            status_code=400,
            detail={"errors": report.errors, "warnings": report.warnings},
        )

    db = request.app.state.db
    records = clean_df.where(pd.notna(clean_df), None).to_dict(orient="records")
    counts = db.upsert_feedback_records(records)
    return {
        "status": "ok",
        "message": (
            f"Validated and stored {len(records)} feedback record(s) "
            f"(inserted={counts['inserted']}, updated={counts['updated']})."
        ),
        "validation": report.to_dict(),
        "counts": counts,
    }


@router.get("")
def list_feedback(
    request: Request,
    sentiment: str | None = Query(default=None),
    product: str | None = Query(default=None),
    priority: str | None = Query(default=None),
    topic_name: str | None = Query(default=None),
    search: str | None = Query(default=None),
    date_start: str | None = Query(default=None),
    date_end: str | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    db = request.app.state.db
    rows = db.list_feedback(
        sentiment=sentiment,
        product=product,
        priority=priority,
        topic_name=topic_name,
        search=search,
        date_start=date_start,
        date_end=date_end,
        limit=limit,
        offset=offset,
    )
    return {
        "status": "ok",
        "count": len(rows),
        "total_in_db": db.count_feedback(),
        "records": rows,
    }


@router.delete("/{feedback_id}")
def delete_feedback_item(feedback_id: str, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    deleted = db.delete_feedback(feedback_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Feedback '{feedback_id}' not found.")
    return {"status": "ok", "message": f"Deleted feedback '{feedback_id}'."}


@router.post("/clear")
def clear_all_feedback(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    removed = db.clear_feedback()
    return {"status": "ok", "message": f"Cleared {removed} feedback record(s) and analysis snapshots."}
