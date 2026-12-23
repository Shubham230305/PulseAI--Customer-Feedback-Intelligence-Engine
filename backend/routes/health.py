"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check(request: Request) -> dict:
    db = request.app.state.db
    models = request.app.state.models
    return {
        "status": "healthy",
        "service": "PulseAI Customer Feedback Intelligence Engine",
        "version": "1.0.0",
        "feedback_count": db.count_feedback(),
        "models": models.status(),
    }
