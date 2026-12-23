"""FastAPI entry point for PulseAI — Customer Feedback Intelligence Engine."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import get_settings
from database import Database
from routes import analysis, feedback, health, reports
from services.model_manager import ModelManager
from services.pipeline_service import PipelineService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(db_path: str | None = None) -> FastAPI:
    settings = get_settings()
    if db_path is not None:
        settings = settings.model_copy(update={"pulseai_db_path": db_path})

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("Starting PulseAI backend (DB: %s)", settings.db_path)
        yield
        logger.info("Shutting down PulseAI backend")

    app = FastAPI(
        title="PulseAI — Customer Feedback Intelligence Engine",
        description=(
            "End-to-end NLP & Machine Learning API for customer sentiment classification, "
            "semantic embeddings, BERTopic/NMF topic modeling, clustering, aspect-based "
            "sentiment analysis, trend analytics, emerging issue detection, and priority prediction."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    db = Database(settings.db_path)
    models = ModelManager(settings)
    pipeline = PipelineService(settings, db, models)

    app.state.settings = settings
    app.state.db = db
    app.state.models = models
    app.state.pipeline = pipeline

    app.include_router(health.router)
    app.include_router(feedback.router)
    app.include_router(analysis.router)
    app.include_router(reports.router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "detail": f"Internal server error: {exc}"},
        )

    @app.get("/", tags=["Root"])
    def root() -> dict:
        return {
            "service": "PulseAI — Customer Feedback Intelligence Engine",
            "docs_url": "/docs",
            "health_url": "/health",
        }

    return app


app = create_app()
