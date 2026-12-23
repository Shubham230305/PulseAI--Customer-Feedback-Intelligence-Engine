"""End-to-end PulseAI analysis pipeline orchestrator."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from config import Settings
from database import Database
from schemas.feedback import AnalyzeRequest
from services.model_manager import ModelManager
from ml.aspect_analysis import analyze_aspect_sentiment
from ml.clustering import run_clustering
from ml.embeddings import find_near_duplicates
from ml.emerging_issues import detect_emerging_issues
from ml.priority_prediction import predict_priorities_batch
from ml.topic_modeling import run_topic_modeling
from ml.trend_analysis import compute_trends

logger = logging.getLogger(__name__)


class PipelineService:
    """Runs the modular ML/NLP pipeline over stored feedback and persists outputs."""

    def __init__(self, settings: Settings, db: Database, models: ModelManager) -> None:
        self.settings = settings
        self.db = db
        self.models = models

    def run_full_analysis(self, req: AnalyzeRequest) -> dict[str, Any]:
        records = self.db.list_feedback()
        if not records:
            return {
                "status": "empty",
                "message": "No feedback records in database. Add feedback, upload a CSV, or load sample data first.",
                "record_count": 0,
            }

        texts = [str(r["feedback_text"]) for r in records]
        warnings: list[str] = []

        # 1. Sentiment Classification
        sentiment_engine_used = req.sentiment_engine
        if req.sentiment_engine == "transformer":
            engine = self.models.get_transformer_sentiment()
            preds = engine.predict(texts)
        else:
            labeled_texts = [r["feedback_text"] for r in records if r.get("sentiment")]
            labeled_y = [r["sentiment"] for r in records if r.get("sentiment")]
            cls_engine = self.models.get_classical_sentiment(
                model_key=req.classical_model,
                training_texts=labeled_texts if labeled_texts else None,
                training_labels=labeled_y if labeled_y else None,
            )
            preds = cls_engine.predict(texts)
            sentiment_engine_used = f"classical_ml:{req.classical_model}"

        for rec, pred in zip(records, preds):
            rec["predicted_sentiment"] = pred.label
            rec["sentiment_confidence"] = round(float(pred.confidence), 4)
            rec["sentiment_scores"] = {k: round(float(v), 4) for k, v in pred.scores.items()}
            rec["sentiment_model"] = pred.model_name

        sentiments = [r["predicted_sentiment"] for r in records]

        # 2. Semantic Embeddings (cached on disk)
        embeddings: np.ndarray | None = None
        near_duplicates: list[dict[str, Any]] = []
        if req.include_embeddings or req.topic_method == "bertopic":
            try:
                embedder = self.models.get_embedder()
                embeddings = embedder.encode(texts)
                near_duplicates = find_near_duplicates(embeddings, records, threshold=0.88, max_pairs=30)
            except Exception as exc:
                warnings.append(f"Semantic embeddings unavailable: {exc}")
                embeddings = None

        # 3. Topic Modeling (BERTopic or TF-IDF + NMF)
        topic_method_requested = req.topic_method
        if req.topic_method == "bertopic" and embeddings is None:
            raise RuntimeError(
                "BERTopic requires semantic embeddings, which failed to generate. "
                "Switch topic_method to 'nmf' or check model download connectivity."
            )

        topic_result = run_topic_modeling(
            texts=texts,
            method=req.topic_method,
            embeddings=embeddings,
            sentiments=sentiments,
            n_topics=req.n_topics,
            min_records_bertopic=self.settings.pulseai_min_records_for_bertopic,
            random_state=self.settings.pulseai_random_seed,
        )
        if topic_result.insufficient_data:
            warnings.append(topic_result.message)

        topic_name_lookup = {t["topic_id"]: t["name"] for t in topic_result.topics}
        for rec, tid in zip(records, topic_result.assignments):
            rec["topic_id"] = int(tid)
            rec["topic_name"] = topic_name_lookup.get(
                int(tid),
                "Unassigned / Outlier Feedback" if tid == -1 else f"Topic {tid}",
            )

        # 4. Semantic Clustering
        cluster_payload: dict[str, Any]
        if embeddings is not None and embeddings.size > 0:
            cluster_res = run_clustering(
                texts=texts,
                embeddings=embeddings,
                sentiments=sentiments,
                method=req.cluster_method,
                n_clusters=req.n_clusters,
                projection_method=req.projection_method,
                random_state=self.settings.pulseai_random_seed,
            )
            cluster_name_lookup = {c["cluster_id"]: c["name"] for c in cluster_res.clusters}
            for rec, cid, (cx, cy) in zip(records, cluster_res.labels, cluster_res.coordinates_2d):
                rec["cluster_id"] = int(cid)
                rec["cluster_name"] = cluster_name_lookup.get(
                    int(cid), "Noise / Unclustered" if cid == -1 else f"Cluster {cid}"
                )
                rec["cluster_x"] = float(cx)
                rec["cluster_y"] = float(cy)
            cluster_payload = cluster_res.to_dict()
            cluster_payload["near_duplicates"] = near_duplicates
            cluster_payload["points"] = [
                {
                    "feedback_id": r["feedback_id"],
                    "feedback_text": r["feedback_text"],
                    "product": r.get("product", "Unspecified"),
                    "category": r.get("category", "Unspecified"),
                    "sentiment": r.get("predicted_sentiment", "Unknown"),
                    "topic_name": r.get("topic_name", "Unassigned"),
                    "cluster_id": r.get("cluster_id", -1),
                    "cluster_name": r.get("cluster_name", "Noise / Unclustered"),
                    "x": r.get("cluster_x", 0.0),
                    "y": r.get("cluster_y", 0.0),
                }
                for r in records
            ]
        else:
            cluster_payload = {
                "method": req.cluster_method,
                "projection_method": req.projection_method,
                "clusters": [],
                "points": [],
                "near_duplicates": [],
                "silhouette_score": None,
                "noise_count": len(records),
                "insufficient_data": True,
                "message": "Semantic embeddings were not computed; clustering skipped.",
            }

        # 5. Aspect-Based Sentiment Analysis
        clause_scorer = None
        if req.use_transformer_for_aspects:
            tr_engine = self.models.get_transformer_sentiment()

            def _tr_score(clause: str) -> tuple[str, float]:
                p = tr_engine.predict([clause])[0]
                return p.label, float(p.confidence)

            clause_scorer = _tr_score

        aspect_payload = analyze_aspect_sentiment(records, sentiment_fn=clause_scorer)
        for rec, asp_list in zip(records, aspect_payload["record_aspects"]):
            rec["aspects"] = asp_list
        # Avoid bloating snapshot JSON with per-record duplicate aspect list
        aspect_snapshot = {k: v for k, v in aspect_payload.items() if k != "record_aspects"}

        # 6. Trend Analysis
        trends_payload = compute_trends(records, granularity=req.trend_granularity)

        # 7. Emerging Issue Detection
        emerging_payload = detect_emerging_issues(
            records,
            window_days=req.emerging_window_days,
            min_count=req.emerging_min_count,
            z_threshold=req.emerging_z_threshold,
            pct_threshold=req.emerging_pct_threshold,
        )
        emerging_topics = {
            a["related_topic"] for a in emerging_payload.get("alerts", [])
        }

        # 8. Priority Prediction (rule-based explainable baseline or supervised ML)
        prio_results = predict_priorities_batch(
            records,
            embeddings=embeddings,
            emerging_topics=emerging_topics,
        )
        priority_method_used = "rule_based_baseline"
        priority_uses_synthetic = False
        if req.priority_method == "supervised_ml":
            try:
                prio_rows = [r for r in records if r.get("priority")]
                prio_synth = any(bool(r.get("is_synthetic")) for r in prio_rows)
                prio_clf = self.models.get_priority_classifier(
                    training_texts=[r["feedback_text"] for r in prio_rows] if prio_rows else None,
                    training_labels=[r["priority"] for r in prio_rows] if prio_rows else None,
                    uses_synthetic_labels=prio_synth,
                )
                sup_preds = prio_clf.predict(texts)
                priority_method_used = "supervised_logistic_regression"
                priority_uses_synthetic = bool(prio_clf.uses_synthetic_labels)
                for rec, sp, rb in zip(records, sup_preds, prio_results):
                    rec["predicted_priority"] = sp["priority"]
                    rec["priority_score"] = round(sp["confidence"] * 100.0, 1)
                    rec["priority_explanation"] = (
                        f"Supervised ML prediction ({sp['confidence']*100:.1f}% confidence"
                        + (", trained on SYNTHETIC labels" if priority_uses_synthetic else "")
                        + f"). Supporting rule signals: {rb['explanation']}"
                    )
                    rec["priority_factors"] = rb["factors"]
                if priority_uses_synthetic:
                    warnings.append(
                        "Supervised priority model uses SYNTHETIC demonstration labels; do not treat its scores as real-world accuracy."
                    )
            except Exception as exc:
                warnings.append(
                    f"Supervised priority model unavailable ({exc}); used transparent rule-based baseline instead."
                )
                for rec, pr in zip(records, prio_results):
                    rec["predicted_priority"] = pr["priority"]
                    rec["priority_score"] = pr["priority_score"]
                    rec["priority_explanation"] = pr["explanation"]
                    rec["priority_factors"] = pr["factors"]
        else:
            for rec, pr in zip(records, prio_results):
                rec["predicted_priority"] = pr["priority"]
                rec["priority_score"] = pr["priority_score"]
                rec["priority_explanation"] = pr["explanation"]
                rec["priority_factors"] = pr["factors"]

        # Persist updated record enrichments
        self.db.update_analysis_fields(records)

        # Recompute executive summary
        total = len(records)
        pos = sum(1 for r in records if r["predicted_sentiment"] == "Positive")
        neu = sum(1 for r in records if r["predicted_sentiment"] == "Neutral")
        neg = sum(1 for r in records if r["predicted_sentiment"] == "Negative")
        prio_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        for r in records:
            p = r.get("predicted_priority")
            if p in prio_counts:
                prio_counts[p] += 1

        # Re-run trends so priority filter/counts stay aligned
        trends_payload = compute_trends(records, granularity=req.trend_granularity)

        summary = {
            "total_feedback": total,
            "sentiment_counts": {"Positive": pos, "Neutral": neu, "Negative": neg},
            "negative_percentage": round(neg / total * 100.0, 2) if total else 0.0,
            "positive_percentage": round(pos / total * 100.0, 2) if total else 0.0,
            "discovered_topics": len([t for t in topic_result.topics if not t["is_outlier"]]),
            "priority_counts": prio_counts,
            "high_or_critical_count": prio_counts["Critical"] + prio_counts["High"],
            "emerging_issue_count": len(emerging_payload.get("alerts", [])),
            "near_duplicate_pair_count": len(near_duplicates),
            "sentiment_engine": sentiment_engine_used,
            "topic_method": topic_method_requested,
            "cluster_method": req.cluster_method,
            "silhouette_score": cluster_payload.get("silhouette_score"),
            "contains_synthetic_data": any(r.get("is_synthetic") for r in records),
            "warnings": warnings,
        }

        priorities_snapshot = {
            "method": priority_method_used,
            "uses_synthetic_labels": priority_uses_synthetic,
            "distribution": prio_counts,
            "items": sorted(
                [
                    {
                        "feedback_id": r["feedback_id"],
                        "feedback_text": r["feedback_text"],
                        "date": r.get("date"),
                        "product": r.get("product"),
                        "category": r.get("category"),
                        "rating": r.get("rating"),
                        "predicted_sentiment": r.get("predicted_sentiment"),
                        "topic_name": r.get("topic_name"),
                        "predicted_priority": r.get("predicted_priority"),
                        "priority_score": r.get("priority_score"),
                        "priority_explanation": r.get("priority_explanation"),
                        "priority_factors": r.get("priority_factors"),
                    }
                    for r in records
                ],
                key=lambda x: (-(x["priority_score"] or 0.0), x["feedback_id"]),
            ),
        }

        snapshot_id = self.db.save_analysis_snapshot(
            record_count=total,
            sentiment_engine=sentiment_engine_used,
            topic_method=topic_method_requested,
            cluster_method=req.cluster_method,
            summary=summary,
            topics=topic_result.to_dict(),
            clusters=cluster_payload,
            aspects=aspect_snapshot,
            trends=trends_payload,
            emerging=emerging_payload,
            priorities=priorities_snapshot,
        )

        return {
            "status": "ok",
            "snapshot_id": snapshot_id,
            "summary": summary,
            "topics": topic_result.to_dict(),
            "clusters": cluster_payload,
            "aspects": aspect_snapshot,
            "trends": trends_payload,
            "emerging": emerging_payload,
            "priorities": priorities_snapshot,
        }
