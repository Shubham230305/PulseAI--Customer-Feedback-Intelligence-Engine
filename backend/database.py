"""SQLite persistence layer for PulseAI feedback records and analysis results."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence


class Database:
    """Lightweight SQLite repository with WAL mode and JSON payload columns."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feedback_id TEXT UNIQUE NOT NULL,
                    feedback_text TEXT NOT NULL,
                    text_transformer TEXT,
                    text_classical TEXT,
                    text_hash TEXT,
                    is_duplicate INTEGER DEFAULT 0,
                    date TEXT,
                    product TEXT DEFAULT 'Unspecified',
                    category TEXT DEFAULT 'Unspecified',
                    rating REAL,
                    sentiment TEXT,
                    priority TEXT,
                    is_synthetic INTEGER DEFAULT 0,
                    predicted_sentiment TEXT,
                    sentiment_confidence REAL,
                    sentiment_scores_json TEXT,
                    sentiment_model TEXT,
                    topic_id INTEGER,
                    topic_name TEXT,
                    cluster_id INTEGER,
                    cluster_name TEXT,
                    cluster_x REAL,
                    cluster_y REAL,
                    predicted_priority TEXT,
                    priority_score REAL,
                    priority_explanation TEXT,
                    priority_factors_json TEXT,
                    aspects_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_feedback_date ON feedback(date);
                CREATE INDEX IF NOT EXISTS idx_feedback_product ON feedback(product);
                CREATE INDEX IF NOT EXISTS idx_feedback_sentiment ON feedback(predicted_sentiment);
                CREATE INDEX IF NOT EXISTS idx_feedback_priority ON feedback(predicted_priority);

                CREATE TABLE IF NOT EXISTS analysis_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    record_count INTEGER NOT NULL,
                    sentiment_engine TEXT,
                    topic_method TEXT,
                    cluster_method TEXT,
                    summary_json TEXT NOT NULL,
                    topics_json TEXT,
                    clusters_json TEXT,
                    aspects_json TEXT,
                    trends_json TEXT,
                    emerging_json TEXT,
                    priorities_json TEXT
                );

                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );
                """
            )

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["is_duplicate"] = bool(d.get("is_duplicate", 0))
        d["is_synthetic"] = bool(d.get("is_synthetic", 0))
        for json_col, out_key in (
            ("sentiment_scores_json", "sentiment_scores"),
            ("priority_factors_json", "priority_factors"),
            ("aspects_json", "aspects"),
        ):
            raw = d.pop(json_col, None)
            if raw:
                try:
                    d[out_key] = json.loads(raw)
                except Exception:
                    d[out_key] = None
            else:
                d[out_key] = None
        return d

    def upsert_feedback_records(self, records: Sequence[dict[str, Any]]) -> dict[str, int]:
        """Insert or update feedback records by `feedback_id`."""
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        updated = 0
        with self.connect() as conn:
            for rec in records:
                fid = str(rec["feedback_id"])
                exists = conn.execute(
                    "SELECT 1 FROM feedback WHERE feedback_id = ?", (fid,)
                ).fetchone()
                params = (
                    fid,
                    str(rec["feedback_text"]),
                    rec.get("text_transformer"),
                    rec.get("text_classical"),
                    rec.get("text_hash"),
                    1 if rec.get("is_duplicate") else 0,
                    rec.get("date"),
                    rec.get("product") or "Unspecified",
                    rec.get("category") or "Unspecified",
                    float(rec["rating"]) if rec.get("rating") is not None else None,
                    rec.get("sentiment"),
                    rec.get("priority"),
                    1 if rec.get("is_synthetic") else 0,
                    rec.get("predicted_sentiment"),
                    float(rec["sentiment_confidence"])
                    if rec.get("sentiment_confidence") is not None
                    else None,
                    json.dumps(rec["sentiment_scores"])
                    if rec.get("sentiment_scores") is not None
                    else None,
                    rec.get("sentiment_model"),
                    rec.get("topic_id"),
                    rec.get("topic_name"),
                    rec.get("cluster_id"),
                    rec.get("cluster_name"),
                    rec.get("cluster_x"),
                    rec.get("cluster_y"),
                    rec.get("predicted_priority"),
                    float(rec["priority_score"])
                    if rec.get("priority_score") is not None
                    else None,
                    rec.get("priority_explanation"),
                    json.dumps(rec["priority_factors"])
                    if rec.get("priority_factors") is not None
                    else None,
                    json.dumps(rec["aspects"])
                    if rec.get("aspects") is not None
                    else None,
                    now,
                )
                if exists:
                    conn.execute(
                        """
                        UPDATE feedback SET
                            feedback_text = ?, text_transformer = ?, text_classical = ?,
                            text_hash = ?, is_duplicate = ?, date = ?, product = ?,
                            category = ?, rating = ?, sentiment = ?, priority = ?,
                            is_synthetic = ?, predicted_sentiment = ?,
                            sentiment_confidence = ?, sentiment_scores_json = ?,
                            sentiment_model = ?, topic_id = ?, topic_name = ?,
                            cluster_id = ?, cluster_name = ?, cluster_x = ?, cluster_y = ?,
                            predicted_priority = ?, priority_score = ?,
                            priority_explanation = ?, priority_factors_json = ?,
                            aspects_json = ?
                        WHERE feedback_id = ?
                        """,
                        params[1:-1] + (fid,),
                    )
                    updated += 1
                else:
                    conn.execute(
                        """
                        INSERT INTO feedback (
                            feedback_id, feedback_text, text_transformer, text_classical,
                            text_hash, is_duplicate, date, product, category, rating,
                            sentiment, priority, is_synthetic, predicted_sentiment,
                            sentiment_confidence, sentiment_scores_json, sentiment_model,
                            topic_id, topic_name, cluster_id, cluster_name, cluster_x, cluster_y,
                            predicted_priority, priority_score, priority_explanation,
                            priority_factors_json, aspects_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        params,
                    )
                    inserted += 1
        return {"inserted": inserted, "updated": updated}

    def update_analysis_fields(self, records: Sequence[dict[str, Any]]) -> None:
        """Persist computed NLP/ML columns back to existing feedback rows."""
        with self.connect() as conn:
            for rec in records:
                conn.execute(
                    """
                    UPDATE feedback SET
                        predicted_sentiment = ?,
                        sentiment_confidence = ?,
                        sentiment_scores_json = ?,
                        sentiment_model = ?,
                        topic_id = ?,
                        topic_name = ?,
                        cluster_id = ?,
                        cluster_name = ?,
                        cluster_x = ?,
                        cluster_y = ?,
                        predicted_priority = ?,
                        priority_score = ?,
                        priority_explanation = ?,
                        priority_factors_json = ?,
                        aspects_json = ?
                    WHERE feedback_id = ?
                    """,
                    (
                        rec.get("predicted_sentiment"),
                        float(rec["sentiment_confidence"])
                        if rec.get("sentiment_confidence") is not None
                        else None,
                        json.dumps(rec["sentiment_scores"])
                        if rec.get("sentiment_scores") is not None
                        else None,
                        rec.get("sentiment_model"),
                        rec.get("topic_id"),
                        rec.get("topic_name"),
                        rec.get("cluster_id"),
                        rec.get("cluster_name"),
                        rec.get("cluster_x"),
                        rec.get("cluster_y"),
                        rec.get("predicted_priority"),
                        float(rec["priority_score"])
                        if rec.get("priority_score") is not None
                        else None,
                        rec.get("priority_explanation"),
                        json.dumps(rec["priority_factors"])
                        if rec.get("priority_factors") is not None
                        else None,
                        json.dumps(rec["aspects"])
                        if rec.get("aspects") is not None
                        else None,
                        str(rec["feedback_id"]),
                    ),
                )

    def list_feedback(
        self,
        sentiment: str | None = None,
        product: str | None = None,
        priority: str | None = None,
        topic_name: str | None = None,
        search: str | None = None,
        date_start: str | None = None,
        date_end: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if sentiment and sentiment != "All":
            clauses.append("COALESCE(predicted_sentiment, sentiment) = ?")
            args.append(sentiment)
        if product and product != "All":
            clauses.append("product = ?")
            args.append(product)
        if priority and priority != "All":
            clauses.append("COALESCE(predicted_priority, priority) = ?")
            args.append(priority)
        if topic_name and topic_name != "All":
            clauses.append("topic_name = ?")
            args.append(topic_name)
        if search:
            clauses.append("(LOWER(feedback_text) LIKE ? OR LOWER(feedback_id) LIKE ?)")
            term = f"%{search.lower()}%"
            args.extend([term, term])
        if date_start:
            clauses.append("date >= ?")
            args.append(date_start)
        if date_end:
            clauses.append("date <= ?")
            args.append(date_end)

        sql = "SELECT * FROM feedback"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY COALESCE(date, created_at) DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            args.extend([int(limit), int(offset)])

        with self.connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def count_feedback(self) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM feedback").fetchone()
        return int(row["cnt"]) if row else 0

    def delete_feedback(self, feedback_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM feedback WHERE feedback_id = ?", (feedback_id,))
        return cur.rowcount > 0

    def clear_feedback(self) -> int:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM feedback")
            conn.execute("DELETE FROM analysis_snapshots")
        return cur.rowcount

    def save_analysis_snapshot(
        self,
        record_count: int,
        sentiment_engine: str,
        topic_method: str,
        cluster_method: str,
        summary: dict[str, Any],
        topics: dict[str, Any],
        clusters: dict[str, Any],
        aspects: dict[str, Any],
        trends: dict[str, Any],
        emerging: dict[str, Any],
        priorities: dict[str, Any],
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analysis_snapshots (
                    created_at, record_count, sentiment_engine, topic_method,
                    cluster_method, summary_json, topics_json, clusters_json,
                    aspects_json, trends_json, emerging_json, priorities_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    int(record_count),
                    sentiment_engine,
                    topic_method,
                    cluster_method,
                    json.dumps(summary),
                    json.dumps(topics),
                    json.dumps(clusters),
                    json.dumps(aspects),
                    json.dumps(trends),
                    json.dumps(emerging),
                    json.dumps(priorities),
                ),
            )
        return int(cur.lastrowid)

    def get_latest_snapshot(self) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "record_count": row["record_count"],
            "sentiment_engine": row["sentiment_engine"],
            "topic_method": row["topic_method"],
            "cluster_method": row["cluster_method"],
            "summary": json.loads(row["summary_json"]),
            "topics": json.loads(row["topics_json"]) if row["topics_json"] else {},
            "clusters": json.loads(row["clusters_json"]) if row["clusters_json"] else {},
            "aspects": json.loads(row["aspects_json"]) if row["aspects_json"] else {},
            "trends": json.loads(row["trends_json"]) if row["trends_json"] else {},
            "emerging": json.loads(row["emerging_json"]) if row["emerging_json"] else {},
            "priorities": json.loads(row["priorities_json"]) if row["priorities_json"] else {},
        }

    def save_evaluation(self, report: dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO evaluations (created_at, report_json) VALUES (?, ?)",
                (now, json.dumps(report)),
            )
        return int(cur.lastrowid)

    def get_latest_evaluation(self) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM evaluations ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["report_json"])
