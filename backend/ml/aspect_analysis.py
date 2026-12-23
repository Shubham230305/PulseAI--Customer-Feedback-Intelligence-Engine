"""Aspect-Based Sentiment Analysis (ABSA) module for PulseAI.

Methodology disclosure:
- Uses a transparent, deterministic **rule-based aspect lexicon + clause-window
  polarity analyzer** (with negation handling and contrast-clause splitting on
  words like 'but', 'however', 'although').
- Optionally accepts a sentence/clause sentiment callable (e.g., the transformer
  model) to score extracted aspect clauses with deep contextual NLP.

Supported business aspects:
1. Product Quality
2. Pricing
3. Delivery
4. Customer Support
5. Application Performance
6. User Experience
7. Reliability
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Callable, Sequence

ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Product Quality": (
        "quality", "build", "material", "durable", "durability", "flimsy",
        "scratches", "scratch", "broken", "defect", "defective", "sturdier",
        "sturdy", "finish", "hardware", "craftsmanship", "product", "latch",
    ),
    "Pricing": (
        "price", "pricing", "cost", "expensive", "cheap", "fee", "fees",
        "billing", "billed", "charged", "charge", "refund", "invoice",
        "subscription", "renewal", "tier", "plan", "value", "money", "budget",
        "pay", "payment",
    ),
    "Delivery": (
        "delivery", "delivered", "shipping", "shipped", "shipment", "courier",
        "package", "parcel", "box", "tracking", "late", "delay", "delayed",
        "transit", "arrived", "arrive", "doorstep", "damaged",
    ),
    "Customer Support": (
        "support", "agent", "agents", "service", "ticket", "chatbot", "chat",
        "response", "reply", "escalation", "representative", "helpdesk",
        "phone support", "hold", "refund ticket", "customer service",
    ),
    "Application Performance": (
        "slow", "loading", "load", "speed", "fast", "snappy", "lag", "laggy",
        "freeze", "freezes", "crash", "crashes", "memory leak", "battery",
        "drain", "stuttering", "timeout", "timed out", "performance", "bug",
        "error", "500", "402", "server error",
    ),
    "User Experience": (
        "ux", "ui", "interface", "design", "layout", "onboarding", "intuitive",
        "cluttered", "navigation", "menu", "settings", "documentation", "docs",
        "dark mode", "contrast", "easy to use", "confusing", "confuses",
        "shortcut", "shortcuts", "readable", "workflow", "redesign",
    ),
    "Reliability": (
        "reliable", "reliability", "uptime", "downtime", "outage", "stable",
        "unstable", "dependable", "sync", "syncing", "disconnecting",
        "dropping", "connection", "maintenance", "webhook", "gateway",
        "authentication", "two-factor", "locked me out",
    ),
}

_POSITIVE_LEXICON: frozenset[str] = frozenset(
    {
        "good", "great", "excellent", "awesome", "amazing", "fantastic",
        "love", "loved", "impressed", "outstanding", "fast", "quick", "snappy",
        "intuitive", "clean", "crisp", "accurate", "easy", "smooth", "secure",
        "helpful", "friendly", "knowledgeable", "thorough", "resolved",
        "transparent", "fair", "affordable", "flexible", "saved", "rock",
        "solid", "dependable", "sturdier", "sturdy", "intact", "early",
        "ahead", "dependably", "thoughtful", "best", "happy", "satisfied",
        "steady", "acceptable", "decent", "works", "workable",
    }
)

_NEGATIVE_LEXICON: frozenset[str] = frozenset(
    {
        "bad", "poor", "terrible", "awful", "horrible", "worst", "late",
        "delay", "delayed", "delays", "damaged", "crushed", "missing", "lost",
        "wrong", "crash", "crashes", "crashed", "freeze", "freezes", "frozen",
        "outage", "downtime", "bug", "error", "failed", "fails", "failing",
        "fail", "broken", "broke", "slow", "drain", "drains", "stuttering",
        "dropping", "disconnecting", "timeout", "duplicate", "twice", "leak",
        "expensive", "pricey", "steep", "hidden", "jumped", "overcharged",
        "pending", "unusable", "impossible", "cluttered", "buries", "outdated",
        "confuses", "confusing", "flimsy", "scratches", "generic", "looped",
        "endlessly", "unresolved", "contradictory", "frustrating", "urgent",
        "severe", "rejecting", "locked", "discards", "reset", "infinite",
        "infinitely", "spinning", "hiccup", "disappointed", "hate", "annoying",
    }
)

_NEGATIONS: frozenset[str] = frozenset(
    {
        "no", "not", "nor", "never", "none", "without", "cannot", "can't",
        "cant", "won't", "wont", "don't", "dont", "doesn't", "doesnt",
        "didn't", "didnt", "isn't", "isnt", "aren't", "arent", "wasn't",
        "weren't", "hardly", "barely", "neither", "nor",
    }
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;\n]+|\b(?:but|however|although|though|yet|whereas|while)\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(text) if p.strip()]
    return parts if parts else [text.strip()]


def _lexicon_clause_sentiment(clause: str) -> tuple[str, float]:
    """Score a short clause using negation-aware sentiment lexicon matching."""
    tokens = _TOKEN_RE.findall(clause.lower())
    if not tokens:
        return "Neutral", 0.0

    score = 0.0
    for i, tok in enumerate(tokens):
        window_start = max(0, i - 3)
        negated = any(t in _NEGATIONS for t in tokens[window_start:i])
        if tok in _POSITIVE_LEXICON:
            score += -1.0 if negated else 1.0
        elif tok in _NEGATIVE_LEXICON:
            score += 0.7 if negated else -1.0

    if score >= 0.5:
        conf = min(0.95, 0.55 + 0.12 * abs(score))
        return "Positive", round(conf, 3)
    if score <= -0.5:
        conf = min(0.95, 0.55 + 0.12 * abs(score))
        return "Negative", round(conf, 3)
    return "Neutral", 0.5


def _clause_mentions_aspect(clause_lower: str, keywords: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    for kw in keywords:
        if " " in kw:
            if kw in clause_lower:
                hits.append(kw)
        else:
            if re.search(rf"\b{re.escape(kw)}\b", clause_lower):
                hits.append(kw)
    return hits


def analyze_aspects_for_text(
    text: str,
    sentiment_fn: Callable[[str], tuple[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Detect aspects and estimate clause-level sentiment for a single feedback text."""
    if not text or not text.strip():
        return []
    clauses = _split_clauses(text)
    found: dict[str, dict[str, Any]] = {}
    scorer = sentiment_fn or _lexicon_clause_sentiment

    for clause in clauses:
        cl = clause.lower()
        for aspect, keywords in ASPECT_KEYWORDS.items():
            hits = _clause_mentions_aspect(cl, keywords)
            if not hits:
                continue
            label, conf = scorer(clause)
            existing = found.get(aspect)
            if existing is None or len(hits) > len(existing["matched_keywords"]):
                found[aspect] = {
                    "aspect": aspect,
                    "sentiment": label,
                    "confidence": round(float(conf), 3),
                    "matched_keywords": sorted(set(hits)),
                    "evidence_clause": clause[:240],
                }
    return list(found.values())


def analyze_aspect_sentiment(
    records: Sequence[dict[str, Any]],
    sentiment_fn: Callable[[str], tuple[str, float]] | None = None,
    max_representatives: int = 3,
) -> dict[str, Any]:
    """Aggregate aspect-level sentiment distributions across feedback records."""
    method = (
        "rule_based_lexicon_extraction + custom_clause_sentiment"
        if sentiment_fn is not None
        else "rule_based_aspect_extraction + negation_aware_lexicon"
    )
    counts: dict[str, dict[str, int]] = {
        aspect: {"Positive": 0, "Neutral": 0, "Negative": 0}
        for aspect in ASPECT_KEYWORDS
    }
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    record_aspects: list[list[dict[str, Any]]] = []

    for rec in records:
        text = str(rec.get("feedback_text", ""))
        items = analyze_aspects_for_text(text, sentiment_fn=sentiment_fn)
        record_aspects.append(items)
        for item in items:
            asp = item["aspect"]
            sent = item["sentiment"]
            if sent in counts[asp]:
                counts[asp][sent] += 1
            if len(examples[asp]) < max_representatives:
                examples[asp].append(
                    {
                        "feedback_id": rec.get("feedback_id"),
                        "feedback_text": text,
                        "sentiment": sent,
                        "evidence_clause": item["evidence_clause"],
                        "matched_keywords": item["matched_keywords"],
                    }
                )

    summary_rows: list[dict[str, Any]] = []
    for aspect, dist in counts.items():
        total = sum(dist.values())
        if total == 0:
            continue
        pos_ratio = round(dist["Positive"] / total, 4)
        neg_ratio = round(dist["Negative"] / total, 4)
        neu_ratio = round(dist["Neutral"] / total, 4)
        summary_rows.append(
            {
                "aspect": aspect,
                "mentions": total,
                "sentiment_distribution": dist,
                "positive_ratio": pos_ratio,
                "neutral_ratio": neu_ratio,
                "negative_ratio": neg_ratio,
                "net_sentiment_score": round(pos_ratio - neg_ratio, 4),
                "representative_feedback": examples[aspect],
            }
        )
    summary_rows.sort(key=lambda r: r["mentions"], reverse=True)

    return {
        "method": method,
        "documentation": (
            "Aspect mentions are detected via curated domain keyword rules with "
            "word-boundary matching. Text is split on sentence and contrast boundaries "
            "('but', 'however', 'although') before scoring sentiment in the matching "
            "clause with negation window handling."
        ),
        "aspects": summary_rows,
        "record_aspects": record_aspects,
    }
