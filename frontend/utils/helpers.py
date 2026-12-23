"""Lightweight frontend formatting helpers (UI-only; no ML/NLP logic)."""

from __future__ import annotations

from typing import Any


def format_percentage(value: float | int | None, decimals: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{decimals}f}%"


def truncate_text(text: Any, max_len: int = 180) -> str:
    s = str(text or "")
    if len(s) <= max_len:
        return s
    return s[: max_len - 1].rstrip() + "…"
