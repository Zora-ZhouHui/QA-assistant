"""Redact common identifiers before ingestion. Cache ownership follows the async run."""

import hashlib
import re
from contextvars import ContextVar

from app.config import settings

cache_session = ContextVar("cache_session", default="")


def cache_dir(sid):
    return settings.vision_cache_dir / hashlib.sha256(sid.encode()).hexdigest()


_PATTERNS = [
    (re.compile(r"https?://[^\s，。；、<>]+", re.I), "[链接]"),
    (re.compile(r"(?<![a-zA-Z0-9_.+-])[a-zA-Z0-9_.+-]+@[a-zA-Z0-9_.-]+\.[a-zA-Z]{2,}"), "[邮箱]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机]"),
    (
        re.compile(
            r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])"
        ),
        "[内网地址]",
    ),
    (
        re.compile(r"(?i)\b(?:bearer\s+|(?:password|api[_-]?key|token)\s*[:=]\s*)[^\s,，；]+"),
        "[凭据]",
    ),
]


def redact(text):
    if settings.redact_sensitive:
        for pattern, replacement in _PATTERNS:
            text = pattern.sub(replacement, text)
    return text


def redact_fields(value):
    if not settings.redact_sensitive:
        return value
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {
            key: item
            if key in {"run_id", "session_id", "images", "id", "faq_id", "doc_id"}
            else redact_fields(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_fields(item) for item in value]
    return value
