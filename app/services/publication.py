"""Document publication rules, independent of user-supplied search filters."""

from datetime import date, datetime, timezone
from pathlib import PurePosixPath

from app.config import settings


def publication(source, today=None):
    today = today or datetime.now(timezone.utc).date()
    values = {}
    for folder in PurePosixPath(source).parts[:-1]:
        key, sep, value = folder.partition("=")
        if sep and key in {"status", "valid_from", "valid_until", "channel"}:
            if key in values or not value:
                return {"status": "invalid", "active": False}
            values[key] = value
    status = values.setdefault("status", "published")
    try:
        start = date.fromisoformat(values.get("valid_from", "0001-01-01"))
        end = date.fromisoformat(values.get("valid_until", "9999-12-31"))
        if start >= end or status not in {"draft", "published", "withdrawn"}:
            raise ValueError
    except ValueError:
        return {"status": "invalid", "active": False}
    values["active"] = (
        status == "published"
        and start <= today < end
        and values.get("channel") in (None, settings.document_channel)
    )
    return values


def still_published(documents):
    """A resumed graph must not deliver a draft using expired or replaced sources."""
    docs = [item for item in documents if item.get("collection") == "docs"]
    if not docs:
        return True
    from app.services.indexer import load_manifest

    current = {entry["doc_id"] for entry in load_manifest().list_all()}
    return all(
        publication(doc.get("source", ""))["active"] and doc.get("doc_id") in current
        for doc in docs
    )
