"""Append-only audit log: one JSON object per line for every decision, appeal and rejection.

Submitted text is never written here, only its length and a short fingerprint.
"""

import json
import threading
from datetime import datetime, timezone

from . import config

_lock = threading.Lock()


def _append(entry: dict) -> dict:
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **entry}
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with _lock, config.AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(line)
    return entry


def log_decision(**fields) -> dict:
    return _append({**fields, "status": "decided"})


def log_appeal(content_id: str, creator_id: str, reasoning: str, **extra) -> dict:
    """Written beside the original decision, never over it."""
    return _append({"content_id": content_id, "creator_id": creator_id, "event": "appeal",
                    "status": "under_review", "reasoning": reasoning, **extra})


def log_rejection(creator_id: str, reason: str, **extra) -> dict:
    """A request that never became a decision still leaves a trace."""
    return _append({"creator_id": creator_id, "event": "rejected", "status": "rejected",
                    "reason": reason, **extra})


def log_event(event: str, **fields) -> dict:
    return _append({"event": event, **fields})


def read_entries(limit: int | None = None) -> list[dict]:
    """Oldest first. A damaged line is skipped, so one bad row can't hide the rest."""
    if not config.AUDIT_LOG.exists():
        return []
    entries = []
    for line in config.AUDIT_LOG.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries[-limit:] if limit else entries


def entries_for(content_id: str) -> list[dict]:
    return [e for e in read_entries() if e.get("content_id") == content_id]
