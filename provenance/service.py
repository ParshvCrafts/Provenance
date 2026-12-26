"""The HTTP service. Every request, including refusals and crashes, leaves one audit log line.

    POST /submit         check a text
    POST /appeal         the writer disagrees
    GET  /content/<id>   one decision and its current status
    GET  /log            the audit log, newest last
    GET  /health         is it up, and is GPT-2 loaded
"""

import hashlib
import time
import uuid

from flask import Flask, g, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from . import audit, config, model, style
from .check import check

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_REQUEST_BYTES


@app.before_request
def _start_clock():
    g.request_id, g.started = uuid.uuid4().hex[:12], time.perf_counter()


@app.after_request
def _tag_response(response):
    if "request_id" in g:
        response.headers["X-Request-ID"] = g.request_id
    return response


def _request_fields(status: int) -> dict:
    fields = {"route": request.path, "http_status": status, "input_bytes": request.content_length or 0}
    if "started" in g:
        fields |= {"request_id": g.request_id,
                   "duration_ms": round((time.perf_counter() - g.started) * 1000, 1)}
    return fields


def _json_body() -> dict | None:
    """The body as an object, or None. Deeply nested JSON raises even with silent=True."""
    try:
        body = request.get_json(silent=True)
    except RecursionError:
        return None
    return body if isinstance(body, dict) else None


def _clean(value) -> str | None:
    """Trimmed text, or None if it isn't a string with something visible in it.

    A lone surrogate is valid JSON but can't be written to the log as UTF-8, so it counts as None.
    """
    if not isinstance(value, str):
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    value = value.strip()
    return value if any(c.isprintable() and not c.isspace() for c in value) else None


def _creator_or_address() -> str:
    return _clean((_json_body() or {}).get("creator_id")) or get_remote_address()


# In memory, so counts reset on restart and aren't shared between copies of the service.
limiter = Limiter(key_func=_creator_or_address, app=app, storage_uri="memory://")


def _reject(status: int, code: str, message: str, creator_id: str = "unknown", **extra):
    # Never log a caller's made-up id as `content_id`: /appeal would take it for a real one.
    audit.log_rejection(creator_id=creator_id, reason=code, **_request_fields(status), **extra)
    return jsonify({"error": code, "message": message}), status


@app.errorhandler(413)
def _body_too_large(_exc):
    return _reject(413, "request_too_large", f"The request can be at most {config.MAX_REQUEST_BYTES:,} bytes.")


@app.errorhandler(429)
def _rate_limited(exc):
    creator = _clean((_json_body() or {}).get("creator_id")) or "unknown"
    return _reject(429, "rate_limited", "Too many submissions. Try again shortly.",
                   creator[:config.MAX_CREATOR_ID_CHARS], limit=str(exc.description))


@app.errorhandler(500)
def _internal_error(exc):
    cause = getattr(exc, "original_exception", None) or exc
    return _reject(500, "internal_error", "Something went wrong on our side. Nothing was decided.",
                   event_detail=type(cause).__name__)


@app.get("/health")
def health():
    return jsonify({"ok": True, "detector_model": config.MODEL, "detector_loaded": model.is_loaded()})


@app.post("/submit")
@limiter.limit(f"{config.RATE_LIMIT_PER_MINUTE}/minute;{config.RATE_LIMIT_PER_DAY}/day")
def submit():
    body = _json_body()
    if body is None:
        return _reject(400, "invalid_json", 'Send a JSON object with "text" and "creator_id".')
    creator, text = _clean(body.get("creator_id")), body.get("text")
    who = (creator or "unknown")[:config.MAX_CREATOR_ID_CHARS]

    if _clean(text) is None:
        return _reject(400, "invalid_text", '"text" must be a non-empty string.', who)
    if len(text) > config.MAX_TEXT_CHARS:
        return _reject(413, "text_too_long", f"Text can be at most {config.MAX_TEXT_CHARS:,} characters.", who)
    count = len(style.words(text))
    if count < config.MIN_WORDS:
        if sum(c.isalpha() and not c.isascii() for c in text) > sum(c.isalpha() and c.isascii() for c in text):
            return _reject(400, "unsupported_language", "This check only works on English text.", who)
        return _reject(400, "text_too_short", f"Text needs at least {config.MIN_WORDS} words.", who, word_count=count)
    if creator is None or len(creator) > config.MAX_CREATOR_ID_CHARS:
        return _reject(400, "invalid_creator_id",
                       f'"creator_id" must be a non-empty string of at most {config.MAX_CREATOR_ID_CHARS} characters.', who)
    try:
        result = check(text)
    except model.DetectorUnavailable:
        return _reject(503, "detector_unavailable", "The checking model isn't available right now. Try again later.", who)

    content_id = str(uuid.uuid4())
    audit.log_decision(
        content_id=content_id, creator_id=creator, guess=result.guess, model_score=result.model_score,
        style_score=result.style_score, combined_score=result.score, label=result.label, word_count=count,
        input_chars=len(text), input_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        **_request_fields(200))
    return jsonify({
        "content_id": content_id, "creator_id": creator, "guess": result.guess, "confidence": result.score,
        "label": result.label, "model_score": result.model_score, "style_score": result.style_score,
        "status": "decided"})


def _find_decision(content_id: str) -> dict | None:
    return next((e for e in audit.entries_for(content_id) if e.get("status") == "decided"), None)


@app.post("/appeal")
def appeal():
    """Repeat appeals are kept too. A person reviews them; nothing is re-scored."""
    body = _json_body()
    if body is None:
        return _reject(400, "invalid_json", 'Send a JSON object with "content_id" and "reasoning".')
    content_id, reasoning = _clean(body.get("content_id")), _clean(body.get("reasoning"))
    if content_id is None:
        return _reject(400, "invalid_content_id", '"content_id" must be the id you got back from /submit.')
    if reasoning is None or len(reasoning) > config.MAX_REASONING_CHARS:
        return _reject(400, "invalid_reasoning",
                       f'"reasoning" must be a non-empty string of at most {config.MAX_REASONING_CHARS:,} characters.',
                       requested_content_id=content_id[:100])
    decision = _find_decision(content_id)
    if decision is None:
        return _reject(404, "not_found", "We couldn't find a submission with that id.",
                       requested_content_id=content_id[:100])
    audit.log_appeal(content_id, decision["creator_id"], reasoning, **_request_fields(200))
    return jsonify({
        "content_id": content_id, "status": "under_review",
        "message": "Thanks. Your appeal is recorded, and this decision is marked as under review."})


@app.get("/content/<content_id>")
def content(content_id):
    decision = _find_decision(content_id)
    if decision is None:
        return jsonify({"error": "not_found", "message": "We couldn't find a submission with that id."}), 404
    entries = audit.entries_for(content_id)
    fields = ("content_id", "creator_id", "guess", "label", "model_score", "style_score")
    return jsonify({**{k: decision[k] for k in fields}, "confidence": decision["combined_score"],
                    "submitted_at": decision["timestamp"], "status": entries[-1]["status"],
                    "appeal_count": sum(e.get("event") == "appeal" for e in entries)})


@app.get("/log")
def get_log():
    entries = audit.read_entries(request.args.get("limit", type=int))
    return jsonify({"count": len(entries), "entries": entries})
