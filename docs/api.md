# HTTP API

```bash
python -m provenance serve     # http://127.0.0.1:5000
```

Settings are environment variables: `HOST`, `PORT`, `PROVENANCE_THREADS`, `PROVENANCE_TORCH_THREADS`, `PROVENANCE_LOG_DIR` and
`PROVENANCE_MODEL`. The service has no login, so keep it on your own machine or behind something that has one.

## POST /submit

```bash
curl -X POST http://127.0.0.1:5000/submit -H "Content-Type: application/json" \
  -d '{"creator_id": "writer-1", "text": "At least twenty words of English..."}'
```

```json
{
  "content_id": "367fda35-75d9-4426-8dae-9b6bd563f45e",
  "creator_id": "writer-1",
  "guess": "unsure",
  "confidence": 0.5276,
  "model_score": 0.4697,
  "style_score": 0.5855,
  "label": "We can't tell whether this was written by a person or with help from AI. ...",
  "status": "decided"
}
```

`guess` is `human`, `unsure` or `ai`. `confidence` is the combined score from 0 (reads like a person) to 1 (reads like
AI). It is not a probability. `label` is the text to show the writer: it has no number on purpose.

## POST /appeal

Send `content_id` and `reasoning`. The decision becomes `under_review` for a person to look at. Nothing is scored again,
and the original entry is never changed.

```json
{
  "content_id": "367fda35-75d9-4426-8dae-9b6bd563f45e",
  "status": "under_review",
  "message": "Thanks. Your appeal is recorded, and this decision is marked as under review."
}
```

## Reading back

| Endpoint | Returns |
|---|---|
| `GET /content/<content_id>` | one decision, its current status and its `appeal_count` |
| `GET /log?limit=20` | the audit log, newest last |
| `GET /health` | whether the service is up and GPT-2 is loaded |

The audit log never contains the submitted text, only its length and a short fingerprint. It does contain creator ids and
the reasons people give in appeals.

## Errors

Every error is JSON with `error` and `message`, and leaves a line in the audit log. The exception is a 404 from `/content`.

| Status | `error` |
|---|---|
| 400 | `invalid_json`, `invalid_text`, `text_too_short`, `unsupported_language`, `invalid_creator_id`, `invalid_content_id`, `invalid_reasoning` |
| 404 | `not_found` |
| 413 | `text_too_long` (20,000 characters), `request_too_large` (1 MB) |
| 429 | `rate_limited`: 5 per minute and 50 per day for each `creator_id` |
| 500, 503 | `internal_error`, `detector_unavailable` (GPT-2 couldn't load). Nothing was decided. |

Rate limits live in memory, so they reset on restart.
