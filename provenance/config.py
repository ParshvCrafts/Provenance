"""Every number the detector uses, and why it is that number."""

import os
from pathlib import Path

# ── Service ──
HOST = os.getenv("HOST", "127.0.0.1")  # loopback: only this machine can reach it
PORT = int(os.getenv("PORT", "5000"))
THREADS = int(os.getenv("PROVENANCE_THREADS", "4"))
LOG_DIR = Path(os.getenv("PROVENANCE_LOG_DIR", "logs"))
AUDIT_LOG = LOG_DIR / "audit.jsonl"

# ── Input limits ──
MIN_WORDS = 20                # below this both signals are mostly noise
MAX_TEXT_CHARS = 20_000
MAX_CREATOR_ID_CHARS = 100
MAX_REASONING_CHARS = 5_000
MAX_REQUEST_BYTES = 1_000_000

# ── Rate limit, per creator_id ──
# Room for a writer who edits and checks again, slow for a script mapping the thresholds.
RATE_LIMIT_PER_MINUTE = 5
RATE_LIMIT_PER_DAY = 50

# ── Signal one: predictability to GPT-2 ──
MODEL = os.getenv("PROVENANCE_MODEL", "gpt2")
MAX_TOKENS = 400              # roughly 300 words; later text is not read
PERPLEXITY_MIDPOINT = 45.0    # the perplexity that scores 0.5
PERPLEXITY_STEEPNESS = 1.6
TORCH_THREADS = int(os.getenv("PROVENANCE_TORCH_THREADS", "8"))

# ── Signal two: style ──
# Each measure is mapped onto 0-1 between two anchors, taken from six calibration texts.
# That is a starting point, not a fitted model.
SPREAD_AI, SPREAD_HUMAN = 0.15, 0.60  # even sentence lengths read as AI
VOCAB_HUMAN, VOCAB_AI = 0.72, 0.90    # varied vocabulary reads as AI
STYLE_WEIGHT_SPREAD, STYLE_WEIGHT_VOCAB = 0.6, 0.4
VOCAB_WINDOW = 50                     # words per window, so length doesn't skew the ratio
# A standard deviation from 3 or 4 sentences is mostly noise. Below this many, the
# spread counts as 0.5 ("can't tell"). It once got The Wizard of Oz labelled AI.
MIN_SENTENCES_FOR_SPREAD = 5

# ── Combining them ──
WEIGHT_MODEL_SIGNAL = WEIGHT_STYLE_SIGNAL = 0.5
DISAGREEMENT_GAP = 0.4  # signals this far apart, on opposite sides of 0.5, mean "unsure"

# Uneven on purpose: a wrong "AI" label accuses a person, a wrong "human" label
# only misses some AI text. Both boundary values belong to "unsure".
HUMAN_THRESHOLD = 0.35
AI_THRESHOLD = 0.70
