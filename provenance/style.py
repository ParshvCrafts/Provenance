"""Signal two: the shape of the text, measured without reading it.

Two measures count: how much sentence lengths vary (even reads as AI) and how varied the
vocabulary is (varied reads as AI). Both are cheap to change on purpose.
"""

import re
import statistics

from . import config


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def words(text: str) -> list[str]:
    """Lowercase English words. A word needs a letter or a digit, so stray apostrophes don't count."""
    return re.findall(r"[a-z0-9']*[a-z0-9][a-z0-9']*", text.lower())


def sentence_length_spread(text: str) -> float:
    """Standard deviation of words per sentence, divided by the mean. 0 for fewer than two sentences."""
    lengths = [n for n in (len(words(s)) for s in sentences(text)) if n]
    if len(lengths) < 2:
        return 0.0
    return statistics.stdev(lengths) / statistics.mean(lengths)


def vocabulary_variety(text: str) -> float:
    """Different words over all words, averaged over a sliding window (MATTR, Covington & McFall 2010).

    A plain ratio falls as text gets longer. The window keeps short and long texts on one scale.
    """
    tokens, size = words(text), config.VOCAB_WINDOW
    if not tokens:
        return 0.0
    if len(tokens) <= size:
        return len(set(tokens)) / len(tokens)
    windows = len(tokens) - size + 1
    return sum(len(set(tokens[i:i + size])) / size for i in range(windows)) / windows


def style_signal(text: str) -> float:
    """0 to 1, higher reads more like AI. Text without English words scores 0.5."""
    if not words(text):
        return 0.5
    if len(sentences(text)) < config.MIN_SENTENCES_FOR_SPREAD:
        spread = 0.5
    else:
        spread = _scale(sentence_length_spread(text), config.SPREAD_HUMAN, config.SPREAD_AI)
    variety = _scale(vocabulary_variety(text), config.VOCAB_HUMAN, config.VOCAB_AI)
    return config.STYLE_WEIGHT_SPREAD * spread + config.STYLE_WEIGHT_VOCAB * variety


def _scale(value: float, zero_at: float, one_at: float) -> float:
    return min(max((value - zero_at) / (one_at - zero_at), 0.0), 1.0)
