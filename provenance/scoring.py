"""Two signals into one score, and one score into words a person can read."""

from . import config

# No numbers and no jargon: the reader may well have written every word themselves.
LABEL_HUMAN = (
    "This looks like it was written by a person. Our automated check didn't "
    "find the patterns we usually see in AI-generated writing."
)
LABEL_UNSURE = (
    "We can't tell whether this was written by a person or with help from AI. "
    "A lot of people's own writing ends up here, so this is not a judgment "
    "about the writer, only a sign that our check couldn't decide."
)
LABEL_AI = (
    "This reads a lot like AI-generated writing. Automated checks like ours "
    "can be wrong, so if you wrote this yourself, you can ask for a person to "
    "review it."
)


def combine_signals(model_score: float, style_score: float) -> float:
    """The average, except that two signals in strong disagreement can only produce "unsure".

    Without that, 1.0 and 0.45 average to 0.725: an AI label while one method leans human.
    """
    score = config.WEIGHT_MODEL_SIGNAL * model_score + config.WEIGHT_STYLE_SIGNAL * style_score
    opposite_sides = (model_score - 0.5) * (style_score - 0.5) < 0
    if opposite_sides and abs(model_score - style_score) >= config.DISAGREEMENT_GAP:
        score = min(max(score, config.HUMAN_THRESHOLD), config.AI_THRESHOLD)
    return score


def score_to_label(score: float) -> tuple[str, str]:
    if score > config.AI_THRESHOLD:
        return "ai", LABEL_AI
    if score < config.HUMAN_THRESHOLD:
        return "human", LABEL_HUMAN
    return "unsure", LABEL_UNSURE
