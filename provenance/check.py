"""The whole detector in one call: text in, two signals, one score, one label."""

from dataclasses import dataclass

from . import model, scoring, style


@dataclass(frozen=True)
class Result:
    guess: str          # "human", "unsure" or "ai"
    score: float        # 0 reads like a person, 1 reads like AI
    model_score: float  # how predictable the text is to GPT-2
    style_score: float  # how even its sentences and how varied its words are
    label: str          # the sentence a person sees


def check(text: str) -> Result:
    text = text.strip()  # GPT-2 counts a trailing space as a token
    # Rounded before labelling, so the label always agrees with the number shown.
    model_score = model.model_signal(text)
    style_score = round(style.style_signal(text), 4)
    score = round(scoring.combine_signals(model_score, style_score), 4)
    guess, label = scoring.score_to_label(score)
    return Result(guess, score, model_score, style_score, label)
