"""Signal one: how predictable is this text to GPT-2? Runs locally.

Language models write likely words, so their text tends to be easy to predict. So does plain,
careful writing by people, which is why this signal alone must never decide anything.
"""

import math

from . import config

_model = _tokenizer = None


class DetectorUnavailable(RuntimeError):
    """GPT-2 couldn't be loaded, usually because it isn't downloaded yet."""


def load():
    """Load GPT-2 once and keep it. The first call downloads about 550 MB."""
    global _model, _tokenizer
    if _model is None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.set_num_threads(config.TORCH_THREADS)
            _tokenizer = AutoTokenizer.from_pretrained(config.MODEL)
            _model = AutoModelForCausalLM.from_pretrained(config.MODEL).eval()
        except Exception as exc:  # noqa: BLE001  missing package, no network, no disk
            raise DetectorUnavailable(f"Couldn't load {config.MODEL}: {exc}") from exc
    return _model, _tokenizer


def is_loaded() -> bool:
    return _model is not None


def perplexity(text: str) -> float:
    """How surprised GPT-2 is by the first MAX_TOKENS tokens. Lower is more predictable."""
    model, tokenizer = load()
    import torch
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=config.MAX_TOKENS)["input_ids"]
    if ids.shape[1] < 3:
        raise ValueError("Text is too short to score.")
    with torch.no_grad():
        return math.exp(model(ids, labels=ids).loss.item())


def perplexity_to_score(ppl: float) -> float:
    """Logistic curve on log-perplexity: 0.5 at the midpoint, towards 1 as text gets predictable."""
    return round(1 / (1 + (ppl / config.PERPLEXITY_MIDPOINT) ** config.PERPLEXITY_STEEPNESS), 4)


def model_signal(text: str) -> float:
    return perplexity_to_score(perplexity(text))
