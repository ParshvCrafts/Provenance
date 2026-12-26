"""Delete each word of a paragraph in turn and see which deletions change the label.

    python -m evals.one_word                 the careful-English sample from evals/attacks.csv
    python -m evals.one_word "your text"
"""

import csv
import re
import sys

from provenance import check


def without(text: str, i: int) -> str:
    """Drop word i. Its punctuation moves to the word before; a new first word gets a capital."""
    words = text.split()
    tail = re.search(r"[.,!?;:]*$", words[i]).group()
    starts_sentence = i == 0 or words[i - 1][-1] in ".!?"
    if tail and not starts_sentence:
        words[i - 1] += tail
    del words[i]
    if starts_sentence and i < len(words):
        words[i] = words[i][0].upper() + words[i][1:]
    return " ".join(words)


def main() -> None:
    if len(sys.argv) > 1:
        text = sys.argv[1]
    else:
        with open("evals/attacks.csv", encoding="utf-8", newline="") as f:
            text = next(r["text"] for r in csv.DictReader(f) if r["id"] == "FP03")
    base, words = check(text), text.split()
    print(f"as written: {base.guess} {base.score:.4f}, {len(words)} words\n")
    flips = 0
    for i, word in enumerate(words):
        r = check(without(text, i))
        if r.guess != base.guess:
            flips += 1
            print(f"without {word!r} (word {i + 1}): {r.guess} {r.score:.4f}")
    print(f"\n{flips} of {len(words)} single deletions change the label")


if __name__ == "__main__":
    main()
