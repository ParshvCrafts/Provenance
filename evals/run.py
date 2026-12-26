"""Score every fixed text and attack, and print the table in docs/evaluation.md.

    python -m evals.run                    print the results
    python -m evals.run --golden out.json  also save exact scores and tokens, for checking ports
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from provenance import check, config, model, style
from . import texts

ATTACKS = Path(__file__).with_name("attacks.csv")


def cases():
    for group in ("CALIBRATION", "HUMAN", "AI", "MIXED"):
        for name, text in getattr(texts, group).items():
            yield group.lower(), name, text
    with ATTACKS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if len(style.words(row["text"])) >= config.MIN_WORDS:
                yield row["family"], row["id"], row["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path)
    args = parser.parse_args()
    golden, labels = [], {}
    for group, name, text in cases():
        r = check(text)
        labels.setdefault(group, Counter())[r.guess] += 1
        print(f"{group:17} {name:18} GPT-2 {r.model_score:.4f}  style {r.style_score:.4f}  score {r.score:.4f}  {r.guess}")
        if args.golden:
            ids = model.load()[1](text, truncation=True, max_length=config.MAX_TOKENS)["input_ids"]
            golden.append({"id": name, "group": group, "text": text, "ids": ids, "model": r.model_score,
                           "style": r.style_score, "score": r.score, "guess": r.guess})
    print()
    for group, c in labels.items():
        print(f"{group:17} {sum(c.values()):3} texts: {c['ai']} ai, {c['unsure']} unsure, {c['human']} human")
    if args.golden:
        args.golden.write_text(json.dumps(golden, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
