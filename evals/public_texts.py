"""Test the detector on public writing it was never tuned on.

    git clone https://github.com/Weixin-Liang/ChatGPT-Detector-Bias
    python -m evals.public_texts essays ChatGPT-Detector-Bias
    python -m evals.public_texts books

`essays` uses the data of Liang et al. 2023 (arXiv 2304.02819). Results hold scores and lengths
only: the essays belong to the students who wrote them. `books` downloads 22 books from Project
Gutenberg, all published years before chatbots, and scores every paragraph of 80 to 250 words.
"""

import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

from provenance import check, config, style

OUT = Path("evals/results")
ESSAYS = {
    "toefl": "Human_Data/TOEFL_real_91", "us_8th_grade": "Human_Data/HewlettStudentEssay_real_88",
    "us_simplified_by_chatgpt": "Human_Data/HewlettStudentEssay_GPTsimplify_88",
    "us_college_essays": "Human_Data/CollegeEssay_real_70", "course_abstracts": "Human_Data/CS224N_real_145",
    "gpt3_college_essays": "GPT_Data/CollegeEssay_gpt3_31", "gpt3_abstracts": "GPT_Data/CS224N_gpt3_145",
}
BOOKS = [11, 23, 55, 74, 84, 113, 148, 205, 219, 308, 768, 910, 1260, 1342, 1661, 1952, 2701, 2814, 4217, 5200, 7849, 45502]


def cut(text: str, words: int) -> str:
    """Whole sentences up to the one that reaches `words`."""
    kept, total = [], 0
    for sentence in style.sentences(text):
        kept.append(sentence)
        total += len(style.words(sentence))
        if total >= words:
            break
    return " ".join(kept)


def score(name: str, texts: list[tuple[str, str]]) -> dict:
    rows = []
    for source, text in texts:
        if len(style.words(text)) >= config.MIN_WORDS:
            r = check(text)
            rows.append({"source": source, "starts": text[:60] if name == "books" else None, "words": len(style.words(text)), "model": r.model_score,
                         "style": r.style_score, "score": r.score, "guess": r.guess})
    c = Counter(r["guess"] for r in rows)
    print(f"{name:32} n={len(rows):5}  ai {c['ai']:3}  unsure {c['unsure']:4}  human {c['human']:3}", flush=True)
    return {"n": len(rows), "ai": c["ai"], "unsure": c["unsure"], "human": c["human"], "rows": rows}


def essays(root: Path) -> dict:
    out = {}
    for name, folder in ESSAYS.items():
        docs = json.loads((root / "Data_and_Results" / folder / "data.json").read_text(encoding="utf-8"))
        texts = [(name, d["document"] if isinstance(d, dict) else d) for d in docs]
        out[name] = score(name, texts)
        if name in ("toefl", "us_8th_grade"):
            out[name + "_110_words"] = score(name + "_110_words", [(s, cut(t, 110)) for s, t in texts])
    return out


def books() -> dict:
    found = []
    for number in BOOKS:
        with urllib.request.urlopen(f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt") as r:
            raw = r.read().decode("utf-8-sig")
        body = raw[re.search(r"\*\*\* ?START.*?\*\*\*", raw).end():re.search(r"\*\*\* ?END", raw).start()]
        paragraphs = [re.sub(r"\s+", " ", p).replace("_", "").strip() for p in re.split(r"\r?\n\s*\r?\n", body)]
        paragraphs = [p for p in paragraphs if 80 <= len(p.split()) <= 250 and p[-1] in '.!?"”']
        found += [(str(number), p) for p in paragraphs]
        time.sleep(1)  # be polite to a free library
    return {"books": score("books", found)}


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else ""
    if kind == "essays" and len(sys.argv) == 3:
        result = essays(Path(sys.argv[2]))
    elif kind == "books":
        result = books()
    else:
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{kind}.json").write_text(json.dumps(result, indent=0) + "\n", encoding="utf-8")
