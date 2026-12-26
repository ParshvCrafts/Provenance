# Which parts are whose

The MIT license in this repository covers the work of Parshv Patel. It does not cover the parts below, which came from
CodePath's course and starter repository. They have no license, so all rights stay with their authors.

| Part | Where |
|---|---|
| The GPT-2 perplexity signal, its midpoint and steepness | `provenance/model.py` and the matching values in `provenance/config.py` |
| The sentence and word splitters | `sentences()` and `words()` in `provenance/style.py` |
| The audit log's design and most of its code | `provenance/audit.py` |
| The outline of the Flask app and the plain weighted average | filled in and rewritten in `provenance/service.py` and `provenance/scoring.py` |
| The attack texts | `evals/attacks.csv` |

The exact starting point is commit `9ecb964`.

Other sources:

- **GPT-2** is by OpenAI, downloaded from Hugging Face when first used. It is not stored here.
- **The student essays and GPT-3 texts** belong to their authors. They come from
  [Liang et al. 2023](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias). Only scores and lengths are stored here.
- **The books** come from [Project Gutenberg](https://www.gutenberg.org). Only scores and the first 60 characters of each
  paragraph are stored here. Two of them are modern translations.
