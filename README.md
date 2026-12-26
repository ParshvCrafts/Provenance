# Provenance

An AI-writing detector that would rather say "I can't tell" than accuse someone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/one-word-dark.png">
  <img src="docs/assets/one-word-light.png" width="760" alt="A paragraph by a careful non-native English writer with the word But crossed out. The score is 0.702, just inside the AI zone.">
</picture>

*With the word "But", this paragraph scores 0.694: can't tell. Without it, 0.702: AI. Eight of its 83 words have that effect.*

Provenance scores a text from 0 (reads like a person) to 1 (reads like AI), explains the result in plain words, and
lets the writer appeal. It runs on your machine, with no API key.

It's also a study of how these tools get people wrong. **A score measures the text. It is not evidence about
who wrote it**, and nothing here should be used to punish anyone.

**[Try it in your browser](https://parshvpatel.com/writing/ai-writing-detector-false-accusations)**: the blog post runs
the whole detector on your device and never sends your text anywhere.

## Quick start

Python 3.11 to 3.13. The first check downloads GPT-2, about 550 MB.

```bash
git clone https://github.com/ParshvCrafts/Provenance
cd Provenance
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m provenance check "The first month was hard. I missed my mother's cooking, and the rain never stopped. My neighbor taught me the bus routes, one per evening, until I could cross the whole city alone."
```

```text
unsure  0.5276   (GPT-2 0.4697, style 0.5855)
We can't tell whether this was written by a person or with help from AI. A lot of people's own
writing ends up here, so this is not a judgment about the writer, only a sign that our check
couldn't decide.
```

From Python:

```python
from provenance import check

result = check(text)   # result.guess, result.score, result.model_score, result.style_score, result.label
```

As a local web service with appeals, rate limits and an audit log: `python -m provenance serve`. See [docs/api.md](docs/api.md).

## How it works

```mermaid
flowchart LR
    T[Text] --> G["Signal one: GPT-2<br/>how predictable is each word?"]
    T --> S["Signal two: style<br/>sentence rhythm, repeated words"]
    G --> C{Strong<br/>disagreement?}
    S --> C
    C -- no --> A[Average]
    C -- yes --> U["Average, kept inside<br/>can't tell"]
    A --> L["below 0.35: human<br/>0.35 to 0.70: can't tell<br/>above 0.70: AI"]
    U --> L
```

- **Predictability.** GPT-2 reads the first 400 tokens and measures how surprised it is (perplexity). Language models pick
  likely words, so their text is easy to predict. So is plain, careful English by a person.
- **Style.** How much sentence lengths vary, and how often words repeat within a 50-word window.
- **An uneven line.** Missing some AI text costs little. Accusing a person costs that person a lot. So "AI" needs a
  stronger score than "human" does.
- **Disagreement means no verdict.** If the two signals point in opposite directions and are at least 0.4 apart, the answer
  is always "can't tell".
- **No rhythm from too few sentences.** Three sentences of similar length once got *The Wizard of Oz* called AI. Under
  five sentences, rhythm no longer counts for either side.

Every number, with its reason, is in [`provenance/config.py`](provenance/config.py).

## What the numbers say

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/groups-dark.png">
  <img src="docs/assets/groups-light.png" width="760" alt="Dot plots of scores. At a cutoff of 0.70, 5 of 91 non-native student essays, 0 of 88 US eighth-grade essays and 100 of 176 GPT-3 texts are called AI.">
</picture>

| Texts | n | AI | Can't tell | Human |
|---|--:|--:|--:|--:|
| TOEFL essays by non-native speakers | 91 | **5** | 86 | **0** |
| Essays by US 8th graders | 88 | **0** | 69 | **19** |
| The same US essays, wording simplified by ChatGPT | 88 | 37 | 51 | 0 |
| GPT-3 essays and abstracts | 176 | 100 | 76 | 0 |
| Paragraphs from 22 old books | 5,658 | 3 | 3,968 | 1,687 |

The first four rows use the public data of [Liang et al. 2023](https://arxiv.org/abs/2304.02819). None of those
essays were used to tune the detector.

Look at the "human" column. The detector rarely accuses non-native writers, but it never once cleared one either. The groups
also differ in age, topic and length, and they are small, so this is a warning sign, not a measured rate of bias.
[docs/evaluation.md](docs/evaluation.md) has the method, the attacks it fails, and research that found no such bias.

## Status

**Verified:** 72 unit and API tests. Every table here comes from a script in [`evals/`](evals), with row-level scores in
[`evals/results/`](evals/results). The browser version gave the same label as this code on all 53 evaluation texts, with
scores within 0.005.

**Known limits**

- Easy to fool. Eight of ten rewriting attacks got AI text past it, mostly as "can't tell".
- English only, and at least 20 words.
- The style anchors come from six texts. They are a starting point, not a trained model.
- The AI texts tested are from 2023 or earlier models, plus a few chatbot samples. Newer models may score differently.
- The service is built for one machine. It has no login, and `/log` is open to anyone who can reach it.

## Layout

```text
provenance/   the detector: model.py and style.py (signals), scoring.py (rule and labels), service.py (HTTP), audit.py
evals/        fixed texts, 24 attacks, the public-data runs and their results
browser/      packs GPT-2 for the browser and compares it with the original
tests/        python -m unittest discover -t . -s tests
docs/         API, evaluation, and the original coursework
```

## Origin and license

Provenance started as a project in a CodePath course and has since been restructured and extended as a personal project.
The course supplied the first signal, the sentence and word splitters, a service skeleton with its audit log, and the attack texts. The style
measures, the disagreement rule, the labels, the appeals, the tests, the evaluation and the browser version were added in this project.
[NOTICE.md](NOTICE.md) lists which parts are which.

My own work is under the [MIT License](LICENSE). The course's parts have no license, so please ask CodePath before reusing those.
