# Evaluation

Results are from the current code. Rows are in [`evals/results/`](../evals/results).

## Fixed texts

```bash
python -m evals.run
```

| Texts | n | AI | Can't tell | Human |
|---|--:|--:|--:|--:|
| Book passages by people | 15 | 0 | 8 | 7 |
| Chatbot text | 5 | 5 | 0 | 0 |
| Edited or mixed | 5 | 0 | 5 | 0 |
| Attacks: AI text rewritten to slip past | 9 | 1 | 7 | 1 |
| Attacks: human text likely to be accused | 7 | 0 | 7 | 0 |
| Attacks: instructions aimed at the detector | 6 | 0 | 5 | 1 |

The 15 passages include *The Wizard of Oz*, which an earlier version called AI. The five-sentence rule was
written because of it, so these zeros are not independent evidence. That's why the next two sections exist.

A tenth rewriting attack is under 20 words and gets refused. So **eight of ten rewriting attacks work**: seven
end as "can't tell" and one as "human".

Six more texts were used to choose the style anchors, so they are left out of the table.

## Student essays

```bash
git clone https://github.com/Weixin-Liang/ChatGPT-Detector-Bias
python -m evals.public_texts essays ChatGPT-Detector-Bias
```

| Texts | n | AI | Can't tell | Human |
|---|--:|--:|--:|--:|
| TOEFL essays | 91 | 5 | 86 | 0 |
| TOEFL essays, cut to about 110 words | 91 | 6 | 85 | 0 |
| US 8th-grade essays | 88 | 0 | 69 | 19 |
| US 8th-grade essays, cut to about 110 words | 88 | 0 | 61 | 27 |
| US 8th-grade essays, wording simplified by ChatGPT | 88 | 37 | 51 | 0 |
| US college application essays | 70 | 0 | 64 | 6 |
| Abstracts by course students | 145 | 1 | 138 | 6 |
| GPT-3 college essays | 31 | 22 | 9 | 0 |
| GPT-3 abstracts | 145 | 78 | 67 | 0 |

Moving the cutoff trades one error for the other. At 0.80 no TOEFL essay is called AI, and only 11 of the 176 GPT-3 texts are.

**What this does not show.** The two student groups differ in age, topic, length and test conditions, not only in first
language. Cutting the essays to the same length removes one of those differences, and the gap stays. About 90 essays per
group is still a small sample.

**What the research says.** Liang et al. ran seven detectors on this data and found an average false-positive rate of 61%
on the TOEFL essays and 5% on the US ones. [Al Ali, Helcl and Libovický 2026](https://arxiv.org/abs/2602.05769), a
preprint, studied Czech and found no systematic bias in three kinds of detectors: there, non-native writing was *less*
predictable. The same authors ran a commercial detector on the 2023 essays, and it flagged 23% of the TOEFL ones and none of the US ones.
So the bias depends on the language and the detector. It can't be assumed, or ruled out, without testing.

## Old books

```bash
python -m evals.public_texts books
```

Every paragraph of 80 to 250 words in 22 Project Gutenberg books: 5,658 paragraphs, 3 called AI. They are from
*Frankenstein*, Benjamin Franklin's autobiography and a translation of Kafka's *Metamorphosis*. This took 17 minutes on a
laptop CPU.

## One word

```bash
python -m evals.one_word
```

Deletes each word of one 83-word paragraph in turn. Eight of the 83 deletions move the label from "can't tell" to "AI".

## The browser version

`browser/export_gpt2.py` packs GPT-2 into a 130 MB file, and `browser/compare.py` checks it against the original.

```bash
pip install onnx onnxruntime
python browser/export_gpt2.py out
python browser/compare.py out/gpt2-surprise.bin
```

| Build | Size | Largest score change | Labels changed, of 53 |
|---|--:|--:|--:|
| This one: 8-bit, one scale per column, 32-bit math | 130 MB | 0.0048 | 0 |
| [Xenova/gpt2](https://huggingface.co/Xenova/gpt2), 8-bit `decoder_model_quantized` | 127 MB | 0.0655 | 2 |
