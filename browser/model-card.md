---
license: mit
base_model: openai-community/gpt2
base_model_relation: quantized
language: en
tags: [gpt2, perplexity, quantized, browser]
---
# GPT-2 for measuring surprise in a web page

GPT-2 small packed into one 130 MB file. Given token ids, it returns how surprised GPT-2 was by each next token, and
nothing else. It runs in [this blog post](https://parshvpatel.com/writing/ai-writing-detector-false-accusations), on the
reader's own device.

- **Format:** a custom container, not a standard ONNX file. It holds the ONNX graph, 8-bit weights with one scale per
  column, and the tokenizer's merge list. The layout is described in
  [`export_gpt2.py`](https://github.com/ParshvCrafts/Provenance/blob/main/browser/export_gpt2.py), which also recreates the file.
- **Accuracy:** on 53 English texts, the final scores of the [Provenance](https://github.com/ParshvCrafts/Provenance)
  detector moved by 0.0048 at most, and no label changed.
- **SHA-256:** `fa6780f3211cd5b438a6eb406055dd23342d40c03d935f0700d657ca18c1a936`

The original model is by OpenAI, released under the MIT license.

Please don't use perplexity as proof that a person used AI. Plain, careful writing is predictable too.
