"""How far does a small GPT-2 drift from the full one? Compares final scores and labels.

    pip install onnx onnxruntime
    python browser/compare.py out/gpt2-surprise.bin        our packed file
    python browser/compare.py path/to/any-gpt2.onnx        any GPT-2 export that returns logits
"""

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.run import cases  # noqa: E402
from provenance import config, model, scoring, style  # noqa: E402


def unpack(path: Path) -> tuple[bytes, bytes]:
    """The file's graph, and its weights as 32-bit floats. Mirrors what the web page does."""
    blob = path.read_bytes()
    size = struct.unpack("<I", blob[4:8])[0]
    head, data = json.loads(blob[8:8 + size]), memoryview(blob)[8 + size:]
    out = np.empty(head["unpacked"] // 4, np.float32)
    for t in head["tensors"]:
        n = math.prod(t["dims"])
        if "raw" in t:
            w = np.frombuffer(data, np.float32, n, t["raw"])
        else:
            rows, cols = t["dims"]
            blocks = -(-rows // t["block"])
            p = np.frombuffer(data, np.float32, blocks * 2 * cols, t["params"]).reshape(blocks, 2, cols)
            p = np.repeat(p, t["block"], axis=0)[:rows]
            w = (np.frombuffer(data, np.uint8, n, t["codes"]).reshape(rows, cols) - p[:, 1]) * p[:, 0]
        out[t["at"] // 4:t["at"] // 4 + n] = w.ravel()
    start, length = head["graph"]
    return bytes(data[start:start + length]), out.tobytes()


def load(path: Path):
    options = ort.SessionOptions()
    if path.suffix == ".bin":
        graph, weights = unpack(path)
        options.add_external_initializers_from_files_in_memory(["w.bin"], [weights], [len(weights)])
        session = ort.InferenceSession(graph, options)
        return lambda ids: float(session.run(None, {"ids": ids})[0].mean())
    session = ort.InferenceSession(str(path), options)
    names = {i.name for i in session.get_inputs()}

    def surprise(ids):
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "position_ids": np.arange(ids.shape[1])[None]}
        logits = session.run([session.get_outputs()[0].name], {k: v for k, v in feed.items() if k in names})[0][0, :-1]
        logits = logits.astype(np.float64)
        logits -= logits.max(-1, keepdims=True)
        chosen = logits[np.arange(len(logits)), ids[0, 1:]]
        return float((np.log(np.exp(logits).sum(-1)) - chosen).mean())
    return surprise


def main(path: Path):
    surprise, tokenizer = load(path), model.load()[1]
    drift, changed = [], []
    for _, name, text in cases():
        style_score = round(style.style_signal(text), 4)
        ids = np.array([tokenizer(text, truncation=True, max_length=config.MAX_TOKENS)["input_ids"]], np.int64)
        full, small = (round(scoring.combine_signals(m, style_score), 4) for m in
                       (model.model_signal(text), model.perplexity_to_score(math.exp(surprise(ids)))))
        drift.append(abs(full - small))
        if scoring.score_to_label(full)[0] != scoring.score_to_label(small)[0]:
            changed.append(f"{name} {full} -> {small}")
    print(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB, {len(drift)} texts, "
          f"worst drift {max(drift):.4f}, mean {np.mean(drift):.4f}, labels changed {len(changed)} {changed}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
