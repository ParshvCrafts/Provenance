"""Pack GPT-2 small into one file a web page can download: about 130 MB instead of 550.

    pip install onnx
    python browser/export_gpt2.py out/

The page needs one number per token (how surprised GPT-2 was), so the graph returns that and
nothing else. Weights travel as 8-bit integers and become 32-bit floats again in the browser.

The detail that matters: a byte has 256 steps. Spreading them over a whole weight table moves final
scores by up to 0.031 on the evaluation texts and changes 2 labels. One scale per column (in blocks
of 256 rows for the word table), with 32-bit math in the browser, keeps that to 0.005 and 0 labels.
compare.py measures it.

File layout: b"PGPT", header length (uint32), JSON header, padding to 4 bytes, then sections the
header points at (offsets count from the end of the padding).
"""

import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from huggingface_hub import hf_hub_download
from onnx import TensorProto, numpy_helper
from transformers import AutoModelForCausalLM

BLOCK = 256
MAX_TOKENS = 400


class Surprise(torch.nn.Module):
    """GPT-2's forward pass written out: token ids in, -log p(next token) out."""

    def __init__(self):
        super().__init__()
        for name, value in AutoModelForCausalLM.from_pretrained("gpt2").state_dict().items():
            if name.startswith("transformer."):
                self.register_buffer(name[12:].replace(".", "_"), value.clone())

    def forward(self, ids):
        length = ids.shape[1]

        def norm(x, name):
            return torch.nn.functional.layer_norm(
                x, (768,), getattr(self, name + "_weight"), getattr(self, name + "_bias"), 1e-5)

        def dense(x, name):
            return x @ getattr(self, name + "_weight") + getattr(self, name + "_bias")

        x = self.wte_weight[ids] + self.wpe_weight[:length]
        mask = torch.triu(torch.full((MAX_TOKENS, MAX_TOKENS), -1e4), 1)[:length, :length]
        for i in range(12):
            h = f"h_{i}_"
            q, k, v = (t.reshape(1, -1, 12, 64).transpose(1, 2)
                       for t in dense(norm(x, h + "ln_1"), h + "attn_c_attn").split(768, -1))
            attention = torch.softmax(q @ k.transpose(-1, -2) / 8.0 + mask, -1) @ v
            x = x + dense(attention.transpose(1, 2).reshape(1, -1, 768), h + "attn_c_proj")
            hidden = torch.nn.functional.gelu(dense(norm(x, h + "ln_2"), h + "mlp_c_fc"), approximate="tanh")
            x = x + dense(hidden, h + "mlp_c_proj")
        logits = norm(x, "ln_f")[:, :-1] @ self.wte_weight.t()
        return -torch.log_softmax(logits, -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def quantize(w: np.ndarray, block: int) -> tuple[bytes, bytes]:
    """Per block of rows and per column: scale and zero point, then one byte per weight."""
    params, codes = [], []
    for start in range(0, len(w), block):
        part = w[start:start + block]
        low, high = np.minimum(part.min(0), 0), np.maximum(part.max(0), 0)
        scale = np.maximum((high - low) / 255, 1e-9).astype(np.float32)
        zero = np.round(-low / scale).astype(np.float32)
        params += [scale, zero]
        codes.append(np.clip(np.round(part / scale) + zero, 0, 255).astype(np.uint8))
    return np.concatenate(params).tobytes(), np.concatenate(codes).tobytes()


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = f"{tmp}/raw.onnx"
        torch.onnx.export(Surprise().eval(), (torch.randint(0, 50000, (1, 37)),), raw, input_names=["ids"],
                          output_names=["nll"], dynamic_axes={"ids": {1: "t"}, "nll": {1: "u"}},
                          opset_version=17, dynamo=False, do_constant_folding=False)
        graph = onnx.load(raw)

    data, tensors, unpacked = bytearray(), [], 0

    def add(section: bytes) -> int:
        start = len(data)
        data.extend(section + b"\0" * (-len(section) % 4))
        return start

    for tensor in graph.graph.initializer:
        w = numpy_helper.to_array(tensor)
        if w.size < 1024:
            continue
        w = w.astype(np.float32)
        entry = {"dims": list(w.shape), "at": unpacked}
        if w.ndim == 2 and tensor.name != "wpe_weight":
            entry["block"] = BLOCK if tensor.name == "wte_weight" else len(w)
            params, codes = quantize(w, entry["block"])
            entry["params"], entry["codes"] = add(params), add(codes)
        else:
            entry["raw"] = add(w.tobytes())
        tensors.append(entry)
        tensor.ClearField("raw_data")
        tensor.ClearField("float_data")
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", "w.bin"), ("offset", unpacked), ("length", w.size * 4)):
            item = tensor.external_data.add()
            item.key, item.value = key, str(value)
        unpacked += w.size * 4

    graph_bytes = graph.SerializeToString()
    merges = Path(hf_hub_download("gpt2", "merges.txt")).read_text(encoding="utf-8").split("\n", 1)[1].encode()
    header = {"unpacked": unpacked, "tensors": tensors, "graph": [add(graph_bytes), len(graph_bytes)],
              "merges": [add(merges), len(merges)]}
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 4)
    blob = b"PGPT" + struct.pack("<I", len(text)) + text + bytes(data)
    (out / "gpt2-surprise.bin").write_bytes(blob)
    print(f"{len(blob):,} bytes  sha256 {hashlib.sha256(blob).hexdigest()}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "out"))
