import json
import os
from types import SimpleNamespace

FILES = ("onnx/model_int8.onnx", "onnx/tokenizer.json", "onnx/config.json")
STRIP = " \t\n,.;:()\"'"


def _paths(model):
    if os.path.isdir(model):
        return [os.path.join(model, f) for f in FILES]
    from huggingface_hub import hf_hub_download
    return [hf_hub_download(model, f) for f in FILES]


class OnnxNlp:

    def __init__(self, model, threads=0):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        weights, tok, cfg = _paths(model)
        self.np = np
        self.tok = Tokenizer.from_file(tok)
        self.tok.no_padding()
        counter = Tokenizer.from_file(tok)
        counter.no_padding()
        self.tokenizer = _Counter(counter)
        self.tok.enable_truncation(512)
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
        self.labels = {int(k): v for k, v in json.load(open(cfg))["id2label"].items()}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(weights, opts, providers=["CPUExecutionProvider"])

    def __call__(self, text):
        np = self.np
        enc = self.tok.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        best = p.argmax(-1)
        found, previous = [], None
        for k, (a, b) in enumerate(enc.offsets):
            if enc.special_tokens_mask[k]:
                continue
            label = self.labels[int(best[k])]
            if label == "O":
                previous = None
                continue
            begin, kind = label.split("-", 1)
            if previous == kind and begin != "B":
                found[-1]["end"] = b
                found[-1]["scores"].append(float(p[k, best[k]]))
            else:
                found.append({"entity_group": kind, "start": a, "end": b, "scores": [float(p[k, best[k]])]})
            previous = kind
        out = []
        for e in found:
            while e["start"] < e["end"] and text[e["start"]] in STRIP:
                e["start"] += 1
            while e["end"] > e["start"] and text[e["end"] - 1] in STRIP:
                e["end"] -= 1
            scores = e.pop("scores")
            e["score"] = sum(scores) / len(scores)
            if e["end"] > e["start"]:
                out.append(e)
        return out


class _Counter:

    def __init__(self, tok):
        self.tok = tok

    def __call__(self, text, verbose=False):
        return {"input_ids": self.tok.encode(text).ids}
