import copy
import importlib.util
import re
from pathlib import Path

DEFAULT_BACKEND = "onnx" if importlib.util.find_spec("onnxruntime") else "torch"
DEFAULT_CONFIG = {
    "default": "tag",
    "aliases": {},
    "mask_char": "X",
    "min_score": 0.8,
    "labels": {"DATE": {"mode": "keep"}, "AMOUNT": {"mode": "keep"}, "AGE": {"mode": "keep"}},
}
MODES = {"tag", "partial", "full", "keep"}


def merge_config(user=None):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in (user or {}).items():
        if k == "labels":
            for label, opts in v.items():
                cfg["labels"][label] = {**cfg["labels"].get(label, {}), **opts}
        elif k == "aliases":
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    for label, opts in cfg["labels"].items():
        if opts.get("mode", cfg["default"]) not in MODES:
            raise ValueError(f"{label}: unknown mode {opts.get('mode')!r}; use one of {sorted(MODES)}")
    if cfg["default"] not in MODES:
        raise ValueError(f"unknown default mode {cfg['default']!r}")
    return cfg


def partial_mask(value, keep_last=4, keep_first=0, mask_char="X"):
    idx = [i for i, c in enumerate(value) if c.isalnum()]
    keep = set(idx[:keep_first]) | set(idx[len(idx) - keep_last:] if keep_last else [])
    return "".join(c if (i in keep or not c.isalnum()) else mask_char for i, c in enumerate(value))


def _never_partial(label, value):
    if label == "CARD_EXPIRY":
        return True
    digits = sum(c.isdigit() for c in value)
    return label == "SECRET" and digits == len(value) and digits in (3, 4)


def redact(text, entities, config=None):
    cfg = merge_config(config)
    entities = [{**e, "label": cfg["aliases"].get(e["label"], e["label"])} for e in entities]
    ents = sorted((e for e in entities if e.get("score", 1.0) >= cfg["min_score"]), key=lambda e: (e["start"], -e["end"]))
    kept = []
    for e in ents:
        if kept and e["start"] < kept[-1]["end"]:
            kept[-1]["end"] = max(kept[-1]["end"],e["end"])
            continue
        kept.append(e)
    counters, seen, mapping, out_ents = {}, {}, {}, []
    out, pos = [], 0
    for e in kept:
        label, value = e["label"], text[e["start"]:e["end"]]
        opts = cfg["labels"].get(label, {})
        mode = opts.get("mode", cfg["default"])
        key = (label, value)
        hidden = mode == "partial" and _never_partial(label, value)
        if mode == "keep":
            mask = value
        elif key in seen:
            mask = seen[key]
        else:
            if mode == "tag":
                counters[label] = counters.get(label, 0) + 1
                mask = f"[{label}_{counters[label]}]"
            elif mode == "partial":
                mask = partial_mask(value, 0 if hidden else opts.get("keep_last", 4), 0 if hidden else opts.get("keep_first", 0),
                                    opts.get("mask_char", cfg["mask_char"]))
            else:
                mask = "█" * len(value)
            seen[key] = mask
            if mode != "full" and not hidden:
                mapping.setdefault(mask, value)
        out.append(text[pos:e["start"]])
        out.append(mask)
        pos = e["end"]
        out_ents.append({"label": label, "start": e["start"], "end": e["end"], "text": value,
                         "score": round(float(e.get("score", 1.0)), 4), "mask": mask, "mode": mode})
    out.append(text[pos:])
    return {"redacted": "".join(out), "entities": out_ents, "mapping": mapping}


_TAG = re.compile(r"\[\s*([A-Za-z]+(?:_[A-Za-z]+)*)[\s_\-]?(\d+)\s*\]|\(\s*([A-Za-z]+(?:_[A-Za-z]+)*)[\s_\-]?(\d+)\s*\)"
                  r"|<\s*([A-Za-z]+(?:_[A-Za-z]+)*)[\s_\-]?(\d+)\s*>|\b([A-Z]+(?:_[A-Z]+)*)[_\-](\d+)\b")


def restore(text, mapping, report=False):
    tags = {re.sub(r"[^A-Z0-9]", "", k.upper()): v for k, v in mapping.items() if re.fullmatch(r"\[[A-Z_]+_\d+\]", k)}
    unknown = []

    def sub(m):
        name, num = next((m.group(i), m.group(i + 1)) for i in (1, 3, 5, 7) if m.group(i))
        norm = (name + num).upper().replace("_", "")
        if norm in tags:
            return tags[norm]
        if m.group(0).startswith(("[", "<")):
            unknown.append(m.group(0))
        return m.group(0)

    out = _TAG.sub(sub, text)
    for masked, original in sorted(((k, v) for k, v in mapping.items() if not k.startswith("[")), key=lambda kv: -len(kv[0])):
        out = out.replace(masked, original)
    return (out, unknown) if report else out


def default_model():
    here = Path(__file__).resolve().parent.parent
    return str(here) if (here / "onnx" / "model_int8.onnx").exists() else "unintellect/kavach-v1"


class Redactor:

    def __init__(self, model=None, config=None, device=None, window=1000, overlap=150, backend=None, onnx_threads=0):
        model = model or default_model()
        self.config = merge_config(config)
        self.window, self.overlap = window, overlap
        if (backend or DEFAULT_BACKEND) == "onnx":
            from .onnx_backend import OnnxNlp
            self.nlp = OnnxNlp(model, onnx_threads)
            return
        from transformers import pipeline
        extra = {"device": device} if device else {}
        self.nlp = pipeline("token-classification", model=model, aggregation_strategy="simple", **extra)
        if self.nlp.model.device.type == "cpu":
            self.nlp.model.float()

    def detect(self, text):
        spans, start = [], 0
        while True:
            end = min(len(text), start + self.window)
            if end < len(text):
                cut = max(text.rfind("\n", start + self.window // 2, end), text.rfind(" ", start + self.window // 2, end))
                end = cut if cut > start else end
            limit = min(512, getattr(self.nlp.model.config, "max_position_embeddings", 512))
            while end - start > 50 and len(self.nlp.tokenizer(text[start:end], verbose=False)["input_ids"]) > limit:
                shorter = start + (end - start) * 3 // 4
                cut = max(text.rfind("\n", start + (end - start) // 2, shorter), text.rfind(" ", start + (end - start) // 2, shorter))
                end = cut if cut > start else shorter
            for e in self.nlp(text[start:end]):
                s, t = start + int(e["start"]), start + int(e["end"])
                while s < t and text[s].isspace():
                    s += 1
                spans.append({"label": e["entity_group"], "start": s, "end": t, "score": float(e["score"])})
            if end >= len(text):
                break
            start = max(end - min(self.overlap, (end - start) // 3), start + 1)
        spans.sort(key=lambda x: (x["start"], -x["end"]))
        merged = []
        for s in spans:
            if merged and s["start"] <= merged[-1]["end"] and s["label"] == merged[-1]["label"]:
                merged[-1]["end"] = max(merged[-1]["end"], s["end"])
                merged[-1]["score"] = max(merged[-1]["score"], s["score"])
            else:
                merged.append(dict(s))
        return merged

    def redact(self, text, config=None):
        cfg = self.config if config is None else merge_config({**self.config, **config})
        return redact(text, self.detect(text), cfg)
