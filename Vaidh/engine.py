"""Public library only. All offsets refer to the original Unicode text."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AS = ROOT / "assets"
RES = ROOT / "results"


def rows(path):
    return [json.loads(l) for l in (DATA / path).read_bytes().splitlines()]


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def compact(s):
    return " ".join(s.split())


@lru_cache(None)
def corpus():
    return {d["document_id"]: d for d in rows("clean_corpus/documents.jsonl")}


@lru_cache(None)
def chunks():
    items = []
    for k, d in corpus().items():
        t = d["text"]
        words = list(re.finditer(r"\S+", t))
        for i in range(0, len(words), 95):
            a = words[i].start()
            b = words[min(i + 135, len(words)) - 1].end()
            items.append((k, a, b))
            if b == words[-1].end():
                break
    return items


def passage(i):
    k, a, b = chunks()[i]
    return corpus()[k]["text"][a:b]


@lru_cache(None)
def network(name):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = min(6, os.cpu_count() or 2)
    folder = AS / name
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(max_length={"dense": 256, "meeting": 128}.get(name, 256))
    tok.enable_padding(length=128 if name == "meeting" else None)
    return tok, ort.InferenceSession(
        str(folder / "model.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
    )


def infer(name, texts):
    tok, net = network(name)
    enc = tok.encode_batch(texts)
    feed = {
        k: np.asarray([getattr(e, v) for e in enc], dtype=np.int64)
        for k, v in [
            ("input_ids", "ids"),
            ("attention_mask", "attention_mask"),
            ("token_type_ids", "type_ids"),
        ]
    }
    y = net.run(None, {x.name: feed[x.name] for x in net.get_inputs()})[0]
    if name != "dense":
        return y
    if y.ndim == 3:
        mask = feed["attention_mask"][..., None].astype("float32")
        y = (y * mask).sum(1) / mask.sum(1)
    return y / np.maximum(1e-9, np.linalg.norm(y, axis=1, keepdims=True))


def index():
    import time

    t = time.time()
    n = len(chunks())
    print("passages", n)
    dest = AS / "vectors.npy"
    mat = np.empty((n, 384), dtype="float32")
    order = sorted(range(n), key=lambda i: len(passage(i)))
    for a in range(0, n, 32):
        ids = order[a : a + 32]
        mat[ids] = infer("dense", [passage(i) for i in ids])
        if a % 512 == 0:
            print(a, round(time.time() - t, 1), flush=True)
    np.save(dest, mat)


if __name__ == "__main__":
    index()
