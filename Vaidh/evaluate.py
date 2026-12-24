"""Repeatable evidence checks. Public references are read only for scoring and graph membership."""

import hashlib
import json
import os
import platform
import statistics
import time
from collections import Counter

import psutil
from rapidfuzz.distance import Levenshtein

from engine import DATA, RES, ROOT, chunks, compact, corpus, rows, save
from evidence import claims, extract, files, issue, meeting, minutes, payment, read
from search import allowed, expand, graph, repeat_query, rerank, retrieve, vectors


def score(pool, refs):
    seen = set()
    rr = 0
    pred = []
    for rank, (i, value) in enumerate(pool, 1):
        k, a, b = chunks()[i]
        hits = []
        for j, r in enumerate(refs):
            overlap = max(0, min(b, r["offset_end"]) - max(a, r["offset_start"]))
            if (
                k == r["document_id"]
                and corpus()[k]["text_sha256"] == r["text_sha256"]
                and overlap >= 0.35 * (r["offset_end"] - r["offset_start"])
            ):
                hits.append(j)
                if rank <= 5:
                    seen.add(j)
                    rr = rr or 1 / rank
        pred.append(dict(pid=i, document=k, start=a, end=b, score=value, hits=hits))
    return dict(recall=len(seen) / len(refs), mrr=rr, order=pred)


def benchmark():
    queries = rows("evaluation/retrieval_queries.jsonl")
    queries[-1]["question"] = issue(read("a", "petition.pdf"))
    refs = {
        r["query_id"]: r["relevant_passages"]
        for r in rows("evaluation/retrieval_reference_passages.jsonl")
    }
    assert (
        len(corpus()) == 244
        and sum(len(d["text"].split()) for d in corpus().values()) == 1000000
    )
    assert (
        len(vectors()) == len(chunks()) and len(set(k for k, a, b in chunks())) == 244
    )
    save(RES / "graph.json", dict(zip(["members", "edges"], graph())))
    results = {}
    for q in queries:
        k = q["query_id"]
        print(k, flush=True)
        runs = {mode: retrieve(q, mode) for mode in ["Sparse", "Dense", "Hybrid"]}
        if k in ("Q01", "Q03", "Q09"):
            runs["Graph"] = expand(q, runs["Hybrid"])[0]
        for name in "AB":
            runs[name] = rerank(q, runs["Hybrid"], name)
            assert set(dict(runs[name])) == set(dict(runs["Hybrid"]))
        assert all(
            allowed(chunks()[i][0], q) for pool in runs.values() for i, _ in pool
        )
        results[k] = {n: score(p, refs[k]) for n, p in runs.items()}
    avg = {}
    for name in results["Q01"]:
        group = [v[name] for v in results.values() if name in v]
        avg[name] = [len(group)] + [
            statistics.mean(r[m] for r in group) for m in ["recall", "mrr"]
        ]
    avg["Graph off"] = [3] + [
        statistics.mean(r["Hybrid"][m] for r in results.values() if "Graph" in r)
        for m in ["recall", "mrr"]
    ]
    print(avg)
    save(RES / "search.json", dict(questions=queries, results=results, averages=avg))
    proc = psutil.Process()
    perf = dict(
        machine=platform.processor(),
        os=platform.platform(),
        threads=os.cpu_count(),
        repeats=3,
    )
    for cache in (False, True):
        lat = []
        ram = []
        quality = []
        for rep in range(3):
            for q in queries:
                t = time.perf_counter()
                pool = repeat_query(json.dumps(q)) if cache else retrieve(q)
                lat.append(1000 * (time.perf_counter() - t))
                ram.append(proc.memory_info().rss / 2**20)
                assert pool == [
                    (r["pid"], r["score"])
                    for r in results[q["query_id"]]["Hybrid"]["order"]
                ]
                quality.append(results[q["query_id"]]["Hybrid"]["mrr"])
        perf["cached" if cache else "baseline"] = dict(
            mean_ms=statistics.mean(lat),
            median_ms=statistics.median(lat),
            max_sampled_RSS_MiB=max(ram),
            MRR=statistics.mean(quality),
            ms=lat,
        )
    save(RES / "timings.json", perf)


def checks():
    out = {}
    for r in rows("references/ocr_ground_truth.jsonl"):
        actual = extract(
            (ROOT / r["path"]).read_bytes(),
            1,
            {"hi": "hin", "en": "eng"}[r["language"]],
        )[0]
        gt = compact(r["reference_text"])
        out[r["language"]] = dict(
            text=actual,
            characters=len(gt),
            edits=Levenshtein.distance(gt, compact(actual)),
            cer=Levenshtein.distance(gt, compact(actual)) / len(gt),
        )
    h = [
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (DATA / "raw_pdfs").glob("*_hi*.pdf")
        if "contract" in p.name
    ]
    assert len(h) == 2 and len(set(h)) == 1
    out["duplicates"] = h
    original = payment(read("a", "response_v1.pdf"))
    corrected = payment(read("a", "response_v2.pdf"))
    assert (
        original["Payment date"][0] == "28 March 2026"
        and corrected["Payment date"][0] == "30 March 2026"
    )
    assert payment(read("a", "petition.pdf"))["Payment date"][0] is None
    assert read("a", "response_v1.pdf").find("28 March") >= 0
    for scope in "ab":
        for f in files(scope):
            assert ("A-CEDAR-741" if scope == "b" else "B-LOTUS-963") not in read(
                scope, f
            )
    for fn in [
        lambda: meeting("b"),
        lambda: read("b", "petition.pdf"),
        lambda: read("a", "private_note.pdf"),
    ]:
        try:
            fn()
        except PermissionError:
            continue
        raise AssertionError("Missing permission check")
    try:
        extract(b"broken")
    except Exception as e:
        out["failure"] = "PDF open / " + type(e).__name__
    else:
        raise AssertionError("Invalid PDF accepted")
    cases = list(claims("a"))
    out["claims"] = dict(
        counts=dict(Counter(r[2] for r in cases)),
        accuracy=sum(r[2] == r[-1] for r in cases) / 9,
    )
    save(RES / "checks.json", out)
    pred, _ = meeting("a")
    true = next(
        m for m in rows("meetings/public_eval.jsonl") if "client_a" in m["source_file"]
    )["spans"]
    print(
        "A correct", sum(x["role"] == y["label"] for x, y in zip(pred, true)), len(pred)
    )
    print(
        "actions",
        [
            (s["text"], s["owner"], s["due"])
            for s in minutes(pred)
            if s["section"] == "ACTION_ITEM"
        ],
    )


if __name__ == "__main__":
    checks()
    benchmark()

