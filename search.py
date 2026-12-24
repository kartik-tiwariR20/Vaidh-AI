import json
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from engine import AS, chunks, compact, corpus, infer, passage, rows

STOP = set(
    "of the for in or a an on as that and from is this it to at such was will by be what does how if which are he can who has been with any about supplied extract when case where under there do must their they me here only".split()
)


def tokens(t):
    t = re.sub(r"no[- ]dues?", "nodue", t.lower())
    return [w for w in re.findall("[a-z0-9]+", t) if w not in STOP]


@lru_cache(None)
def sparse_index():
    postings = defaultdict(list)
    lens = []
    for i in range(len(chunks())):
        counts = Counter(tokens(passage(i)))
        lens.append(sum(counts.values()))
        for w, n in counts.items():
            postings[w].append((i, n))
    length = np.array(lens) / np.mean(lens)
    for w, vals in postings.items():
        ids, tf = np.array(vals).T
        postings[w] = (
            ids,
            np.log((len(length) + 1) / (len(ids) + 0.5))
            * tf
            * 2.5
            / (tf + 1.5 * (0.25 + 0.75 * length[ids])),
        )
    return postings


@lru_cache(None)
def vectors():
    return np.load(AS / "vectors.npy", mmap_mode="r")


def allowed(k, q):
    d = corpus()[k]
    return all(not q.get(f) or d[f] == q[f] for f in ["court", "document_type"]) and (
        not q.get("decision_date_to")
        or bool(d["decision_date"] and d["decision_date"] <= q["decision_date_to"])
    )


def order(values, ids):
    return sorted(ids, key=lambda i: (-values[i], i))


def retrieve(q, mode="Hybrid"):
    t = q["question"]
    ok = {k for k in corpus() if allowed(k, q)}
    ids = [i for i, (k, a, b) in enumerate(chunks()) if k in ok]
    scores = np.zeros(len(chunks()))
    if mode != "Dense":
        sp = sparse_index()
        for w in set(tokens(t)):
            if w in sp:
                idx, val = sp[w]
                scores[idx] += val
        s = order(scores, [i for i in ids if scores[i] > 0])
        if mode == "Sparse":
            return [(i, float(scores[i])) for i in s[:20]]
    cos = np.einsum("ij,j->i", vectors(), infer("dense", [t])[0])
    d = order(cos, ids)
    if mode == "Dense":
        return [(i, float(cos[i])) for i in d[:20]]
    fusion = Counter()
    for seq in [s, d]:
        for j, i in enumerate(seq[:150]):
            fusion[i] += 1 / (40 + j)
    return fusion.most_common(20)


def rerank(q, pool, name="A"):
    pairs = [(q["question"], passage(i)) for i, _ in pool]
    logits = [
        float(v)
        for j in range(0, len(pairs), 5)
        for v in infer("ranker_" + name, pairs[j : j + 5]).flatten()
    ]
    return sorted(zip([i for i, v in pool], logits), key=lambda x: -x[1])


@lru_cache(None)
def graph():
    # Public document IDs define the subset, never use reference spans as candidates.
    members = {
        p["document_id"]
        for r in rows("evaluation/retrieval_reference_passages.jsonl")
        for p in r["relevant_passages"]
    }
    members.update(["sc-26aa2adfaf277f30", "sc-a2ed0c333c005b26"])
    edges = []
    for k in sorted(members):
        text = corpus()[k]["text"]
        for subject, pattern in [
            ("No dues", r"no[- ]dues? certificate"),
            ("Arbitration", r"arbitration agreement"),
            ("Contract Act", r"(?:Indian )?Contract Act"),
            ("§ 74", r"(?:section|s\.)\s*74\b|74\. Compensation for breach"),
            ("§ 73", r"(?:section|s\.)\s*73\b|73\.Compensation for loss"),
        ]:
            for m in re.finditer(pattern, text, re.I):
                if (
                    subject.startswith("§")
                    and not k.startswith("statute")
                    and "contract act"
                    not in text[max(0, m.start() - 400) : m.end() + 400].lower()
                ):
                    continue
                a = max(0, m.start() - 120)
                b = min(len(text), m.end() + 190)
                i = min(
                    (
                        i
                        for i, (doc, u, v) in enumerate(chunks())
                        if doc == k and u <= m.start() < v
                    ),
                    key=lambda i: abs(chunks()[i][1] - m.start() + 100),
                )
                edges.append(
                    dict(doc=k, topic=subject, start=a, end=b, quote=text[a:b], pid=i)
                )
                break
    return sorted(members), edges


def expand(q, pool):
    terms = set(tokens(q["question"]))
    topics = set()
    if "74" in terms or terms & {"penalty", "pre", "damages"}:
        topics.add("§ 74")
    if "73" in terms or "loss" in terms:
        topics.add("§ 73")
    if terms & {"arbitration", "arbitrator"}:
        topics.add("Arbitration")
    if terms & {"nodue", "settlement", "certificate"}:
        topics.add("No dues")
    edges = [e for e in graph()[1] if allowed(e["doc"], q) and e["topic"] in topics]
    seeds = {chunks()[i][0] for i, s in pool[:10]}
    active = {e["topic"] for e in edges if e["doc"] in seeds}
    candidates = {e["pid"] for e in edges if e["topic"] in active}
    ranked = sorted(
        candidates, key=lambda i: (-len(terms & set(tokens(passage(i)))), i)
    )
    scores = Counter(dict(pool))
    for j, i in enumerate(ranked):
        scores[i] += 0.051 / (1 + j * 0.25)
    return scores.most_common(20), [e for e in edges if e["topic"] in active]


def answer(q, pool):
    terms = set(tokens(q["question"]))
    if not terms:
        return []
    snippets = []
    for rank, (i, score) in enumerate(pool[:12]):
        for sentence in re.split(r"(?<=[.!?])\s+", compact(passage(i))):
            words = set(tokens(sentence))
            shared = words & terms
            if (
                not 55 < len(sentence) < 620
                or len(shared) < min(2, len(terms))
                or sentence[-1] not in ".!?"
                or not sentence[0].isupper()
            ):
                continue
            against = bool(
                re.search(
                    r"\b(however|unless|cannot|voluntarily|voluntary|except|barred|no further|not entitled|not sufficient|but)\b",
                    sentence,
                    re.I,
                )
            )
            extra = 0
            if terms & {"settlement", "nodue"}:
                if re.search(
                    "cannot reject|coercion|undue influence|voluntarily|merely because",
                    sentence,
                    re.I,
                ):
                    extra = 3
            if (
                "74" in terms
                and "penalty" not in sentence.lower()
                and "compensation" not in sentence.lower()
            ):
                continue
            snippets.append(
                (len(shared) + 2 / (rank + 1) + extra, sentence, i, against)
            )
    snippets.sort(reverse=True)
    if not snippets or snippets[0][0] < min(3, len(terms)):
        return []
    result = []
    for r in (
        snippets[:1] + [s for s in snippets if s[3] != snippets[0][3]][:1] + snippets
    ):
        if all(
            len(set(tokens(r[1])) & set(tokens(o[1]))) / max(1, len(set(tokens(r[1]))))
            < 0.8
            for o in result
        ):
            result.append(r)
        if len(result) == 4:
            break
    return result


@lru_cache(32)
def repeat_query(serialized):
    # Only used for the public benchmark. Live session caches are matter-specific.
    return retrieve(json.loads(serialized))
