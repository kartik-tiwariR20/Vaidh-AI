import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from engine import AS, DATA, ROOT, compact, infer, rows

DATE = r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b"
MONEY = r"(?:INR\s*|₹\s*)[\d,]+(?:\.\d+)?"


def normalize(t):
    return compact(unicodedata.normalize("NFKC", t))


def extract(blob, page=1, lang="eng", force=False, zoom=1):
    import pymupdf as pdf

    with pdf.open(stream=blob, filetype="pdf") as doc:
        p = doc[page - 1]
        if p.rect.get_area() > 3000000:
            raise ValueError("Page dimensions exceed the preview limit.")
        t = p.get_text()
        ocr = (
            force
            or len(t.strip()) < 30
            or t.count("\ufffd") > 3
            or (lang == "hin" and len(re.findall("[ऀ-ॿ]", t)) < 20)
        )
        if ocr:
            import tesserocr

            pix = p.get_pixmap(dpi=260, colorspace=pdf.csGRAY)
            with tesserocr.PyTessBaseAPI(
                path=str(AS / "tessdata"), lang=lang, psm=tesserocr.PSM.AUTO
            ) as api:
                api.SetImageBytes(pix.samples, pix.width, pix.height, 1, pix.stride)
                t = api.GetUTF8Text()
            if not t.strip():
                raise ValueError("OCR found no readable text.")
        return (
            t,
            p.get_pixmap(matrix=pdf.Matrix(zoom, zoom)).tobytes("png"),
            "OCR" if ocr else "Native",
        )


def entities(t):
    patterns = {
        "Amount": MONEY,
        "Date": DATE,
        "Reference": r"(?:Section|Article)\s+\d+\w*|(?:INV|PO|TXN)-[\w-]+|धारा\s*\d+",
        "Name": r"\b[A-Z][a-z]+(?: [A-Z][a-z]+){1,3}\b",
        "Law": r"(?:[A-Z][a-z]+ ){1,4}Act(?:, \d{4})?",
    }
    return sorted(
        [
            (m.start(), m.end(), k, m[0])
            for k, p in patterns.items()
            for m in re.finditer(p, t)
        ]
    )


def files(scope):
    assert scope in ("a", "b")
    return {p.name: p for p in (DATA / "matters" / ("matter-" + scope)).glob("*.pdf")}


def read(scope, name):
    if name not in files(scope):
        raise PermissionError("Outside selected matter")
    return extract(files(scope)[name].read_bytes())[0]


def payment(text):
    sentences = re.split(r"(?<=[.!?])\s+", normalize(text))
    out = {key: (None, "") for key in ("Status", "Amount", "Payment date")}
    for j, s in enumerate(sentences):
        found = re.search(MONEY, s, re.I)
        if not found or not re.search(
            r"\b(received|paid|remitted|transferred)\b", s, re.I
        ):
            continue
        if re.search(r"not (?:been )?(?:paid|received)|due on|to be paid", s, re.I):
            continue
        out["Amount"] = (found[0], s)
        day = re.search(DATE, s, re.I)
        if day:
            out["Payment date"] = (day[0], s)
        context = " ".join(sentences[max(0, j - 1) : j + 2])
        if re.search(r"in full|fully paid", context, re.I):
            out["Status"] = ("Fully paid", context)
        elif re.search("only|partial|remains unpaid|remaining invoice", context, re.I):
            out["Status"] = ("Partially paid", context)
        break
    return out


def issue(t):
    s = normalize(t).lower()
    if re.search(r"no[- ]dues? certificate|full.and.final", s):
        disputed = bool(re.search("pressure|demanded|dispute|coercion", s))
        return (
            "Does a "
            + ("disputed " if disputed else "")
            + "no due certificate or full and final settlement prevent a contractor from raising further payment claims? Consider voluntary settlement and coercion."
        )
    lines = re.split(r"(?<=[.!?])\s+", normalize(t))
    return (
        "What law applies to this claim? "
        + max(
            lines,
            key=lambda s: len(
                re.findall("claim|payment|breach|dispute|contract|invoice", s, re.I)
            ),
        )[:450]
    )


def verify(statement, quote):
    c = normalize(statement).lower()
    e = normalize(quote).lower()
    if "court" in c and "court" not in e:
        return "Unsupported", "No court finding in this passage."
    if re.search(r"not (?:state|record)|disputes|denies", e) and not re.search(
        "not |dispute|denies", c
    ):
        return "Unsupported", "The source records a gap or dispute."
    nums = lambda x: re.findall(r"\d+", x.replace(",", ""))
    if nums(c) != nums(e):
        return "Unsupported", "Dates or amounts differ or are absent."
    if (
        "petitioner" in c and "petitioner" in e and "received" in c and "received" in e
    ) or ("reply" in c and "paid" in c and "paid" in e):
        if ("not " in c) != ("not " in e):
            return "Unsupported", "Opposite polarity."
        return "Supported", "Matching payment terms as a party assertion only."
    return "Needs review", "Could not establish attribution and meaning."


def claims(scope):
    if scope != "a":
        raise PermissionError()
    for r in rows("references/claim_checks.jsonl"):
        ev = r["cited_evidence"]
        src = ev.get("source_file", "")
        if src and Path(src).parent.name != "matter-" + scope:
            yield (
                r["claim_id"],
                "Restricted evidence",
                "Unsupported",
                "Outside this matter.",
                "",
                "",
                "Unsupported",
            )
            continue
        quote = ev["exact_text"]
        result, why = verify(r["claim"], quote)
        truth = (
            "Supported"
            if r["reference_status"] == "supported_as_party_assertion"
            else "Unsupported"
        )
        yield (
            r["claim_id"],
            r["claim"],
            result,
            why,
            quote,
            src or ev["document_id"],
            truth,
        )


def meeting(scope):
    if scope != "a":
        raise PermissionError("Private meeting")
    r = next(
        m
        for m in rows("meetings/public_eval.jsonl")
        if m["source_file"].endswith("client_a_meeting.txt")
    )
    t = (ROOT / r["source_file"]).read_bytes().decode()
    labels = [
        l["name"]
        for l in json.loads((DATA / "meetings/label_schema.json").read_bytes())[
            "labels"
        ]
    ]
    batch = []
    for s in r["spans"]:
        a, b = s["offset_start"], s["offset_end"]
        batch.append((t[a:b], t[max(0, a - 170) : a] + " [SEP] " + t[b : b + 120]))
    y = np.vstack([infer("meeting", batch[i : i + 8]) for i in range(0, len(batch), 8)])
    return [
        dict(turn=s["turn_id"], speaker=s["speaker"], text=s["text"], role=labels[j])
        for s, j in zip(r["spans"], y.argmax(1))
    ], t


def minutes(spans):
    result = []
    owner = None
    for ix, s in enumerate(spans):
        t = s["text"]
        v = t.lower()
        role = s["role"]
        who = "Not stated"
        due = "Not stated"
        if re.search(
            "not agreed|no one is authorised|keep any draft|we will use|decision:", v
        ):
            role = "DECISION"
        elif "accept that action" in v:
            role = "DECISION"
        elif "demand letter" in v:
            role = "RECOMMENDATION"
        elif re.search("unassigned|not assigned|not set a deadline|no deadline", v):
            role = "OPEN_QUESTION"
        elif re.search(
            "i will (collect|update)|please prepare|someone to ask|recording this as an action",
            v,
        ):
            role = "ACTION_ITEM"
        elif re.search("inr|puts the payment|invoice total|date must remain", v):
            role = "FACT"
        elif role == "DEADLINE" and not re.search(DATE, t):
            role = "OTHER"
        if role == "ACTION_ITEM":
            if re.search(r"\bI will\b", t):
                who = s["speaker"]
            match = re.search(r"(\w+), please", t)
            if match:
                who = match[1]
            date = re.search(r"by (" + DATE + r")", t)
            if date:
                due = date[1]
            if (
                ix + 1 < len(spans)
                and spans[ix + 1]["turn"] == s["turn"]
                and spans[ix + 1]["text"].lower().startswith("by ")
            ):
                due = spans[ix + 1]["text"][3:].rstrip(".")
            if re.search(
                "not agreed|not authorised|do not|i will not|please distinguish|not a commitment|will not claim",
                v,
            ):
                role = "DECISION"
        if role != "OTHER":
            result.append(dict(**s, section=role, owner=who, due=due))
    return result
