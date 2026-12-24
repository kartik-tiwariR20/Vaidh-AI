import hashlib
import html
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from engine import DATA, RES, ROOT, chunks, compact, corpus, passage, rows
from evidence import (
    claims,
    entities,
    extract,
    files,
    issue,
    meeting,
    minutes,
    normalize,
    payment,
    read,
    verify,
)
from search import answer, expand, graph, rerank, retrieve

st.set_page_config(page_title="Vaidh · Casebook", page_icon="§", layout="wide")
st.markdown(
    """<style>
[data-testid=stHeader]{background:transparent;height:2rem}
.block-container{max-width:1310px;padding:2.7rem 4% 4rem}
[data-testid=stSidebar]{background:#e9e8de;border-right:1px solid #d1d0c2}
[data-testid=stSidebar] [data-testid=stSidebarUserContent]{padding-top:2rem}
h1,h2,h3,.serif{font-family:Georgia,serif!important;font-weight:400!important;letter-spacing:-.035em!important}
h1{font-size:clamp(32px,4vw,54px)!important;line-height:1.06!important}
h3{font-size:25px!important}
.rule{color:#9b422e;letter-spacing:2px;font:bold 11px monospace;border-bottom:1px solid #b9b9a9;padding:0 0 12px;margin:0 0 14px}
.logo{font:48px Georgia;letter-spacing:-3px;margin-bottom:0}.logo span{color:#a5432e}
[data-testid=stButton] button,[data-testid=stDownloadButton] button{border-radius:3px}
[data-testid=stSidebar] [role=radiogroup] label{padding:8px 3px}
[data-testid=stMetricValue]{font-family:Georgia;font-size:34px}
blockquote{font:18px/1.55 Georgia;color:#23463c!important;background:#efeee5;padding:16px!important;border-color:#a5432e!important}
mark{background:#ffdc97;color:#112a25}
.paper{white-space:pre-wrap;line-height:1.6;font:17px/1.6 Georgia;padding:18px;background:#f3efe4;overflow-wrap:anywhere}
.network{display:flex;background:#15372f;color:#fffaf0;align-items:center;justify-content:center;padding:20px;gap:12%;margin-bottom:10px}
.topic{position:relative;font:italic 26px Georgia;color:#ffd89c;border:1px solid #c4aa76;padding:14px 24px;border-radius:50%}
.node{position:relative;font:10px monospace;letter-spacing:1px;padding:12px;border-left:1px solid #ab9b77;color:#b6cfc8}
.node:before{content:"";position:absolute;left:-5px;top:46%;border-radius:50%;background:#f6c493;width:9px;height:9px}
.node b{font:17px Georgia;letter-spacing:0;color:#fff}
</style>""",
    unsafe_allow_html=True,
)
state = st.session_state


def reset():
    for k in list(state):
        if k != "client":
            del state[k]


def rule(label):
    st.markdown(
        '<div class="rule">' + html.escape(label) + "</div>", unsafe_allow_html=True
    )


def jfile(p):
    return json.loads(p.read_bytes())


def mark(t, a, b):
    st.markdown(
        '<div class="paper">'
        + html.escape(t[:a])
        + "<mark>"
        + html.escape(t[a:b])
        + "</mark>"
        + html.escape(t[b:])
        + "</div>",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown('<div class="logo">Vaidh<span>.</span></div>', unsafe_allow_html=True)
    rule("LEGAL RESEARCH    /    01")
    scope = st.selectbox(
        "Active matter",
        ["a", "b"],
        format_func=lambda k: (
            "A   ·   Aster Components" if k == "a" else "B   ·   Malabar Trading"
        ),
        key="client",
        on_change=reset,
    )
    nav = ["Case desk", "Documents", "Research", "Comparison", "Meeting", "Benchmarks"]
    page = st.radio("Workspace", nav, key="nav", label_visibility="collapsed")
    st.divider()
    st.caption("PUBLIC LIBRARY")
    st.markdown("**244** sources  ·  **1M** words")
    st.caption(
        "Fictional matters. Research aid only. Never upload confidential material to a shared demo."
    )
    if st.button("Reset workspace"):
        reset()
        st.rerun()
is_a = scope == "a"
active = state.get("current", "response_v1.pdf") if is_a else "response.pdf"
first = "petition.pdf" if is_a else "private_note.pdf"


def go(name):
    state.nav = name


def private(name):
    return read(scope, name)


def detail(t, s):
    full = normalize(t)
    i = full.find(normalize(s))
    if i >= 0:
        mark(full, i, i + len(normalize(s)))
    else:
        st.text(t)


@st.dialog("Source record", width="large")
def source(i, s=""):
    k, a, b = chunks()[i]
    d = corpus()[k]
    st.subheader(d["title"])
    st.caption(
        f"{k} · chars {a}–{b} · {d['decision_date'] or 'Undated'} · {d['text_sha256'][:12]}"
    )
    if s:
        detail(passage(i), s)
    else:
        mark(d["text"][max(0, a - 220) : b + 220], min(a, 220), min(a, 220) + b - a)
    for m in d.get("page_map") or []:
        if m["offset_start"] < b and m["offset_end"] > a:
            import pymupdf as pdf

            with pdf.open(ROOT / d["original_pdf"]) as doc:
                st.image(
                    doc[m["page"] - 1].get_pixmap().tobytes("png"),
                    caption="Original page " + str(m["page"]),
                )
    st.download_button("Full supplied text", d["text"], k + ".txt")


@st.dialog("Private evidence", width="large")
def proof(name, quote):
    if name in files(scope):
        t = private(name)
        if name == "response_v1.pdf" and active != name:
            st.warning("Archived original · A newer response is current.")
        st.caption(name + "  /  page 1")
        detail(t, quote)
        st.image(extract(files(scope)[name].read_bytes())[1])
    elif name in state.get("uploads", {}):
        t, blob, n = state.uploads[name]
        detail(t, quote)
        st.caption(f"{name} · page {n}")
        st.image(extract(blob, n)[1])
    else:
        st.error("Outside the selected matter.")


def desk():
    h = (ROOT / "folio.html").read_text(encoding="utf-8-sig")
    components.html(
        h.replace("{{title}}", "Aster Components" if is_a else "Malabar Trading")
        .replace(
            "{{subtitle}}", "v. Horizon Assemblies" if is_a else "v. Coastal Devices"
        )
        .replace("{{scope}}", scope.upper())
        .replace("{{count}}", str(len(files(scope)))),
        height=312,
    )
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        rule("01    /    PAYMENT ACCOUNTS")
        for ix, name in enumerate([first, active]):
            r = payment(private(name))
            amount, quote = r["Amount"]
            a, b = st.columns([3, 2])
            a.metric(
                "Petition"
                if name == "petition.pdf"
                else "Private note"
                if ix == 0
                else "Reply · " + name,
                amount or "Missing",
            )
            b.caption("PAYMENT DATE")
            b.write(r["Payment date"][0] or "Missing")
            if st.button("Inspect statement ↗", key="desk" + name):
                proof(name, quote)
        st.caption(
            "Each side reports its own account. A payment is not established by these statements."
        )
    with right:
        rule("02    /    WORKSPACE")
        st.subheader("Open the file")
        for p, label in zip(
            nav[1:5],
            [
                "Read documents",
                "Research the law",
                "Compare accounts",
                "Review minutes",
            ],
        ):
            if p != "Meeting" or is_a:
                st.button(
                    label + "  →",
                    use_container_width=True,
                    on_click=go,
                    args=(p,),
                    type="primary" if p == "Research" else "secondary",
                )
        st.caption("Selected version · " + active)


def docs():
    st.title("Document reader")
    st.caption("Inspect one page at a time. Page numbers start at 1.")
    raws = DATA / "raw_pdfs"
    samples = {
        r["path"].split("/")[-1]: r
        for r in jfile(DATA / "required_inputs.json")["pdf_processing_samples"]
    }
    choices = list(files(scope)) + list(samples) + ["Upload PDF"]
    name = st.selectbox("Source", choices)
    n = 1
    lang = "eng"
    force = False
    if name == "Upload PDF":
        f = st.file_uploader("Select a non-confidential sample", type="pdf")
        if not f:
            return
        name = f.name
        blob = f.getvalue()
        if name in choices:
            name = "Uploaded · " + name
        n = st.number_input("Page", 1, 10000)
        lang = st.selectbox("Language", ["eng", "hin", "hin+eng"])
    elif name in samples:
        r = samples[name]
        n = r["pages"][0]
        lang = "hin" if r["language"] == "hi" else "eng"
        blob = (raws / name).read_bytes()
        force = r["mode"] == "ocr" or lang == "hin"
    else:
        blob = files(scope)[name].read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    aliases = sorted(
        p.name
        for p in raws.glob("*.pdf")
        if hashlib.sha256(p.read_bytes()).hexdigest() == digest
    )
    if len(aliases) > 1:
        st.success("Identical bytes · one original, two aliases. " + ", ".join(aliases))
        n = 2
        lang = "hin"
        force = True
    st.caption(f"Page {n}   /   SHA-256   {digest}")
    force = st.checkbox("Force OCR", value=force, key="ocr" + digest)
    key = (scope, digest, n, force, lang)
    if state.get("doc_key") != key:
        with st.spinner("Reading page…"):
            state.page_result = extract(blob, n, lang, force, 1.3)
        state.doc_key = key
    t, img, method = state.page_result
    if name not in choices and not aliases:
        uploads = state.setdefault("uploads", {})
        existing = next(
            (k for k, (_, b, no) in uploads.items() if b == blob and no == n), None
        )
        if existing and existing != name:
            st.info("Identical upload · using " + existing)
        else:
            if len(uploads) >= 6 and name not in uploads:
                uploads.pop(next(iter(uploads)))
            uploads[name] = (t, blob, n)
        st.caption("Available for comparison and research in this session.")
    a, b = st.columns(2)
    with b:
        rule("TEXT    /    " + method.upper())
        matches = entities(t)
        ix = st.selectbox(
            "Locate a detected entity",
            [None] + list(range(len(matches))),
            format_func=lambda i: (
                "Select a detail"
                if i is None
                else matches[i][2]
                + "  ·  "
                + matches[i][3]
                + "  /  "
                + str(matches[i][0])
            ),
            key="ent" + digest + str(n) + method,
        )
        with st.container(height=565):
            if ix is None:
                st.text(t)
            else:
                mark(t, *matches[ix][:2])
    with a:
        rule("ORIGINAL    /    " + str(n))
        st.image(img, use_container_width=True)
    st.download_button("Download original", blob, name, mime="application/pdf")


def compare():
    st.title("Compare accounts")
    if is_a:
        choice = st.radio(
            "Current reply",
            ["response_v1.pdf", "response_v2.pdf"],
            index=int(active == "response_v2.pdf"),
            horizontal=True,
        )
        if choice != active:
            state.current = choice
            state.pop("invoice", None)
            st.rerun()
    options = [first, active] + list(state.get("uploads", {}))
    c1, c2 = st.columns(2)
    left = c1.selectbox("First account", options, key="left" + active)
    right = c2.selectbox("Second account", options, index=1, key="right" + active)

    def get(n):
        return private(n) if n in files(scope) else state.uploads[n][0]

    values = [payment(get(n)) for n in [left, right]]
    for field in values[0]:
        r, a, b = st.columns([1, 2, 2])
        r.write("**" + field + "**")
        v = [p[field][0] for p in values]
        if None not in v and v[0] != v[1]:
            r.caption("🔴 Disputed")
        for j, col in enumerate([a, b]):
            val, s = values[j][field]
            if not val:
                col.write("Missing")
            elif col.button(val + " ↗", key=field + str(j), use_container_width=True):
                proof([left, right][j], s)
    st.caption(
        "Click a value for its source. Missing dates stay blank even if the other account supplies a date."
    )
    if is_a:
        if st.button("Open permanent citation · response v1 / R2"):
            proof("response_v1.pdf", payment(private("response_v1.pdf"))["Amount"][1])
        st.subheader("Check the same claim against two replies")
        claim = st.text_input(
            "Payment statement",
            "The reply says that INR 480,000 was paid on 28 March 2026.",
        )
        for n in ("response_v1.pdf", "response_v2.pdf"):
            quote = payment(private(n))["Amount"][1]
            decision, reason = verify(claim, quote)
            st.write(f"**{n} · {decision}**   {reason}")
            st.text(quote)
        st.subheader("Nine citation checks")
        for cid, c, d, why, qt, src, truth in claims(scope):
            with st.expander(f"{cid}   /   {d}   ·   {c}"):
                st.write(why)
                st.caption("Reference decision · " + truth)
                if qt:
                    st.text(qt)
                    st.caption(src)
                    if src.startswith("data/") and st.button("Inspect page", key=cid):
                        proof(Path(src).name, qt)
                    elif src in corpus() and st.button("Open public record", key=cid):
                        off = corpus()[src]["text"].find(qt)
                        source(
                            next(
                                i
                                for i, (k, a, b) in enumerate(chunks())
                                if k == src and a <= off < b
                            ),
                            qt,
                        )


def research():
    st.title("Research the record")
    mode = st.radio("Collection", ["Public law", "Matter files"], horizontal=True)
    if mode == "Matter files":
        question = st.text_input(
            "Invoice enquiry",
            "What payment amount and date are stated for INV-2026-017?",
        )
        if st.button("Find payment evidence", type="primary"):
            ids = re.findall(r"INV-[\d-]+", question.upper())
            if not re.search(
                "amount|paid|date|payment|invoice|received", question, re.I
            ):
                st.info("This lookup handles payment amount and date enquiries only.")
                return
            for n in [first, active]:
                text = private(n)
                if ids and not any(x in text.upper() for x in ids):
                    st.info("No matching invoice in " + n)
                    continue
                v = payment(text)
                st.subheader(n)
                st.write(
                    " · ".join(k + " — " + (x[0] or "Missing") for k, x in v.items())
                )
                st.text(v["Amount"][1])
                st.download_button(
                    "Open source PDF", files(scope)[n].read_bytes(), n, key="inv" + n
                )
        return
    queries = rows("evaluation/retrieval_queries.jsonl")
    presets = {"Ask a question": {}}
    presets.update(
        {q["query_id"] + "   ·   " + q["question"][:60] + "…": q for q in queries[:-1]}
    )
    if is_a:
        presets["Q10   ·   Derive from petition.pdf"] = {
            **queries[-1],
            "question": issue(private(first)),
        }
    for f, (txt, blob, n) in state.get("uploads", {}).items():
        presets["From " + f] = {"question": issue(txt)}
    choice = st.selectbox("Start from", list(presets))
    preset = presets[choice]
    question = st.text_area(
        "Question",
        preset.get("question", ""),
        height=94,
        placeholder="What limits compensation for a contractual penalty?",
        key="q" + choice,
    )
    method = st.radio(
        "Ranking",
        ["Sparse", "Dense", "Hybrid", "Hybrid + A", "Hybrid + B"],
        index=3,
        horizontal=True,
    )
    links = st.toggle(
        "Follow graph links",
        disabled="+" in method,
        help="Compare retrieval with and without the graph before reranking.",
    )
    links = links and "+" not in method
    with st.expander("Court, date and document filters", expanded=bool(preset)):
        a, b, c = st.columns(3)
        court = a.selectbox(
            "Court",
            [None, "Supreme Court of India"],
            index=int(bool(preset.get("court"))),
            format_func=lambda s: s or "Any",
            key="court" + choice,
        )
        date = b.text_input(
            "Decided by",
            preset.get("decision_date_to") or "",
            placeholder="YYYY-MM-DD",
            key="date" + choice,
        )
        kind = c.selectbox(
            "Type",
            [None, "judgment", "statutory_extract"],
            index=2 if preset.get("document_type") else 0,
            format_func=lambda s: s or "Any",
            key="kind" + choice,
        )
        st.caption(
            "Unknown dates and courts are excluded only when those filters are set. Statutes have neither."
        )
    q = dict(
        question=question.strip(),
        court=court,
        document_type=kind,
        decision_date_to=date or None,
    )
    key = (scope, active, method, links, json.dumps(q))
    if st.button("Search 1,000,000 words →", type="primary"):
        if len(q["question"]) > 2000:
            st.warning("Please shorten the question to 2,000 characters.")
            return
        if not q["question"]:
            st.info("Enter a question or select a research case.")
            return
        if date:
            import datetime

            try:
                datetime.date.fromisoformat(date)
            except ValueError:
                st.warning("Enter a date as YYYY-MM-DD.")
                return
        with st.spinner("Reading the public library…"):
            base = retrieve(q, method.split(" ")[0])
            pool = base
            edges = []
            if "+" in method:
                pool = rerank(q, base, method[-1])
            elif links:
                pool, edges = expand(q, base)
            state.hit = (key, base, pool, edges)
    if "hit" not in state or state.hit[0] != key:
        st.caption("244 public records  /  10,540 passages  /  Source-linked extracts")
        return
    _, base, pool, edges = state.hit

    def render_answer(items, prefix):
        evidence = answer(q, items)
        if not evidence:
            st.info(
                "Insufficient supporting text. Try another question or relax the filters."
            )
            return
        for j, (_, s, i, _) in enumerate(evidence):
            st.write(s)
            doc = corpus()[chunks()[i][0]]
            if st.button(f"[{j + 1}]   {doc['title'][:75]} ↗", key=prefix + str(j)):
                source(i, s)

    rule("RESEARCH NOTE    /    VERBATIM EXTRACTS")
    st.caption(
        "Check context and contrary passages. Quoted arguments may differ from a court’s findings."
    )
    render_answer(pool, "main")
    if links:
        with st.expander("Without graph · compare answer"):
            render_answer(base, "off")
        st.subheader("Evidence paths")
        if edges:
            # Only the signed-off, filter-eligible edges enter this visualization.
            topics = sorted({e["topic"] for e in edges})
            for topic in topics:
                group = [e for e in edges if e["topic"] == topic]
                items = "".join(
                    '<div class="node"><b>'
                    + html.escape(corpus()[e["doc"]]["title"][:38])
                    + "</b><br>PASSAGE "
                    + str(e["pid"])
                    + "</div>"
                    for e in group
                )
                st.markdown(
                    '<div class="network"><div class="topic">'
                    + html.escape(topic)
                    + "</div><div>"
                    + items
                    + "</div></div>",
                    unsafe_allow_html=True,
                )
            st.caption(
                "Paths join sources through a shared mention. One surviving source means no cross-document expansion."
            )

        if not edges:
            st.info(
                "No linked topic survived the active filters. Original order retained."
            )
        else:
            st.caption(
                "A mention does not establish endorsement. Only sources passing the filters appear here."
            )
            for e in edges:
                d = corpus()[e["doc"]]
                st.write(f"**{e['topic']} → {d['title']}**")
                st.text(e["quote"])
                if st.button(
                    "Open linked passage " + str(e["pid"]), key=e["doc"] + e["topic"]
                ):
                    source(e["pid"])
    rule("RANKED PASSAGES    /    " + method.upper())
    for j, (i, v) in enumerate(pool, 1):
        k, a, b = chunks()[i]
        d = corpus()[k]
        with st.expander(
            f"{j:02}   ·   {d['title'][:76]}   /   {v:.4f}", expanded=j == 1
        ):
            st.caption(
                f"{k}   ·   {d['decision_date'] or 'Undated'}   ·   chars {a}–{b}   ·   passage {i}"
            )
            st.text(compact(passage(i)))
            if st.button("Open original ↗", key="pub" + str(j)):
                source(i)


def meeting_screen():
    st.title("Meeting record")
    if not is_a:
        st.info("No meeting is attached to this matter.")
        return
    if "minutes_data" not in state:
        state.minutes_data = meeting(scope)
    spans, t = state.minutes_data
    st.caption("7 April 2026  /  3 participants  /  45 supplied spans  /  Local MiniLM")
    main, side = st.columns([1.65, 1], gap="large")
    with side:
        rule("ATTACHED ACCOUNTS")
        for name in (first, active):
            v = payment(private(name))
            if st.button(name + " · " + v["Amount"][0], use_container_width=True):
                proof(name, v["Amount"][1])
        st.caption(
            "Use the source turn to check commitments. Suggestions and rejected work stay outside the action list."
        )
    with main:
        tab = st.radio(
            "Read", ["Minutes", "Raw predictions", "Transcript"], horizontal=True
        )
        if tab == "Transcript":
            st.text(t)
            return
        if tab == "Raw predictions":
            st.dataframe(pd.DataFrame(spans), hide_index=True, use_container_width=True)
            st.caption(
                "The minutes apply additional rules for historical dates, negation, owners and deadlines."
            )
            return
        mins = minutes(spans)
        for name, types in [
            ("Pending work", ["ACTION_ITEM"]),
            ("Decisions", ["DECISION"]),
            ("Documents and gaps", ["DOCUMENT_STATUS", "OPEN_QUESTION"]),
            (
                "Material statements",
                ["FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION"],
            ),
            ("Risks and proposals", ["RISK", "RECOMMENDATION"]),
            ("Dates", ["SCHEDULED_EVENT", "DEADLINE"]),
        ]:
            st.subheader(name)
            group = [s for s in mins if s["section"] in types]
            if not group:
                st.caption("No item identified. Check the transcript.")
            for s in group:
                st.write(s["text"])
                if name == "Pending work":
                    st.caption("Owner · " + s["owner"] + "    /    Due · " + s["due"])
                with st.expander(
                    s["turn"]
                    + "  ·  "
                    + s["speaker"]
                    + "  /  "
                    + s["section"].replace("_", " ").lower()
                ):
                    st.text(
                        next(
                            l
                            for l in t.splitlines()
                            if l.startswith("[" + s["turn"] + "]")
                        )
                    )
        st.download_button(
            "Export private minutes", json.dumps(mins, indent=2), "minutes-a.json"
        )


def metrics():
    st.title("Test bench")
    stats = jfile(RES / "search.json")
    values = stats["averages"]
    tab = st.selectbox(
        "Experiment",
        [
            "Retrieval",
            "Graph",
            "Meeting roles",
            "Extraction & claims",
            "Performance",
            "Recovery",
        ],
    )
    if tab == "Retrieval":
        st.caption(
            "Sparse and Dense each cover 244 records / 1,000,000 words. Hybrid fuses both lists. Same top 20 for A and B, graph off."
        )
        st.table(
            pd.DataFrame.from_dict(
                {k: v for k, v in values.items() if "Graph" not in k},
                orient="index",
                columns=["Queries", "Recall@5", "MRR@5"],
            ).round(3)
        )
        st.write(
            "A and B tied at 1.00 validation MRR on three questions. A was selected before the public run. B triples the weight of hard negatives."
        )
        st.caption(
            "Only 60 labelled pairs. Reference passages are incomplete. A lower first-hit rank can coexist with higher recall."
        )
        opts = list(stats["results"])[: 10 if is_a else 9]
        k = st.selectbox("Inspect a test", opts)
        st.write(stats["questions"][int(k[1:]) - 1]["question"])
        for mode, r in stats["results"][k].items():
            with st.expander(
                f"{mode}    /    Recall {r['recall']:.3f}   ·   RR {r['mrr']:.3f}"
            ):
                st.dataframe(r["order"], hide_index=True)
        st.caption(
            "35% or more of each reference span, same document and text hash. A reference counts once. The date restriction in Q01 excludes later decisions, including Kailash Nath."
        )
        with st.expander("Training evidence · split, epochs and examples"):
            rr = jfile(ROOT / "training/rankers.json")
            st.write("Preferred", rr["preferred"])
            for name, run in rr["runs"].items():
                st.write(
                    name,
                    " · hard-negative weight",
                    run["hard_weight"],
                    " · chosen epochs",
                    run["epochs"],
                )
                st.dataframe(
                    [
                        {k: v for k, v in e.items() if k != "predictions"}
                        for e in run["validation_history"]
                    ],
                    hide_index=True,
                )
            st.dataframe(
                [
                    json.loads(l)
                    for l in (ROOT / "training/pairs.jsonl").read_bytes().splitlines()
                ],
                hide_index=True,
            )
    elif tab == "Graph":
        st.write("Q01 • Q03 • Q09 / one shared graph of 12 records")
        st.table(
            pd.DataFrame(
                [values["Graph off"], values["Graph"]],
                index=["Hybrid", "With links"],
                columns=["Tests", "Recall@5", "MRR@5"],
            )
        )
        st.write(
            "Section mentions can promote background before a direct answer. Q09 permits only statutory extracts, so a judgment cannot be returned through a link."
        )
        members, edges = graph()
        st.dataframe(edges, hide_index=True)
        st.caption(
            "Each mention has its own source ID and offset. Similar titles are kept separate. Section numbers require nearby Act context in judgments."
        )
    elif tab == "Meeting roles":
        m = jfile(ROOT / "training/meeting_metrics.json")
        st.caption(
            "Molab checkpoints • 337 evaluation spans • macro-F1 across all 12 classes • best epoch "
            + str(m["best_epoch"])
        )
        for k in ["initial", "finetuned"]:
            st.subheader(k.capitalize() + f"   /   {m[k]['macro_f1']:.2%}")
            st.dataframe(pd.DataFrame(m[k]["per_class"]).T.round(3))
        st.write(
            "The initial classifier head is random. Decisions and document status remain hard. CPU quantization may change individual predictions."
        )
    elif tab == "Extraction & claims":
        r = jfile(RES / "checks.json")
        for lang in ["en", "hi"]:
            a = r[lang]
            st.metric(
                lang.upper() + " scan · whitespace-normalized CER",
                f"{a['cer']:.2%}",
                f"{a['edits']} edits / {a['characters']} characters",
                delta_color="off",
            )
        st.caption(
            "Hindi OCR can confuse Latin invoice codes. Inspect the page before relying on amounts."
        )
        st.write(
            "Nine checks · "
            + str(r["claims"]["counts"])
            + " · Accuracy "
            + format(r["claims"]["accuracy"], ".0%")
        )
        st.caption(
            "Narrow amount, date and attribution rules. Results on the nine supplied cases cannot establish general entailment accuracy."
        )
    elif tab == "Performance":
        r = jfile(RES / "timings.json")
        st.write(
            "10 public Hybrid searches × 3 passes · indexes warm · empty cache on first pass"
        )
        st.table(
            pd.DataFrame(
                {
                    k: {a: b for a, b in r[k].items() if a != "ms"}
                    for k in ["baseline", "cached"]
                }
            ).T.round(3)
        )
        st.caption(
            r["machine"]
            + " / "
            + r["os"]
            + " · process RSS sampled after each search. Timings exclude answer rendering."
        )
        st.write(
            "A repeat cache helps identical requests only. Full vector scans grow with passage count. A GPU could accelerate encoding and reranking. It cannot fix stale results or missing evidence."
        )
    else:
        if st.button("Try opening a deliberately broken PDF"):
            try:
                extract(b"broken")
            except Exception as err:
                st.error(
                    "Could not open this PDF. Please upload a readable, unlocked copy."
                )
                st.code("stage=pdf.open   status=failed   type=" + type(err).__name__)


rule(
    "VAIDH     /     "
    + page.upper()
    + "                                    MATTER "
    + scope.upper()
)
try:
    [desk, docs, research, compare, meeting_screen, metrics][nav.index(page)]()
except Exception as err:
    st.error(
        "This step could not finish. Check the selected file and local model assets, then retry."
    )
    st.code(f"stage={page}   type={type(err).__name__}")
