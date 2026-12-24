"""Offline smoke tests. Run python -m unittest -v test_vaidh."""

import hashlib
import json
import unittest

import numpy as np

from engine import DATA, ROOT, chunks, compact, corpus, passage, rows
from evidence import claims, extract, meeting, minutes, payment, read
from search import allowed, answer, expand, graph, rerank, retrieve, vectors


class TestVaidh(unittest.TestCase):
    def test_index(self):
        self.assertEqual(len(corpus()), 244)
        self.assertEqual(
            sum(len(r["text"].split()) for r in corpus().values()), 1000000
        )
        self.assertEqual(set(corpus()), {k for k, a, b in chunks()})
        self.assertEqual(vectors().shape, (len(chunks()), 384))
        self.assertTrue(np.isfinite(vectors()).all())
        self.assertTrue(np.allclose(np.linalg.norm(vectors(), axis=1), 1, atol=0.001))
        for d in corpus().values():
            self.assertEqual(
                hashlib.sha256(d["text"].encode()).hexdigest(), d["text_sha256"]
            )

    def test_public(self):
        queries = rows("evaluation/retrieval_queries.jsonl")
        for q in (queries[0], queries[8]):
            pool = retrieve(q)
            self.assertTrue(pool)
            for pool2 in (
                pool,
                expand(q, pool)[0],
                rerank(q, pool, "A"),
                rerank(q, pool, "B"),
            ):
                self.assertTrue(all(allowed(chunks()[i][0], q) for i, v in pool2))
            for _, sentence, i, _ in answer(q, pool):
                self.assertIn(sentence, compact(passage(i)))
        for e in graph()[1]:
            self.assertEqual(
                e["quote"], corpus()[e["doc"]]["text"][e["start"] : e["end"]]
            )

    def test_comparison(self):
        self.assertEqual(payment(read("a", "petition.pdf"))["Payment date"][0], None)
        for n, date in [(2, "30 March 2026"), (1, "28 March 2026")]:
            self.assertEqual(
                payment(read("a", f"response_v{n}.pdf"))["Payment date"][0], date
            )
        self.assertEqual(
            payment("We received only INR 999 on 8 May 2025.")["Amount"][0], "INR 999"
        )
        self.assertNotEqual(list(claims("a"))[2][2], list(claims("a"))[3][2])
        self.assertEqual(list(claims("a"))[6][4], "")
        self.assertEqual(payment(read("b", "response.pdf"))["Amount"][0], "INR 160,000")
        with self.assertRaises(PermissionError):
            read("b", "response_v1.pdf")
        with self.assertRaises(PermissionError):
            read("a", "private_note.pdf")
        with self.assertRaises(PermissionError):
            meeting("b")

    def test_meeting(self):
        spans, t = meeting("a")
        self.assertEqual(len(spans), 45)
        notes = minutes(spans)
        tasks = [s for s in notes if s["section"] == "ACTION_ITEM"]
        self.assertFalse(any("demand letter" in s["text"] for s in tasks))
        self.assertTrue(
            any(s["owner"] == "Meera" and s["due"] == "10 April 2026" for s in tasks)
        )
        self.assertTrue(
            any(s["owner"] == "Arjun" and s["due"] == "11 April 2026" for s in tasks)
        )
        self.assertTrue(
            any(
                s["turn"] == "M09" and s["owner"] == s["due"] == "Not stated"
                for s in tasks
            )
        )

    def test_pages(self):
        for r in json.loads((DATA / "required_inputs.json").read_bytes())[
            "pdf_processing_samples"
        ]:
            lang = "hin" if r["language"] == "hi" else "eng"
            t, im, method = extract(
                (ROOT / r["path"]).read_bytes(),
                r["pages"][0],
                lang,
                lang == "hin" or r["mode"] == "ocr",
            )
            self.assertGreater(len(t.strip()), 40)
            self.assertTrue(im.startswith(b"\x89PNG"))
        with self.assertRaises(Exception):
            extract(b"not a pdf")


if __name__ == "__main__":
    unittest.main()

