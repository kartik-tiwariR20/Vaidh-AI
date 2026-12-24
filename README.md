# Vaidh

**Legal research and evidence review for Indian case files**

[Open Vaidh on Streamlit](https://whydh-ai.streamlit.app/)

A supplier says it received **₹80,000**. The buyer says it paid **₹4,80,000** in full. A corrected reply changes the payment date by two days. Which statement can you cite, and what still needs to be verified?

Vaidh brings the documents, legal research and meeting notes for this fictional dispute into one workspace. You can compare what each party said, open the passage behind a claim and see which evidence the legal team still needs to collect.

> **Try it with the sample files.** Both matters are fictional and available to every visitor. The matter selector keeps the workspaces separate during review, but anyone can switch between them. Keep confidential documents off the public demo.

## Explore a case in five minutes

Open the [Streamlit app](https://whydh-ai.streamlit.app/) and select **A · Aster Components** under **Active matter** in the sidebar. All the files you need are already there.

### 1. See where the accounts disagree

On **Case desk**, select **Inspect statement** under either amount. Read the highlighted sentence alongside the original PDF. Notice that the petition gives an amount received but leaves the payment date unstated. The invoice date and due date answer different questions.

### 2. Check what the correction changes

Open **Comparison** and switch from `response_v1.pdf` to `response_v2.pdf`. The reply's payment date changes from **28 March** to **30 March 2026**. The petition's missing date stays missing.

Select **Open permanent citation · response v1 / R2** to see the original wording. Then compare the two decisions under **Check the same claim against two replies**. The original supports the statement about 28 March. The correction no longer supports it. Neither reply proves that a bank transfer occurred.

### 3. Research the disputed certificate

Go to **Research → Public law** and choose **Q10 · Derive from petition.pdf**. Vaidh reads the petition and proposes a question about whether a no-dues certificate prevents a contractor from making a further claim.

Keep **Hybrid + A** selected and click **Search 1,000,000 words**. Open the numbered sources under the research note. Look for the difference between a voluntary settlement and a certificate allegedly signed under pressure.

You can also enter your own question. For example:

> What evidence of loss is needed when a contract specifies compensation for breach?

Use the court, date and document-type filters to narrow the search. For a second way to explore the evidence, choose **Q01**, select **Hybrid**, turn on **Follow graph links** and search again. Under **Evidence paths**, inspect how judgments mention Section 74. A citation shows a connection, not necessarily agreement.

### 4. Find out who needs to do what

Open **Meeting → Minutes**. Expand the source turns beside the action items. Meera agreed to collect bank records by **10 April 2026**. The request for a readable certificate has no assigned owner or deadline.

Switch to **Raw predictions** to see how the model classified each passage, or **Transcript** to check whether a suggestion became a commitment. In this meeting, someone proposed sending a demand letter, but the team never authorised it.

### 5. Try the same invoice in another matter

Switch to **B · Malabar Trading**. Open **Research → Matter files** and select **Find payment evidence**. Both matters use invoice `INV-2026-017`, but B's documents report **₹1,60,000 on 7 April 2026**. This is why an invoice number alone cannot identify the right evidence.

Use **Reset workspace** to clear the session and start again.

## Other ways to use Vaidh

| If you need to… | Where to go |
| --- | --- |
| Check whether a scan preserved an amount or the word “not” | **Documents** — choose an English or Hindi scan, select a detected detail and compare it with the page image. |
| Review a new sample | **Documents → Upload PDF** — choose a page and language. Use **Force OCR** if the selectable text looks corrupted. |
| Find a specific phrase or explore a concept | **Research** — Sparse matches words, Dense finds similar meanings and Hybrid combines the rankings. Hybrid + A or B rescores the top 20 candidates. |
| Check how well the tools performed | **Benchmarks** — inspect individual searches, graph comparisons, meeting roles, OCR errors, claim checks and response times. |

## How much can you rely on the results?

The public library contains **241 Supreme Court judgment records and three statutory extracts**. It covers the supplied material and may omit later developments. The research note quotes selected passages. Open the surrounding text to distinguish a lawyer's submission from the court's finding.

On ten sample searches, reranking raised average **Recall@5 from 65% to 75%**. That means more of the known relevant passages appeared among the first five results. Following graph links slightly lowered the average first-hit ranking on the three graph tests. The **Benchmarks** screen shows both outcomes.

The meeting classifier scored **83.31% macro-F1** across 12 roles on ten held-out meetings before CPU conversion. It can still confuse a past payment date with a future deadline. Check the linked transcript before assigning work.

Vaidh is a research aid. It cannot establish disputed facts or determine which law currently applies to a real matter.

## Project credits

Built for the Applied AI Developer Assignment, Exploration Lab, IIT Kanpur, using the supplied legal corpus and synthetic case materials. Vaidh uses Streamlit, Tesseract OCR, PyMuPDF, ONNX Runtime and fine-tuned MiniLM models. AI assistance contributed to project planning, example preparation, implementation, testing and documentation.
