# Vaidh · local legal research and evidence review

This demonstration uses the supplied public legal corpus and two synthetic matters. Sources may be incomplete or outdated. The research note is a selection of quotations. Verify their context and authorship. The matter selector separates workspaces in a session. Anyone using this demo can intentionally select either sample. It has no authentication and must never be used with real client data.

## Run

Extract the complete archive before starting. Everything below assumes a working directory containing app.py. A 64-bit Python 3.13 installation is recommended. Windows users can double-click start_windows.cmd. It creates a virtual environment and checks dependencies on each launch. On first use allow a few minutes for pip. No API key, GPU, external index service, accounts or model downloads are needed during inference. Keep about 2 GB disk and 2 GB available RAM for a comfortable local run.

Windows PowerShell:

    py -3.13 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

macOS or Linux with matching wheels:

    python3.13 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Open http://localhost:8501 in a browser if it does not open automatically. Stop the process with Ctrl+C. Use Reset workspace to clear selections, uploads and session results. Start with matter A. All sources, indexes, logs and CPU inference models are included.

## Walkthrough

1. Case desk shows the two parties' statements. Move the pointer across the paper folio. Inspect a statement to open the original.
2. Documents opens four required public samples and the selected matter's files. Choose the English scan and select an amount. Switch to the Hindi statute to inspect the duplicate SHA-256. Its native text is suspect so the reader defaults to OCR. Force OCR can be switched off. You can upload the duplicate or select one page of a new sample (12 MB maximum). Custom pages stay in the session. Use a distinct name to retain a corrected upload. The supplied V1/V2 pair has permanent citations. Session-only uploads do not have a durable version history.
3. Research > Public law. Choose Q10 to inspect the question derived from the petition. Click Search. Open a quotation or a ranked paragraph. Choose Q01, Hybrid, Follow graph links and search again. Compare the original answer in the expander. Graph is a separate pre-reranking experiment. Q09 returns statute evidence with no court/date filters.
4. Comparison. Click the amounts. Switch to response_v2.pdf. Inspect the permanent V1 citation. Check C03, C04 and the remaining claims. The rule checker is limited to payment assertions like these examples. Novel legal claims need human review.
5. Meeting shows edited minutes and raw predictions. Expand a source turn. Inspect M05, M07, M09 and M11. The rules are conservative for this example and are not a general coreference or rescheduling model.
6. Change to B, open Research > Matter files, then Find payment evidence. Expect the B payment and date. Meeting must have no source in B. Cross-matter uploads or comparisons must be reselected after any switch. Re-select A for the original workspace.
7. Benchmarks provides per-question evidence, model comparisons, checks and timing. Recovery opens a malformed test input and reports the failing stage.

## Run tests and rebuild

In the active virtual environment (or replace python with .\.venv\Scripts\python.exe on Windows):

    python -m unittest -v test_vaidh
    python evaluate.py

The second command refreshes results/ including timings on this machine. The report records the original run. Hardware and quantized CPU kernels can change results slightly. The stored full-corpus vectors are paired with assets/dense. To rebuild them in the original order run:

    python engine.py
    python evaluate.py

Full indexing measured about four minutes on the test laptop with six CPU inference threads. The first search also builds BM25 postings in memory. The library comes from data/clean_corpus/documents.jsonl. To restore original inputs copy the entire supplied data folder alongside app.py without altering text or offsets. No judgment PDFs are available. Statutory PDFs use the supplied page maps. Results use zero-based character offsets, exclusive end. PDF page numbers start at one.

## Training and reproduction

training/vaidh_final.py is the complete Marimo notebook with embedded training inputs. With Python 3.13 and uv, run "uv run training/vaidh_final.py" and use the notebook controls, or open the file in Molab. The original training run used Molab CUDA. For local editing use a separate environment with marimo, torch, transformers==4.48.3, safetensors and numpy then run "marimo edit training/vaidh_final.py". Train all downloads the two base models on first use. Save vaidh_final_trained.zip. The original run took under a minute after setup. CPU training may take much longer.

The 60 AI-assisted relevance examples in training/pairs.jsonl were selected from ten train families. Questions and reasons were written against source passages. Selection checks include exact original slices, train membership, held-out family separation and nine-word reference overlap. Review labels in context before representing them as personally verified. Seven questions fit and three whole families validate. A uses unit weights and B triples the hard-negative weight. train_rankers chooses by held-out MRR@5, breaks ties toward A, refits on all 60 and freezes both before public scoring. Method reference: https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/

The role model updates the full encoder using the supplied boundaries, with fixed 12-label order and context rules for initial and final runs. See training/settings.json, epochs.json, meeting_metrics.json, rankers.json and the prediction JSONL files. No public labels are features. The original training was followed by model conversion. In a separate conversion environment, with requirements.txt installed, run:

    python -m pip install torch==2.8.0 transformers==4.48.3 onnx==1.19.1
    python -m zipfile -e vaidh_final_trained.zip export
    python convert.py export
    python evaluate.py

Conversion replaces the three CPU model folders. Copy the new logs, metrics and predictions from export to training to display the new experiment. Only rebuild if reproducing the full pipeline. The packaged ONNX models already run offline. Dynamic quantization can change individual outputs. The meeting dashboard records the original training metrics. Search metrics use the deployed CPU rerankers. The dense index uses a separate frozen general-purpose encoder.

## Online demo

Keep the supplied materials in a private GitHub repository. Only publish the synthetic demo if permitted by the assessment organizer and source terms. Do not put real client material, keys or local environments in this folder. Each model is below 100 MB but above the browser uploader limit. Use GitHub Desktop or Git from this extracted directory and push to an empty private repository.

    git init -b main
    git add .
    git commit -m "Vaidh Streamlit demo"
    git remote add origin https://github.com/YOUR_USERNAME/YOUR_PRIVATE_REPO.git
    git push -u origin main

At https://share.streamlit.io sign in with GitHub, authorize the private repository, choose Create app, select GitHub, enter the repository, main and app.py. Select Python 3.13 under Advanced settings. Click Deploy. No secrets are required. After startup, test each page. Under App settings > Sharing > Who can view this app choose This app is public and searchable if you want open access. Check the streamlit.app URL in a private browser window. Keep the repository private. Cloud memory and upload policies may change. A public link is a demo only. A hosted run has not been verified here.

## Acknowledgements and constraints

The legal data, scenario files, provisional role labels and fictional PDFs come from the Applied AI Student Pack. No claim of current legal authority is made. Models and OCR languages are redistributed here for local assessment. Retain their source licenses and attribution. Model sources:

- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (meeting base and onnx/model_quint8_avx2.onnx for search)
- https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 (rerankers)
- https://github.com/tesseract-ocr/tessdata_fast (eng, hin)

The runtime uses Streamlit, NumPy, pandas, ONNX Runtime, Hugging Face tokenizers, PyMuPDF, Tesseract via tesserocr, RapidFuzz and psutil. Check the relevant source and library terms before redistribution, including PyMuPDF licensing. AI assistance was used for planning, pair preparation, code, notebook creation, testing, reporting and demo production. The candidate ran the training notebook. Scores are from actual runs. There is no guarantee of generalization to new legal contexts. The two-page report and results record observed limitations.
