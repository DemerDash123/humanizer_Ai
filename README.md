# TextLens: AI-writing detection and humanization

TextLens is a self-hosted web app that:

* analyses documents (PDF, Word .docx/.doc, RTF, ODT, TXT/Markdown, scanned PDFs and images via OCR, or pasted text) for **AI-generated-text indicators** at document, paragraph and sentence level;
* shows the **complete original document** with suspicious passages highlighted (yellow = elevated AI indicators, orange = uncertain), with explanations for each flag;
* exports **annotated PDF and Word copies** (highlights + comments + a summary page) without changing the original wording;
* includes a **Humanizer** that improves clarity and flow with a language model of your choice, verifies that numbers, citations and key terms survived, and lets you accept or reject every change in a side-by-side view;
* keeps **history** of documents, analyses and revisions, with rename, download and delete.

> **Read this first.** AI-text detection is uncertain. Scores are statistical indicators measured on public benchmark data, **not proof of authorship**. Measured accuracy is much lower on text from AI models and domains not seen in training, on paraphrased text, and on short passages. See [docs/EVALUATION.md](docs/EVALUATION.md). The Humanizer is a writing-quality tool; it does not promise, and is not designed, to evade detectors.

![Analysis view](docs/screenshots/analysis.png)

## Contents
0. [Desktop app on Windows](#windows-setup-exe-easiest)
1. [Architecture](#architecture)
2. [Installation](#installation)
3. [Running](#running)
4. [Humanizer providers](#humanizer-providers)
5. [Configuration](#configuration)
6. [Testing](#testing)
7. [Re-training and evaluating the detector](#re-training-and-evaluating-the-detector)
8. [Features](#features)
9. [Known limitations](#known-limitations)
10. [Troubleshooting](#troubleshooting)

## Architecture

```
frontend/  React 19 + TypeScript + Vite + Tailwind 4 (SPA, served by the backend in production)
backend/
  app/main.py            FastAPI app, security headers, access log (no bodies), SPA hosting
  app/api.py             REST API (auth, documents, analyses, exports, humanizer, history, privacy)
  app/security.py        argon2 passwords, server-side sessions (HttpOnly cookie), CSRF, rate limits
  app/db.py              SQLAlchemy models (SQLite by default; any SQLAlchemy URL works)
  app/storage.py         Fernet-encrypted file storage (originals, extracted text, results, revisions)
  app/jobs.py            background job pool; resumes interrupted analyses after a restart
  app/services/
    extraction.py        validation (magic bytes, size, zip-bomb, encrypted PDF), PDF/DOCX/TXT extraction
                         with structure (headings, lists, tables, footnotes), LibreOffice conversion
                         (.doc/.rtf/.odt), Tesseract OCR for scanned pages and images, char->layout maps
    annotate.py          highlights on a COPY of the original PDF/DOCX at exact character ranges,
                         Word comments, summary page, page rendering for the in-app page view
  app/detection/
    text_utils.py        normalisation, paragraph/sentence segmentation with offsets
    features.py          stylometric / burstiness / function-word / lexical-pattern features
    ngram_lm.py          compact human-vs-AI n-gram language models (perplexity-style signal)
    model.py             DetectorModel: n-gram LR + stylometric GBDT + LM ratios (+ neural score) -> stacker;
                         keeps the classic stacker as an automatic fallback
    transformer.py       optional neural detector: int8 ONNX model + tokenizer run with ONNX Runtime on
                         the CPU (no PyTorch), long texts scored in pieces, cached
    textnorm.py          input normalization shared by training, benchmarks and the app
    engine.py            segmentation into paragraph units and sentence windows, batched scoring,
                         length-aware thresholds, verdicts (likely AI / mixed / uncertain / likely human /
                         insufficient text / unsupported language), explanations
    artifacts/detector.joblib   trained ensemble
    artifacts/transformer/      neural model (int8 model.onnx, kept in the repo as model.onnx.part00…,
                                tokenizer.json, detector.json)
  app/humanizer/
    providers.py         two engines (local + optional cloud): Ollama (native API, thinking off),
                         Groq, OpenAI-compatible, OpenAI, Anthropic
    engine.py            prompts per style & intensity, chunking, protected-token verification + retry,
                         word-level diffs
  research/              dataset builder, training, calibration, tuning, evaluation, report generator
  tests/                 pytest suite + fixture documents
docs/                    EVALUATION.md, MODEL_SELECTION.md, screenshots
```

Detection pipeline: extract blocks → merge short blocks into ≥40-word paragraph units → score every unit, a ≥40-word window around every sentence, and ≤600-word chunks for the document score (one batched model call) → blend sentence and paragraph evidence → apply length-specific thresholds fit on validation data → aggregate into a verdict, word shares and explanations.

## Windows setup (.exe), easiest

1. Download **`TextLens-Setup-<version>.exe`** from the [Releases page](https://github.com/DemerDash123/humanizer_Ai/releases/latest).
2. Double-click it and click through. It needs no administrator rights and installs to `%LOCALAPPDATA%\Programs\TextLens`. Python, every package and the detector model are inside, so nothing else is downloaded.
3. Open **TextLens** from the Desktop or Start menu. It opens straight into the app, with no sign-in.

Uninstall from Windows *Settings → Apps*. Your documents and settings are in `%LOCALAPPDATA%\TextLens`. Windows SmartScreen may warn because the installer is not code-signed: click *More info → Run anyway*. Build the installer yourself with `installer/build_installer.sh` (Linux, needs `nsis`).

## Desktop app on Windows from source

1. Install **Python 3.12 or 3.13** from [python.org](https://www.python.org/downloads/) (tick *Add python.exe to PATH*).
2. Double-click **`Install TextLens App.bat`** once. It sets everything up and puts a **TextLens** icon on your Desktop and in the Start menu.
3. Double-click the **TextLens** icon. TextLens opens in its own window, with no black console and no browser. Closing the window stops it.

The desktop app has no sign-in: it opens straight into the tool with one local profile (`TEXTLENS_SINGLE_USER=true`, set automatically). Everything runs on your computer. The window uses Microsoft Edge WebView2, which is built into Windows 10 and 11. Downloads (annotated PDF/Word, revised documents) go to your Downloads folder. To remove the icons, double-click `Uninstall TextLens App.bat`; to remove TextLens completely, delete the folder (your saved documents are in `backend\var`).

## Browser mode on Windows (double-click)

1. Install **Python 3.12 or 3.13** from [python.org](https://www.python.org/downloads/) and tick *Add python.exe to PATH*. Node.js is not needed: the built web interface is included.
2. Double-click **`Create Desktop Shortcut.bat`** once. It puts a **TextLens** icon on your Desktop and in the Start menu.
3. Double-click the **TextLens** icon. The first start installs everything (a few minutes, once). Your browser then opens http://127.0.0.1:8000 by itself.
4. Keep the black TextLens window open while you use the app. Close it to stop TextLens. Clicking the icon while TextLens is already running just opens the browser.

You can also double-click `TextLens.bat` directly. Do not double-click `run.ps1`: Windows opens .ps1 files in Notepad.

## Installation

Requirements: **Python 3.12 or 3.13** (tested on 3.13), **Node.js 20+** (tested on 22), and optionally:

| Tool | Needed for | Install |
|---|---|---|
| Tesseract OCR | scanned PDFs and images | Ubuntu: `sudo apt install tesseract-ocr` · macOS: `brew install tesseract` · Windows: [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki), then set `TEXTLENS_TESSERACT_CMD` if it is not on PATH |
| LibreOffice | .doc/.rtf/.odt input; annotated **PDF** export of Word documents | [libreoffice.org](https://www.libreoffice.org/download/) · set `TEXTLENS_SOFFICE_PATH` on Windows if needed |
| Ollama (or another LLM) | Humanizer, local engine | [ollama.com](https://ollama.com), then `ollama pull qwen3.5:4b` (6–8 GB RAM, no GPU) or a larger model if you have a GPU |

Without LibreOffice, Word-document PDF exports fall back to a re-rendered (less faithful) PDF and .doc/.rtf/.odt uploads are refused with an explanation. Without Tesseract, scanned pages are skipped with a warning.

Linux / macOS:
```bash
cd textlens
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
cd frontend && npm ci && npm run build && cd ..
cp .env.example .env      # then edit if needed
```

Windows (PowerShell):
```powershell
cd textlens
python -m venv .venv
.\.venv\Scripts\pip install -r backend\requirements.txt
cd frontend; npm ci; npm run build; cd ..
copy .env.example .env
```

The trained detector is included (`backend/app/detection/artifacts/detector.joblib`); no model download is needed.

## Running

```bash
./run.sh            # Linux/macOS
TextLens.bat        # Windows (or double-click it)
```
Open http://127.0.0.1:8000, create an account, and start with **AI Detector**. Data is stored in `backend/var/` (database, encrypted files, generated secrets). **Back up `backend/var/.storage_key`** (or set `TEXTLENS_STORAGE_ENCRYPTION_KEY`): without it, stored documents cannot be decrypted.

Development mode with hot reload:
```bash
cd backend && ../.venv/bin/uvicorn app.main:app --reload --port 8000
cd frontend && npm run dev      # http://localhost:5173 (proxies /api to :8000)
```
API docs: http://127.0.0.1:8000/api/docs (disabled when `TEXTLENS_ENV=production`).

For a server deployment, put it behind HTTPS (nginx/Caddy), set `TEXTLENS_COOKIE_SECURE=true`, `TEXTLENS_ENV=production`, explicit `TEXTLENS_SECRET_KEY` / `TEXTLENS_STORAGE_ENCRYPTION_KEY`, and consider `TEXTLENS_ALLOW_REGISTRATION=false` after creating accounts. Rate limits are per process and in memory; use one worker process or put a shared limiter in front.

## Humanizer providers

The Humanizer has two engines, picked per rewrite on the Humanizer page:

* **Local (default)** – `TEXTLENS_HUMANIZER_PROVIDER/MODEL/BASE_URL/API_KEY`. Usually Ollama on this computer: private, works offline, speed depends on your hardware.
* **Cloud (optional)** – `TEXTLENS_HUMANIZER_CLOUD_PROVIDER/MODEL/BASE_URL/API_KEY`. Default provider `groq` with `openai/gpt-oss-120b`: a much larger open model on Groq's free tier (rate-limited per minute and per day). In the desktop app you can paste a free key from [console.groq.com/keys](https://console.groq.com/keys) on the **Settings** page; it is stored only in `%LOCALAPPDATA%\TextLens\settings.env` and never sent back to the browser.

| Provider | Privacy | Setup |
|---|---|---|
| `ollama` (local default) | Local, text stays on your machine | Install Ollama and keep it running. With 8 GB of RAM or more: `ollama pull qwen3.5:4b` (best in our test). With less than 8 GB: `ollama pull qwen2.5:3b` (about 2.2 GB in memory, nearly the same quality). The desktop app picks the best installed model for the computer's memory unless `TEXTLENS_HUMANIZER_MODEL` is set. TextLens calls Ollama's native API with thinking switched off and a 4K context (`TEXTLENS_HUMANIZER_NUM_CTX`) so small PCs do not run out of memory. |
| `groq` (cloud default) | Cloud: text is sent to Groq | Free key from console.groq.com; reasoning is kept short and hidden; rate-limit replies are retried automatically |
| `openai_compatible` | Depends on server | `..._BASE_URL=http://localhost:1234/v1` (LM Studio, vLLM, llama.cpp server…) or a hosted endpoint plus `..._API_KEY` |
| `openai` | Cloud | `..._MODEL`, `..._API_KEY` |
| `anthropic` | Cloud | `..._MODEL=claude-opus-5-5`; key from `ANTHROPIC_API_KEY`, `ant auth login`, or `..._API_KEY` |
| `disabled` | — | Humanizer UI shows setup instructions |

Keys are read only from the environment or settings file, never logged, never returned to the browser. **Settings** shows whether each engine is configured and reachable. Numbers, citations, URLs, equations, acronyms and **proper names** are protected automatically; anything else can be added as keep-terms.

## Configuration
All settings are environment variables prefixed `TEXTLENS_` (or lines in `.env`); see `.env.example` for the full list with defaults: limits (file size 25 MB, 400 pages, 120k words, 10 files per upload), OCR DPI, rate limits, worker count, database URL, cookie security.

Neural detector: `TEXTLENS_NEURAL_DETECTOR=false` switches it off (classic ensemble only, e.g. on very old PCs); `TEXTLENS_NEURAL_THREADS` sets the CPU threads it may use (default: up to 4). If the model files are missing or cannot be loaded, TextLens falls back to the classic ensemble and its own thresholds automatically; **Settings → About the detector** shows which one is active. `TEXTLENS_DETECTOR_CAUTIOUS=true` uses a stricter *likely AI* threshold that keeps false alarms at or below 3% for every kind of human writing in validation (essays are the hardest); it catches clearly less AI (docs/EVALUATION.md §8). In the desktop app, put the line in `%LOCALAPPDATA%\TextLens\settings.env`.

## Testing

```bash
cd backend && ../.venv/bin/python -m pytest -q          # 74 tests: extraction, OCR, detection, neural detector
                                                        # (tiny ONNX model, parts, fallback), API, exports,
                                                        # humanizer (stub providers, local + cloud engines,
                                                        # model choice by RAM), auth, CSRF, rate limits,
                                                        # isolation between users, encryption at rest,
                                                        # deletion, restart recovery
cd frontend && npx playwright test                       # end-to-end in Chrome: full workflow, downloads,
                                                        # humanizer review, history, dark mode, mobile layout
```
Playwright uses the system Chrome (`channel: chrome`); set `PW_CHANNEL=chromium` after `npx playwright install chromium` to use the bundled browser. The E2E run starts its own backend with a throwaway data directory and a stub LLM (`backend/tests/stub_llm.py`) that only exists for tests.

Test fixtures in `backend/tests/fixtures/` are generated by `make_fixtures.py` from Ghostbuster test-split essays (CC BY 3.0).

## Re-training and evaluating the detector

```bash
.venv/bin/pip install -r backend/requirements-dev.txt
# clone the public datasets next to the repo (or set DATA_ROOT):
git clone --depth 1 https://github.com/mbzuai-nlp/M4 ../mbzuai-nlp/M4
git clone --depth 1 https://github.com/vivek3141/ghostbuster-data ../vivek3141/ghostbuster-data
git clone --depth 1 https://github.com/Weixin-Liang/ChatGPT-Detector-Bias ../weixin-liang/chatgpt-detector-bias
cd backend/research
DATA_ROOT=$(realpath ../../..) python build_dataset.py     # leak-free splits -> data/corpus.jsonl
PYTHONPATH=.. python train.py                               # ~10 min on 4 CPUs
PYTHONPATH=.. python feature_reference.py && PYTHONPATH=.. python calibrate.py
PYTHONPATH=.. python tune_sentence.py                       # optional: sentence blend on validation
PYTHONPATH=.. python evaluate.py && python make_report.py   # ~15 min -> docs/EVALUATION.md
```
Uploaded user documents are **never** used for training.

### The neural detector (needs a GPU; the scripts are written for Google Colab)

```bash
# in a Colab terminal, after cloning this repo to /content/tl:
bash backend/research/colab_setup.sh                    # public corpora + TextLens environment + dataset
python backend/research/modern_sets.py                  # 2026-chatbot answers (mild-rgb/eli5-human-vs-ai), split by question
bash backend/research/colab_ft2.sh                      # fine-tune RoBERTa (Fakespot) on TextLens train + 2026 chatbots
                                                        # + 8,000 human ML abstracts (~45 min on a T4)
bash backend/research/colab_after_ft2.sh                # benchmark it against the other candidates, int8 ONNX export
bash backend/research/colab_phase2.sh ft2_all           # stacker, full evaluation, reports, installer
```
`colab_phase2.sh` writes `textlens-2.0-repo-files.tgz`: the retrained `detector.joblib`, the int8 model as
`model.onnx.part00…` (GitHub refuses files over 100 MB; `research/split_model.py` makes the parts, TextLens and the
installer join them), the result files and the regenerated `docs/EVALUATION.md` and `docs/MODEL_SELECTION.md`.
Unpack it at the repository root. The model choice and every candidate's numbers are in
[docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md).

## Features

Implemented and tested:
* Upload (drag-and-drop, multiple files) of PDF, DOCX, DOC, RTF, ODT, TXT, MD, PNG/JPG/TIFF/BMP/WEBP; paste/write text.
* OCR for scanned PDF pages and images, with confidence warnings.
* Structure-aware extraction: headings, paragraphs, lists, tables, footnotes/endnotes (DOCX), repeated headers/footers and page numbers excluded (PDF).
* Clear errors for corrupted, empty, binary, renamed, password-protected, oversized and zip-bomb files.
* Detection at document, paragraph and sentence level; verdicts *likely AI / mixed / uncertain / likely human / insufficient text / unsupported language*; AI-indicator score; word shares; counts; reliability level; explanations (stylometric signals vs. typical values, wording that leaned AI or human in training data).
* Interactive viewer: full document with yellow/orange highlights, previous/next navigation, click for details, zoom, page view of the real layout, paragraph list.
* Annotated downloads: PDF (highlight annotations with notes on a copy of the original PDF; DOCX via LibreOffice) and Word (highlights + comments, original styles and tables preserved), optional summary page, JSON report.
* Humanizer: 6 styles × 3 intensities, keep-terms, extra preferences, whole document or selected passages, sent directly from flagged passages; verification of protected content with automatic retry; side-by-side diff with per-change accept/reject, per-paragraph accept/reject, manual editing, restore original, rewrite selection again; export DOCX (keeps original Word formatting for Word inputs), PDF, TXT; re-analyse the revision.
* Originals and every revision stored separately; the original file is never modified.
* History with search, rename, download original, delete (documents, analyses, revisions); dashboard statistics.
* Accounts, argon2 hashing, HttpOnly SameSite cookies, CSRF tokens, per-user isolation, rate limits, security headers/CSP, encrypted storage, delete-all-data and delete-account, content-free logging, job recovery after restart.
* Responsive layout, dark/light theme, keyboard-accessible highlights, ARIA labels, reduced-motion support.

## Known limitations

* **Detector generalisation** (measured, see EVALUATION.md): strong on generators and domains in the training data, weak on unseen generators (e.g. BLOOMz, Dolly) and unseen domains (creative writing). Current frontier chatbots are not represented in the public datasets used, so real-world recall on them is unknown.
* **False positives** concentrate in short, formulaic academic prose (e.g. human CS224N abstracts).
* **English only.**
* **Humanizer quality** was measured for the four local models on 50 rewrites each, with an LLM judge (MODEL_SELECTION.md). The judge's scores sit near the top of its 1–5 scale, so they separate the models only coarsely; the facts-kept and added-claims checks are the sharper measures. The cloud engine (Groq) was not measured.
* PDF inputs cannot be re-written in place; Humanizer exports for PDFs are new DOCX/PDF/TXT files. Annotated PDF highlighting depends on the PDF's text layer (OCR pages use OCR word boxes).
* DOCX headers/footers and Word comments are not analysed. Footnotes and endnotes are analysed and highlighted in the annotated DOCX.
* Rate limits and the job queue are in-process (single server process).

## Troubleshooting

| Problem | Fix |
|---|---|
| Settings → *About the detector* says the classic ensemble is active | The neural model files are missing or damaged (`backend/app/detection/artifacts/transformer/`: `model.onnx` or all `model.onnx.part*` files, `tokenizer.json`, `detector.json`), or `TEXTLENS_NEURAL_DETECTOR=false`. TextLens still works, with the version 1 accuracy. |
| `detector model could not be loaded` in the log | `backend/app/detection/artifacts/detector.joblib` missing or scikit-learn version differs from `requirements.txt`; reinstall pinned requirements or retrain. |
| "Converting .doc files requires LibreOffice" | Install LibreOffice; on Windows set `TEXTLENS_SOFFICE_PATH`. |
| "OCR is not available (Tesseract is not installed)" | Install Tesseract; on Windows set `TEXTLENS_TESSERACT_CMD`. |
| Humanizer: "Could not connect to the ollama server" | Start Ollama (`ollama serve`) and pull the model in `TEXTLENS_HUMANIZER_MODEL`. |
| Humanizer: "Model … was not found" | `ollama pull <model>` or fix `TEXTLENS_HUMANIZER_MODEL`. |
| Humanizer is very slow | Use a smaller/faster model, a GPU, or the *Light* intensity; long documents are rewritten in ~350-word chunks. |
| "Invalid or missing CSRF token" | Reload the page (session changed), or sign in again. |
| Blank page at :8000 | Build the frontend: `cd frontend && npm run build`. |
| Stored files unreadable after moving the app | Copy `backend/var/.storage_key` (or set `TEXTLENS_STORAGE_ENCRYPTION_KEY`) together with the data. |
| "Too many requests" | Wait for the indicated seconds or raise the `TEXTLENS_RATE_*` limits. |
