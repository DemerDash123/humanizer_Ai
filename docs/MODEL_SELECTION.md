# Model selection and architecture decisions

This document records what was considered, what could actually be tested in the build environment, and why the shipped architecture was chosen. Claims about third-party models come from their papers or repositories (linked); **none of them were benchmarked here**, because Hugging Face downloads were blocked in the build environment (see "Environment" below).

## Environment that constrained the choice (measured)

| Item | Build environment (cloud VM, not your PC) |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| CPU | 4 vCPU Intel Xeon @ 2.10 GHz |
| GPU | none |
| RAM | 15 GiB |
| Disk free | ~61 GB |
| Python / Node | 3.13 / 22 |
| Network | PyPI, npm, Ubuntu apt and public GitHub reachable; **huggingface.co, pytorch.org, ollama.com blocked** |

Your Windows PC was linked to the session, but no command was run on it and its CPU/GPU/RAM were **not** inspected. Its home folder shows `.ollama` and `miniconda3`, which suggests Ollama is installed; that is why Ollama is the default Humanizer provider.

## Detection: candidates

| Approach | Examples | Strengths (per sources) | Weaknesses | Licence | Local? | Tested here? |
|---|---|---|---|---|---|---|
| Fine-tuned transformer classifier | [OpenAI RoBERTa GPT-2 output detector](https://huggingface.co/openai-community/roberta-base-openai-detector), community RoBERTa/DeBERTa detectors | Strong in-distribution accuracy | Trained on GPT-2 era output (OpenAI model card warns about this); poor transfer to new generators | MIT (OpenAI detector) | Yes, CPU-OK (125M params) | **No** – weights on Hugging Face |
| Zero-shot perplexity ratio | [Binoculars](https://github.com/ahans30/Binoculars) ([paper](https://arxiv.org/abs/2401.12070)) | No training data needed; strong reported results | Needs two 7B LLMs (Falcon-7B / -Instruct) → GPU; authors say "academic purposes only", English-centric, fixed global threshold | BSD-3 (code), model licences apply | GPU recommended | **No** |
| Probability curvature | [Fast-DetectGPT](https://arxiv.org/abs/2310.05130) | Zero-shot, faster than DetectGPT | Needs a neural LM's logits; sensitive to the scoring model | MIT (code) | GPU recommended | **No** |
| Feature + n-gram models | Ghostbuster-style features, stylometry, TF-IDF classifiers | Fast on CPU, interpretable, trainable on available data | Learn the generators/domains they see; weak on unseen generators | — | Yes | **Yes (shipped)** |
| Commercial APIs | GPTZero, Originality.ai, … | Maintained, frequently updated | Opaque; send documents to third parties; documented bias against non-native writers ([Liang et al. 2023](https://arxiv.org/abs/2304.02819)) | Proprietary | No | Historical 2023 scores only (Liang et al. data) |

The [RAID benchmark](https://arxiv.org/abs/2405.07940) (6M+ generations, 11 generators, 8 domains, 11 attacks) found that current detectors are easily fooled by adversarial attacks, sampling changes, repetition penalties and unseen generators. Our own held-out results reproduce that pattern for our detector (see `EVALUATION.md` §4).

## Why the shipped architecture

1. **It is what could be built and validated honestly.** Without neural LM weights, the strongest testable option was a trained ensemble. Every number in `EVALUATION.md` was measured on this exact code.
2. **The ensemble was kept only because it measurably helped.** Validation out-of-fold ROC-AUC: n-gram 0.973, stylometric 0.955, LM-ratio 0.951, n-gram+style 0.979, all three 0.982 (`train.log`).
3. **CPU-friendly and private.** Analysing a ~1,500-word document took 0.27 s for the detector step on the 4-vCPU build VM (measured; 3,000 words took 0.58 s; file extraction, OCR and rendering add to that); no document leaves the server.
4. **Interpretable.** Stylometric features and n-gram weights let the UI explain each flag.
5. **Replaceable.** `app/detection/model.py` (`DetectorModel`) and `engine.py` (`analyze_blocks`) separate the scorer from segmentation and aggregation. A transformer scorer that maps texts to probabilities can be added as another stacker input or swapped in, and then the thresholds re-fit with `research/calibrate.py`.

### Components
* **A – n-gram classifier:** hashed word 1–2-grams + char 3–5-grams, TF-IDF, logistic regression (SGD).
* **B – stylometric GBDT:** 40 style features (sentence-length mean/variation ("burstiness"), MATTR vocabulary diversity, hapax and rare-word rates, punctuation, contractions, pronouns, LLM-associated phrase rate, sentence-opening diversity…) + 150 function-word frequencies, HistGradientBoosting.
* **C – language-model likelihood ratios ("perplexity-style"):** trigram word LMs and 4-gram *word-class* LMs (topic-independent syntax) trained separately on human and AI text; per-token log-likelihood-ratio statistics.
* **Stacker:** logistic regression over A/B/C and their length interactions, fit on validation spans of 15–600 words, giving one score model for sentence windows, paragraphs and whole documents.

## Recommended upgrade path (not done here)

On a machine with Hugging Face access and ideally a GPU, the most promising addition is a Binoculars-style score (two related causal LMs) or a RoBERTa-family classifier fine-tuned on the same leak-free splits (`research/data/corpus.jsonl`), added as a fourth stacker input. Re-run `train.py`, `calibrate.py`, `evaluate.py` and keep it **only if the held-out results improve**, especially on `ood_generator:*` and the false-positive sets.

## Humanizer: model choice

The Humanizer needs a capable instruction-following LLM; none could be downloaded or called here (no API key was available, and the Ollama registry was blocked). So:

* **Default: Ollama (local, private).** Your PC appears to have Ollama. A 7–8B instruct model (e.g. `llama3.1:8b`, `qwen2.5:7b-instruct`) is a reasonable start on a machine with ≥16 GB RAM or a GPU with ≥8 GB VRAM. Quality is lower than frontier cloud models, especially for *Strong* rewrites and academic style.
* **Cloud (best quality, text leaves your machine):** Anthropic (`claude-opus-5-5`) or any OpenAI-compatible API.
* **Safeguards are model-independent:** protected-token verification (numbers, citations, URLs, equations, acronyms, user terms), one automatic retry with feedback, new-number/new-citation and length-change checks, and a word-level diff in which every change can be accepted or rejected.

Rewriting quality with a real model was **not measured** (no model available). The provider code was tested against stub OpenAI-compatible servers.
