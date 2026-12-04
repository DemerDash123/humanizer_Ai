# Model selection and architecture decisions (TextLens 2.0)

This document records what was considered for the detector and the Humanizer, what was measured, and why the shipped models were chosen. **Every table below is generated** by `backend/research/make_model_selection.py` from the result files in `backend/research/results/`; nothing in them was typed by hand.

## Constraints

| | |
|---|---|
| Target PC | Windows, **6 GB RAM**, integrated graphics (no CUDA GPU) |
| Consequence for the detector | the neural model must run on the CPU through ONNX Runtime (int8), fit in a few hundred MB of RAM, and analyse a document in seconds, next to Windows and a browser |
| Consequence for the Humanizer | the local model must stay at or below about 3.5 GB (Gemma 4 E2B/E4B at 4.3–6.6 GB and every 7B+ model are out); a free cloud option (Groq) covers stronger rewriting |
| Research environment | Google Colab free tier (NVIDIA T4) for benchmarking, fine-tuning and evaluation; the TextLens build VM (no Hugging Face access) for code and tests |

## Detector candidates

| Candidate | Why it was considered | What happened |
|---|---|---|
| [MELD](https://arxiv.org/abs/2605.06903) (May 2026) | Strongest open detector reported on RAID and on 2026 chatbots | **Not benchmarked**: gated download, and its current release has about 1B parameters (4 GB), too large for a 6 GB PC |
| [desklib v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01) (DeBERTa-v3-large) | Long-time RAID leader | Benchmarked |
| [Tabularis](https://huggingface.co/tabularisai/ai-text-detection) (ModernBERT-base) | Trained on RAID plus six datasets (about 11M texts) | Benchmarked |
| [Fakespot](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1) (RoBERTa-base) | Small, Apache-2.0, strong cross-dataset results | Benchmarked; **base of the shipped model** |
| [Ettin 68M](https://huggingface.co/Deckard618/textdet) (ONNX) | Smallest, already int8 | Benchmarked on the deciding sets only |
| Vanguard (ModernBERT-large, PAN 2026), jaspai ModernBERT | Recent | Not completed: ModernBERT inference ran about ten times slower than expected on Colab's T4 in this setup |
| Binoculars, Fast-DetectGPT | Zero-shot | Not tested: need two 7B language models on a GPU; the MELD paper reports they catch 0.6% and 17% of 2026-chatbot text at 1% false positives |

## What the measurements showed

1. **TextLens 1.0 is blind to 2026 chatbots** (see the 2026-chatbot column). Off-the-shelf detectors catch far more older AI text, but they also miss most 2026-chatbot answers in this set, and several flag many non-native or student essays.
2. **Fine-tuning a small model on TextLens's own training split plus AI answers from the 2026 chatbots** (training questions only) fixed the 2026 blind spot. To see how this copes with a chatbot it has never seen, one run held GPT-5.6 and Grok 4.6 out of training completely; the per-generator table shows how often those two were still caught.
3. **The first fine-tune flagged many human CS224N abstracts** (short machine-learning project abstracts by students). In the training data, fluent ML/NLP abstracts were mostly AI-written, so the topic itself had become a cue. The shipped recipe adds 8,000 **human** ML abstracts from arXiv (2020 or earlier, before chatbots; CC0), deduplicated against every evaluation set, and the checkpoint is chosen with a penalty on false positives for held-out human abstracts.
4. The neural score is not used alone: a logistic stacker fit on validation data combines it with the classic n-gram, stylometric and language-model components, and the length-dependent thresholds keep the 1% false-positive budget on validation human text (EVALUATION.md §0 and §8).

## Humanizer

Four local models that fit a 6–8 GB PC were run through TextLens's own rewrite pipeline (50 rewrites each) and
judged blind by Gemma 4 12B (table below). All four kept the meaning well; **qwen3.5:4b** was best (no added
claims in 50 rewrites, highest meaning scores) and is the default on PCs with 8 GB of RAM or more.
**qwen2.5:3b** and **qwen3.5:2b** were close behind; qwen2.5:3b needs the least memory (about 2.2 GB with a 4K
context), so on PCs with less than 8 GB the desktop app prefers it (`app/humanizer/local_models.py`).
phi4-mini lost a protected number, name or citation more often (88% of rewrites fully intact, against 96–98%).
The cloud engine (Groq) was not part of this benchmark: no API key was available when it ran.

<!-- TABLES -->

## Limits of this selection

* The 2026-chatbot test set is one genre (ELI5-style answers, with formatting post-processed to look human). Other genres from current chatbots are covered only by the 20 Claude Opus 5.5 probe texts.
* New chatbots keep appearing; the held-out-chatbot experiment estimates, but cannot guarantee, how detection holds up for future models. Re-run `finetune_neural.py` + `train_stacker_tf.py` with new data when it drops.
* The judge for Humanizer quality is itself a language model (Gemma 4 12B); its scores are a consistent comparison between candidates, not an absolute quality grade.
