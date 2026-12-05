# Model selection and architecture decisions (TextLens 2.0)

This document records what was considered for the detector and the Humanizer, what was measured, and why the shipped models were chosen. **Every table below is generated** by `backend/research/make_model_selection.py` from the result files in `backend/research/results/`. The work ran in two Colab sessions: the first session's result files were lost when Colab reset its VM overnight, so its rows come from the summaries it printed (`results/colab_log_2026-12-04.md`); TextLens 1.0 was scored again in the second session and came out identical, so the two sessions are comparable.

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

1. **TextLens 1.0 is blind to 2026 chatbots**: it caught 0% of their answers in the test set (and 15% of the Claude probe texts).
   The off-the-shelf detectors catch far more older AI text but also miss most 2026-chatbot answers (2–22%), and two of
   them flag about a quarter of the non-native (TOEFL) essays.
2. **Fine-tuning Fakespot's RoBERTa on TextLens's training split plus answers from seven 2026 chatbots** (training
   questions only) closed the blind spot: about 99% of the 2026 test answers caught. To estimate how this copes with a
   chatbot it has never seen, one run held GPT-5.6 and Grok 4.6 out of training entirely: it still caught 78% and 98% of them.
3. **The first fine-tune flagged 45% of human CS224N abstracts** (students' machine-learning project abstracts): in the
   training data fluent ML abstracts were mostly AI-written, so the topic had become a cue. Adding 8,000 **human** ML
   abstracts from arXiv (2020 or earlier, CC0, deduplicated against every evaluation set) fixed that (0.7%), but that
   run's early checkpoint then flagged 24% of human college essays.
4. **Validation split by kind of writing showed the pattern behind it**: the fine-tunes flag human *essays* far more
   often than other human writing (5–8% of essay spans at the threshold that lets 1% of all human spans through), and
   essays are also TextLens 1.0's weakest human set (3.0% of test essays flagged, the highest of its human test sets). Three more recipes were trained side by side to find out what helps:
   up-weighting the 2026 answers less (2x instead of 3x), not at all (1x), and giving human essays 3x weight. Keeping
   the last checkpoint at 2x was best (essays 5.7% on validation, against 7.4% for 1x and 6.7% with the essay weight),
   and it is the shipped model (`ft3_all`). On its own, at the same 1% threshold, it flags 3.4% of human CS224N abstracts
   (TextLens 1.0: 11.7%), 10.0% of human college essays (1.0: 0%) and 1.2% of TOEFL essays (same as 1.0), and catches
   99% of the 2026 test answers.
5. **Thresholds.** On validation the neural score on its own caught far more 2026-chatbot text than any combination
   with the classic components (which score those answers as human), so the shipped stacker uses the neural score with a
   length term; the classic ensemble stays as the fallback. Its *likely AI* threshold keeps the overall 1% false-positive
   budget on validation human text. Capping false alarms for every kind of human writing at 3% as well (essays need it)
   cost a lot of recall on validation, so it is an option rather than the default: `TEXTLENS_DETECTOR_CAUTIOUS=true`
   switches to that stricter threshold set. EVALUATION.md §8 shows both, and §5 the whole pipeline on the college essays.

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
