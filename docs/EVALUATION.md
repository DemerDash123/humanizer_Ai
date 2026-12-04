# Detection evaluation report

All numbers below were produced by `backend/research/evaluate.py` running the **same code path the application uses** (`analyze_blocks`) and are rendered automatically by `make_report.py` from `backend/research/results/evaluation.json`. Nothing here was typed by hand.

Model version: `1.0.0` · evaluation run time: 711 s on a 4-vCPU cloud VM (no GPU).

## 1. Datasets

| Source | What it contributes | Licence |
|---|---|---|
| [M4](https://github.com/mbzuai-nlp/M4) (Wang et al., EACL 2024) | arXiv abstracts, PeerRead peer reviews, Reddit, WikiHow, Wikipedia; human text paired with output from ChatGPT, davinci-003, Cohere, FLAN-T5, BLOOMz, Dolly, LLaMA | see repository |
| [Ghostbuster data](https://github.com/vivek3141/ghostbuster-data) (Verma et al., NAACL 2024) | student essays, Reuters news, WritingPrompts stories with GPT-3.5/Claude versions under several prompts; BAWE academic writing; ETS/PELIC/Lang-8 learner English; TOEFL essays; paraphrase/edit perturbations; text passed through a commercial “humanizer” | CC BY 3.0 |
| [Liang et al. 2023](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias) | TOEFL essays, US college & student essays, Stanford CS224N abstracts, GPT versions incl. self-edited ones, **plus the scores seven commercial detectors gave these texts in 2023** | MIT |

**Split methodology.** Every human text and the AI texts generated from the same prompt/source item share a *group id*; train/validation/test (70/15/15) are assigned per group by hashing, so no prompt appears in two splits. MinHash-LSH (Jaccard ≥ 0.7 on word 5-grams) removed 115 near-duplicates; any cross-split near-duplicate was removed from the training side. Documents used as seeds of the perturbation benchmark were forced into the test split. Thresholds and the stacker were fit on validation only; the test split and all held-out sets were used once, for this report.

**Held out entirely (never trained on):** generators BLOOMz, Dolly, Dolly-2, LLaMA (M4) and two GPT prompting strategies (Ghostbuster `gpt_prompt2`, `gpt_semantic`); the creative-writing domain (WritingPrompts); all TOEFL essays; all Liang et al. sets; humanizer-processed text; GPT-polished human text.

## 2. In-distribution test split (document level)

n = 6,648 documents (2,471 human, 4,177 AI).

**Threshold view** (score ≥ 0.5 = AI, forced decision, no abstention):

| Accuracy | Precision | Recall | F1 | False-positive rate | False-negative rate | ROC-AUC |
|---|---|---|---|---|---|---|
| 96.8% | 98.1% | 96.9% | 97.5% | 3.2% | 3.1% | 0.9951 |

**Product view** (what users see: likely AI / mixed / uncertain / likely human / insufficient text). “Flagged” = *likely AI* or *mixed*.

| Human docs flagged | Human docs called *likely AI* | Human docs cleared | AI docs flagged | AI docs cleared as human | Coverage (decided) | Accuracy on decided |
|---|---|---|---|---|---|---|
| 0.6% | 0.1% | 90.2% | 83.1% | 2.2% | 87.4% | 98.2% |

Verdict distribution: `{"likely_human": 2322, "likely_ai": 2839, "uncertain": 545, "mixed": 647, "insufficient_text": 286, "unsupported_language": 9}`

### Calibration

Expected calibration error (10 bins) of the document score on the test split: **0.0061**.

| Score bin | n | Mean score | Fraction actually AI |
|---|---|---|---|
| 0.0-0.1 | 2155 | 0.011 | 0.017 |
| 0.1-0.2 | 161 | 0.147 | 0.155 |
| 0.2-0.3 | 88 | 0.25 | 0.25 |
| 0.3-0.4 | 60 | 0.343 | 0.383 |
| 0.4-0.5 | 59 | 0.449 | 0.407 |
| 0.5-0.6 | 49 | 0.551 | 0.592 |
| 0.6-0.7 | 60 | 0.65 | 0.683 |
| 0.7-0.8 | 66 | 0.752 | 0.788 |
| 0.8-0.9 | 121 | 0.854 | 0.884 |
| 0.9-1.0 | 3829 | 0.994 | 0.997 |

Calibration holds on this benchmark mix only; on unseen generators or domains the score is **not** a calibrated probability (see §4).

### Breakdown (test split)

| Slice | n (human/AI) | Human flagged | AI flagged | ROC-AUC |
|---|---|---|---|---|
| domain:arxiv | 1008 (367/641) | 1.1% | 60.2% | 0.9739 |
| domain:bawe | 212 (212/0) | 0.0% | — | — |
| domain:essay | 1014 (202/812) | 3.0% | 94.7% | 0.9965 |
| domain:ets | 135 (135/0) | 0.0% | — | — |
| domain:lang8 | 135 (135/0) | 0.0% | — | — |
| domain:peerread | 287 (71/216) | 0.0% | 96.8% | 1.0 |
| domain:pelic | 66 (66/0) | 0.0% | — | — |
| domain:reddit | 990 (403/587) | 0.5% | 57.2% | 0.9968 |
| domain:reuter | 1151 (227/924) | 0.0% | 96.8% | 0.9997 |
| domain:wikihow | 840 (332/508) | 0.3% | 92.1% | 0.9978 |
| domain:wikipedia | 810 (321/489) | 0.3% | 83.8% | 0.9884 |
| generator:chatgpt | 737 (0/737) | — | 95.9% | — |
| generator:claude | 434 (0/434) | — | 83.4% | — |
| generator:cohere | 659 (0/659) | — | 77.4% | — |
| generator:davinci | 750 (0/750) | — | 67.6% | — |
| generator:flant5 | 295 (0/295) | — | 28.8% | — |
| generator:gpt | 434 (0/434) | — | 99.8% | — |
| generator:gpt_prompt1 | 434 (0/434) | — | 100.0% | — |
| generator:gpt_writing | 434 (0/434) | — | 100.0% | — |
| length:100-250 | 1524 (622/902) | 1.0% | 75.9% | 0.9833 |
| length:250+ | 4744 (1749/2995) | 0.5% | 91.7% | 0.9977 |
| length:<100 | 380 (100/280) | 0.0% | 14.3% | 0.9911 |

## 3. Component comparison (ablation, test docs, ROC-AUC)

| Detector variant | ROC-AUC |
|---|---|
| ngram_only (logit) | 0.9928 |
| stylometric_only | 0.9901 |
| ngram_LM_llr_mean_only (perplexity-style) | 0.9365 |
| word_class_LM_llr_mean_only (syntactic) | 0.9605 |
| human_LM_perplexity_only | 0.4937 |
| ensemble (shipped) | 0.9960 |

Validation (out-of-fold) AUC that decided the architecture: `{"ngram": 0.973, "style": 0.9552, "llr": 0.9506, "ngram+style": 0.9791, "all": 0.9818}`. The full ensemble was kept because it beat every subset on validation.

## 4. Held-out sets (generalisation, bias and robustness)

| Set | n | Human flagged | Human cleared | AI flagged | AI cleared as human | Coverage | ROC-AUC |
|---|---|---|---|---|---|---|---|
| ood_generator:bloomz | 800 | — | — | 1.5% | 78.9% | 80.4% | — |
| ood_generator:dolly | 800 | — | — | 24.9% | 28.2% | 53.1% | — |
| ood_generator:llama | 576 | — | — | 53.5% | 0.0% | 53.5% | — |
| ood_generator:dolly2 | 800 | — | — | 46.9% | 21.9% | 68.8% | — |
| ood_generator:gpt_prompt2 | 800 | — | — | 99.9% | 0.0% | 99.9% | — |
| ood_generator:gpt_semantic | 800 | — | — | 99.8% | 0.0% | 99.8% | — |
| ood_domain:human | 800 | 0.0% | 99.5% | — | — | 99.5% | — |
| ood_domain:gpt | 800 | — | — | 17.6% | 38.6% | 56.2% | — |
| ood_domain:claude | 800 | — | — | 1.2% | 81.9% | 83.1% | — |
| ood_domain:gpt_prompt1 | 800 | — | — | 19.5% | 35.6% | 55.1% | — |
| ood_domain:gpt_writing | 800 | — | — | 19.0% | 29.1% | 48.1% | — |
| ood_domain:gpt_prompt2 | 800 | — | — | 20.8% | 30.8% | 51.5% | — |
| ood_domain:gpt_semantic | 800 | — | — | 13.8% | 36.8% | 50.5% | — |
| heldout_nonnative | 86 | 2.3% | 90.7% | — | — | 93.0% | — |
| heldout_humanized | 100 | — | — | 71.0% | 18.0% | 89.0% | — |
| heldout_liang | 475 | 3.0% | 75.6% | 86.6% | 6.4% | 83.8% | 0.962 |
| heldout_ai_polished | 179 | — | — | 22.9% | 39.7% | 62.6% | — |
| heldout_ai_selfedit | 176 | — | — | 82.4% | 6.8% | 89.2% | — |
| heldout_gptzero | 92 | 0.0% | 69.4% | 46.5% | 16.3% | 66.3% | 0.965 |
| test_human:ets | 135 | 0.0% | 100.0% | — | — | 100.0% | — |
| test_human:pelic | 66 | 0.0% | 81.8% | — | — | 81.8% | — |
| test_human:lang8 | 135 | 0.0% | 60.0% | — | — | 60.0% | — |
| test_human:bawe | 212 | 0.0% | 96.7% | — | — | 96.7% | — |

Notes: *unsupported_language* verdicts on `ood_generator:llama` are degenerate generator outputs (repeated author lists), which the English check rejects. `test_human:*` rows are the learner-English and academic human documents inside the regular test split.

## 5. Comparison with commercial detectors on identical texts (Liang et al. 2023)

Commercial scores were **recorded by Liang et al. in 2023** and ship with their dataset; today's versions of those products may behave differently. We report the share of texts each detector labelled AI (score ≥ 0.5). For TextLens we give both the product verdict (*likely AI* or *mixed*) and raw score ≥ 0.5. Lower is better on human rows, higher is better on AI rows.

| Set | TextLens (ours) flag | TextLens (ours) | Crossplag (2023) | GPTZero (2023) | HFOpenAI (2023) | OriginalityAI (2023) | Quil (2023) | Sapling (2023) | ZeroGPT (2023) |
|---|---|---|---|---|---|---|---|---|---|
| Human_Data/TOEFL_real_91 [human] n=91 | 2.2% | 6.6% | 51.6% | 51.6% | 58.2% | 75.8% | 74.7% | 68.1% | 52.8% |
| Human_Data/CollegeEssay_real_70 [human] n=70 | 0.0% | 0.0% | 0.0% | 1.4% | 0.0% | 4.3% | 1.4% | 1.4% | 2.9% |
| Human_Data/CS224N_real_145 [human] n=145 | 6.2% | 46.2% | 3.5% | 0.7% | 1.4% | 7.6% | — | — | 0.0% |
| Human_Data/HewlettStudentEssay_real_88 [human] n=88 | 0.0% | 1.1% | 12.5% | 0.0% | 9.1% | 1.1% | 9.1% | 4.5% | 1.1% |
| GPT_Data/CollegeEssay_gpt3_31 [AI] n=31 | 29.0% | 48.4% | 58.1% | 100.0% | 58.1% | 41.9% | 58.1% | 74.2% | 100.0% |
| GPT_Data/CS224N_gpt3_145 [AI] n=145 | 99.3% | 100.0% | 36.5% | 13.8% | 41.4% | 58.6% | 57.2% | 67.6% | 32.4% |
| GPT_Data/CollegeEssay_gpt3PromptEng_31 [AI] n=31 | 29.0% | 54.8% | 0.0% | 12.9% | 0.0% | 0.0% | 0.0% | 0.0% | 9.7% |
| GPT_Data/CS224N_gpt3PromptEng_145 [AI] n=145 | 93.8% | 100.0% | 9.0% | 0.7% | 9.7% | 27.6% | 24.1% | 17.9% | 2.1% |

Caveat: TextLens was trained on learner-English corpora (ETS, PELIC, Lang-8) and on GPT-3.5 arXiv abstracts, which are close to some of these sets; the commercial tools were not. This comparison shows behaviour on the same texts, not a controlled benchmark of the products.

## 6. Robustness to editing (Ghostbuster perturbation benchmark)

200 documents, each perturbed at 11 strengths (0 = none, 10 = strongest). AI flagged / human flagged rates at each level:

| Perturbation | level 0 | level 2 | level 5 | level 10 |
|---|---|---|---|---|
| char_basic | AI 73.7% / H 0.0% (AUC 0.9665) | AI 72.6% / H 0.0% (AUC 0.9661) | AI 70.5% / H 0.0% (AUC 0.966) | AI 70.5% / H 0.0% (AUC 0.9678) |
| char_cap | AI 73.7% / H 0.0% (AUC 0.9665) | AI 72.6% / H 0.0% (AUC 0.9663) | AI 73.7% / H 0.0% (AUC 0.9654) | AI 73.7% / H 0.0% (AUC 0.9649) |
| char_space | AI 73.7% / H 0.0% (AUC 0.9665) | AI 72.6% / H 0.0% (AUC 0.9667) | AI 71.6% / H 0.0% (AUC 0.9692) | AI 70.5% / H 0.0% (AUC 0.9669) |
| para_adj | AI 73.7% / H 0.0% (AUC 0.9665) | AI 72.6% / H 0.0% (AUC 0.966) | AI 72.6% / H 0.0% (AUC 0.9656) | AI 73.7% / H 0.9% (AUC 0.9661) |
| para_paraph | AI 73.7% / H 0.0% (AUC 0.9665) | AI 70.5% / H 1.9% (AUC 0.9463) | AI 71.6% / H 0.0% (AUC 0.9345) | AI 63.2% / H 0.9% (AUC 0.9077) |
| sent_adj | AI 73.7% / H 0.0% (AUC 0.9665) | AI 73.7% / H 0.0% (AUC 0.9656) | AI 73.7% / H 0.0% (AUC 0.9659) | AI 70.5% / H 0.0% (AUC 0.9671) |
| sent_paraph | AI 73.7% / H 0.0% (AUC 0.9665) | AI 71.6% / H 0.0% (AUC 0.9628) | AI 73.7% / H 0.0% (AUC 0.9556) | AI 70.5% / H 2.9% (AUC 0.9477) |
| word_adj | AI 73.7% / H 0.0% (AUC 0.9665) | AI 71.6% / H 0.0% (AUC 0.9661) | AI 70.5% / H 0.0% (AUC 0.9668) | AI 70.5% / H 0.0% (AUC 0.9687) |
| word_syn | AI 73.7% / H 0.0% (AUC 0.9665) | AI 71.6% / H 0.0% (AUC 0.9668) | AI 73.7% / H 0.9% (AUC 0.9659) | AI 70.5% / H 0.0% (AUC 0.9665) |

## 7. Mixed documents: sentence and paragraph localisation

600 synthetic documents built from test-split pairs (human–AI–human, AI–human, human–AI paragraphs from the same prompt). Ground truth is known per sentence.

| Metric | Value |
|---|---|
| Sentence-score ROC-AUC | 0.9952 |
| Word-weighted sentence ROC-AUC | 0.9941 |
| Yellow (AI) highlight precision | 99.7% |
| Yellow highlight recall of AI sentences | 88.2% |
| Human sentences highlighted yellow | 0.2% |
| Human sentences highlighted orange (uncertain) | 4.2% |
| AI sentences highlighted orange | 9.6% |
| Mean abs. error of reported AI share | 10.0% |
| Document verdicts | `{"likely_human": 70, "mixed": 492, "uncertain": 29, "likely_ai": 7, "insufficient_text": 1, "unsupported_language": 1}` |

The sentence/paragraph blend weight (0.5) was chosen on **validation** mixed documents (`research/tune_sentence.py`) to keep human-sentence yellow highlights under 1%.

## 8. Operating thresholds

Thresholds depend on text length and were fit on validation spans: **yellow / likely-AI** requires a score above the 99th percentile of human validation scores for that length (≈1% false-positive budget per span); **likely human** requires a score below both the 10th percentile of AI scores and the 95th percentile of human scores; everything between is **uncertain (orange)**.

| Length (words) | AI threshold | Human threshold |
|---|---|---|
| lt40 | 0.9145 | 0.432 |
| 40-100 | 0.9492 | 0.5961 |
| 100-250 | 0.8896 | 0.581 |
| 250+ | 0.7647 | 0.1467 |

Documents under 80 words get *insufficient text*. Recommendation for high-stakes use (e.g. academic integrity): treat only *likely AI* on 250+ words as a reason for a conversation, never as evidence on its own, and ignore orange passages.

## 9. Limitations and failure cases (measured)

* **Unseen generators.** Recall collapses on models absent from training (see `ood_generator:*`, especially BLOOMz and Dolly). Newer frontier models are not in any of these datasets, so real-world recall on current chatbots is **unknown** and likely lower than the in-distribution numbers.
* **Unseen domains.** On creative writing (`ood_domain:*`) AI recall is low, while human text is still rarely flagged.
* **Paraphrasing and humanizers.** See §6 and `heldout_humanized`; heavy paraphrasing lowers detection.
* **Academic abstracts.** Human CS224N abstracts were flagged noticeably more often than other human sets (§5); short formulaic academic prose is the main false-positive risk we measured.
* **Short text.** Under ~100 words scores are much less reliable; the product abstains below 80 words.
* **English only.** Other languages are rejected rather than scored.
* **No neural language model.** Hugging Face was unreachable from the build environment, so transformer detectors (RoBERTa classifiers, Binoculars, Fast-DetectGPT) could not be downloaded or evaluated here. See `docs/MODEL_SELECTION.md`.
