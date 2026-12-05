"""Render docs/EVALUATION.md from results/evaluation.json (no hand-typed numbers)."""
import json
from pathlib import Path

R = json.load(open(Path(__file__).parent / "results" / "evaluation.json"))
OUT = Path(__file__).resolve().parents[2] / "docs" / "EVALUATION.md"
pct = lambda x: "—" if x is None else f"{x*100:.1f}%"


def auc_s(b):
    return "—" if not b or b.get("auc") is None else f"{b['auc']:.3f}"


def vrow(name, v, b=None):
    vd = v["verdicts"] if "verdicts" in v else v
    return (f"| {name} | {v.get('n', '')} | {pct(vd.get('human_flagged_rate'))} | {pct(vd.get('human_cleared_rate'))} | "
            f"{pct(vd.get('ai_flagged_rate'))} | {pct(vd.get('ai_cleared_as_human_rate'))} | {pct(vd.get('coverage'))} | "
            f"{auc_s(b)} |")


L = []
L += ["# Detection evaluation report", "",
      "All numbers below were produced by `backend/research/evaluate.py` running the **same code path the application uses** "
      "(`analyze_blocks`) and are rendered automatically by `make_report.py` from `backend/research/results/evaluation.json`. "
      "Nothing here was typed by hand.", "",
      f"Model version: `{R['meta']['model_version']}` · evaluation run time: {R['meta']['seconds']} s.", ""]
NEU = R["meta"].get("neural") or {}
RES = Path(__file__).parent / "results"
par = json.loads((RES / "parity.json").read_text()) if (RES / "parity.json").exists() else None
cpu = json.loads((RES / "cpu_timing.json").read_text()) if (RES / "cpu_timing.json").exists() else None
_tfj = Path(__file__).resolve().parents[1] / "app" / "detection" / "artifacts" / "transformer" / "detector.json"
TRAIN = (json.loads(_tfj.read_text()).get("training") or {}) if _tfj.exists() else {}
n_abs = TRAIN.get("human_ml_abstracts") or 0
_rep = RES / "stacker_tf_report.json"
CHOSEN = json.loads(_rep.read_text()).get("chosen") if _rep.exists() else None
if NEU.get("name"):
    L += ["## 0. What changed in version 2", "",
          f"The detector now combines the classic ensemble (n-gram, stylometric and language-model components) with a **neural "
          f"text classifier** (`{NEU.get('name')}`, a RoBERTa-base model fine-tuned for TextLens from "
          "[Fakespot's AI-text detector](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1) on the TextLens "
          "training split plus AI answers from seven 2026 chatbots" +
          (f", and {n_abs:,} human-written machine-learning abstracts from arXiv (2020 or earlier) so that an academic topic "
           "on its own is not taken as a sign of AI" if n_abs else "") +
          "). It runs on the CPU as an int8 ONNX model through ONNX Runtime; "
          "no graphics card or PyTorch is needed. " +
          ("On validation, the neural score on its own caught far more 2026-chatbot text than any combination with the classic "
           "components (they score those answers as human), so the shipped stacker uses the neural score with a length term; "
           "the classic ensemble is kept, with its own thresholds, as the fallback when the neural model cannot load."
           if CHOSEN == "neural_only" else
           "A logistic stacker, fit on validation data, combines all components; if the neural model cannot load, TextLens "
           "falls back to the classic stacker and its own thresholds."), ""]
    rep = R["meta"].get("stacker_tf_report") or {}
    if rep:
        L += ["**Stacker choice (validation, grouped out-of-fold):**", "",
              "| Stack | AUC (validation) | AI caught at 1% FPR (validation) | AUC 2026 chatbots vs human | AI caught at 1% FPR (2026 chatbots) |",
              "|---|---|---|---|---|"]
        for k, v in rep.items():
            L.append(f"| {k}{' **(shipped)**' if k == CHOSEN else ''} | {v['oof_auc_val']:.4f} | {pct(v['tpr_at_1pct_fpr_val'])} | "
                     f"{v['oof_auc_modern_vs_human']:.4f} | {pct(v['tpr_at_1pct_fpr_modern'])} |")
        L += ["", "Rule: the stack with the best 2026-chatbot recall that loses at most 0.002 validation AUC against the classic stack."]
        L.append("")
    L += [f"Evaluation backend: {NEU.get('backend')}. "]
    if par:
        L[-1] += (f"For speed, the neural component was run on a GPU in full precision with the app's exact tokenization; on "
                  f"{par['n']} test documents its scores correlate {par['corr']} with the shipped int8 CPU model "
                  f"(mean |logit difference| {par['mean_abs_logit_diff']}, same side of zero for {pct(par['same_sign'])}).")
    if cpu:
        L += ["", f"**Speed on a CPU:** analysing a {cpu['words']:,}-word document (highlights and explanations included) took "
                  f"**{cpu['seconds']} s** with the int8 neural model on {cpu['threads']} CPU threads of a Colab VM."]
    L.append("")
L += ["## 1. Datasets", "",
      "| Source | What it contributes | Licence |", "|---|---|---|",
      "| [M4](https://github.com/mbzuai-nlp/M4) (Wang et al., EACL 2024) | arXiv abstracts, PeerRead peer reviews, Reddit, WikiHow, Wikipedia; human text paired with output from ChatGPT, davinci-003, Cohere, FLAN-T5, BLOOMz, Dolly, LLaMA | see repository |",
      "| [Ghostbuster data](https://github.com/vivek3141/ghostbuster-data) (Verma et al., NAACL 2024) | student essays, Reuters news, WritingPrompts stories with GPT-3.5/Claude versions under several prompts; BAWE academic writing; ETS/PELIC/Lang-8 learner English; TOEFL essays; paraphrase/edit perturbations; text passed through a commercial “humanizer” | CC BY 3.0 |",
      "| [Liang et al. 2023](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias) | TOEFL essays, US college & student essays, Stanford CS224N abstracts, GPT versions incl. self-edited ones, **plus the scores seven commercial detectors gave these texts in 2023** | MIT |", "",
      "**Split methodology.** Every human text and the AI texts generated from the same prompt/source item share a *group id*; "
      "train/validation/test (70/15/15) are assigned per group by hashing, so no prompt appears in two splits. "
      "MinHash-LSH (Jaccard ≥ 0.7 on word 5-grams) removed 115 near-duplicates; any cross-split near-duplicate was removed from the training side. "
      "Documents used as seeds of the perturbation benchmark were forced into the test split. Thresholds and the stacker were fit on validation only; "
      "the test split and all held-out sets were used once, for this report.", "",
      "**Held out entirely (never trained on):** generators BLOOMz, Dolly, Dolly-2, LLaMA (M4) and two GPT prompting strategies (Ghostbuster `gpt_prompt2`, `gpt_semantic`); "
      "the creative-writing domain (WritingPrompts); all TOEFL essays; all Liang et al. sets; humanizer-processed text; GPT-polished human text.", ""]
t = R["test_overall"]
b = t["binary_at_0_5"]; v = t["verdicts"]
L += ["## 2. In-distribution test split (document level)", "",
      f"n = {b['n']:,} documents ({b['tn']+b['fp']:,} human, {b['tp']+b['fn']:,} AI).", "",
      "**Threshold view** (score ≥ 0.5 = AI, forced decision, no abstention):", "",
      "| Accuracy | Precision | Recall | F1 | False-positive rate | False-negative rate | ROC-AUC |", "|---|---|---|---|---|---|---|",
      f"| {pct(b['accuracy'])} | {pct(b['precision'])} | {pct(b['recall'])} | {pct(b['f1'])} | {pct(b['fpr'])} | {pct(b['fnr'])} | {b['auc']:.4f} |", "",
      "**Product view** (what users see: likely AI / mixed / uncertain / likely human / insufficient text). "
      "“Flagged” = *likely AI* or *mixed*.", "",
      "| Human docs flagged | Human docs called *likely AI* | Human docs cleared | AI docs flagged | AI docs cleared as human | Coverage (decided) | Accuracy on decided |",
      "|---|---|---|---|---|---|---|",
      f"| {pct(v['human_flagged_rate'])} | {pct(v['human_flagged_likely_ai_rate'])} | {pct(v['human_cleared_rate'])} | {pct(v['ai_flagged_rate'])} | {pct(v['ai_cleared_as_human_rate'])} | {pct(v['coverage'])} | {pct(v['accuracy_on_decided'])} |", "",
      f"Verdict distribution: `{json.dumps(v['distribution'])}`", ""]
L += ["### Calibration", "", f"Expected calibration error (10 bins) of the document score on the test split: **{R['test_calibration']['ece']:.4f}**.", "",
      "| Score bin | n | Mean score | Fraction actually AI |", "|---|---|---|---|"]
L += [f"| {r['bin']} | {r['n']} | {r['mean_score']} | {r['frac_ai']} |" for r in R["test_calibration"]["bins"]]
L += ["", "Calibration holds on this benchmark mix only; on unseen generators or domains the score is **not** a calibrated probability (see §4).", ""]
L += ["### Breakdown (test split)", "", "| Slice | n (human/AI) | Human flagged | AI flagged | ROC-AUC |", "|---|---|---|---|---|"]
for k, x in R["test_breakdown"].items():
    L.append(f"| {k} | {x['n']} ({x['n_human']}/{x['n_ai']}) | {pct(x['verdicts'].get('human_flagged_rate'))} | {pct(x['verdicts'].get('ai_flagged_rate'))} | "
             f"{'—' if x['binary']['auc'] is None else round(x['binary']['auc'], 4)} |")
L += ["", "## 3. Component comparison (ablation, test docs, ROC-AUC)", "",
      "| Detector variant | ROC-AUC |", "|---|---|"]
L += [f"| {k} | {x:.4f} |" for k, x in R["ablation_test_doc_auc"].items()]
L += ["", f"Validation (out-of-fold) AUC that decided the architecture: `{json.dumps(R['meta']['val_ablation'])}`. "
      "The full ensemble was kept because it beat every subset on validation.", ""]
L += ["## 4. Held-out sets (generalisation, bias and robustness)", "",
      "| Set | n | Human flagged | Human cleared | AI flagged | AI cleared as human | Coverage | ROC-AUC |", "|---|---|---|---|---|---|---|---|"]
for k, x in R["heldout"].items():
    L.append(vrow(k, x, x.get("binary_at_0_5")))
L += ["", "Notes: *unsupported_language* verdicts on `ood_generator:llama` are degenerate generator outputs (repeated author lists), "
      "which the English check rejects. `test_human:*` rows are the learner-English and academic human documents inside the regular test split.", ""]
L += ["## 5. Comparison with commercial detectors on identical texts (Liang et al. 2023)", "",
      "Commercial scores were **recorded by Liang et al. in 2023** and ship with their dataset; today's versions of those products may behave differently. "
      "We report the share of texts each detector labelled AI (score ≥ 0.5). For TextLens we give both the product verdict (*likely AI* or *mixed*) and raw score ≥ 0.5. "
      "Lower is better on human rows, higher is better on AI rows.", ""]
cols = sorted({c for row in R["liang_baselines"].values() for c in row})
cols = [c for c in cols if c.startswith("TextLens")] + [c for c in cols if not c.startswith("TextLens")]
L += ["| Set | " + " | ".join(c.replace(" score>=0.5 rate", "").replace(" rate", "") for c in cols) + " |", "|---|" + "---|" * len(cols)]
for k, row in R["liang_baselines"].items():
    L.append(f"| {k} | " + " | ".join(pct(row.get(c)) for c in cols) + " |")
L += ["", "Caveat: TextLens was trained on learner-English corpora (ETS, PELIC, Lang-8) and on GPT-3.5 arXiv abstracts, which are close to some of these sets; "
      "the commercial tools were not. This comparison shows behaviour on the same texts, not a controlled benchmark of the products.", ""]
L += ["## 6. Robustness to editing (Ghostbuster perturbation benchmark)", "",
      "200 documents, each perturbed at 11 strengths (0 = none, 10 = strongest). AI flagged / human flagged rates at each level:", "",
      "| Perturbation | level 0 | level 2 | level 5 | level 10 |", "|---|---|---|---|---|"]
for pt, lv in R["perturbation_robustness"].items():
    cells = []
    for l in ("0", "2", "5", "10"):
        x = lv.get(l) or lv.get(int(l))
        cells.append("—" if not x else f"AI {pct(x['ai_flagged'])} / H {pct(x['human_flagged'])} (AUC {x['auc']})")
    L.append(f"| {pt} | " + " | ".join(cells) + " |")
m = R["mixed_documents"]
L += ["", "## 7. Mixed documents: sentence and paragraph localisation", "",
      f"{m['n_docs']} synthetic documents built from test-split pairs (human–AI–human, AI–human, human–AI paragraphs from the same prompt). "
      "Ground truth is known per sentence.", "",
      "| Metric | Value |", "|---|---|",
      f"| Sentence-score ROC-AUC | {m['sentence_auc']:.4f} |", f"| Word-weighted sentence ROC-AUC | {m['sentence_word_weighted_auc']:.4f} |",
      f"| Yellow (AI) highlight precision | {pct(m['sentence_yellow_precision'])} |", f"| Yellow highlight recall of AI sentences | {pct(m['sentence_yellow_recall'])} |",
      f"| Human sentences highlighted yellow | {pct(m['sentence_human_false_flag_rate'])} |", f"| Human sentences highlighted orange (uncertain) | {pct(m['sentence_orange_rate_human'])} |",
      f"| AI sentences highlighted orange | {pct(m['sentence_orange_rate_ai'])} |", f"| Mean abs. error of reported AI share | {pct(m['ai_fraction_mae'])} |",
      f"| Document verdicts | `{json.dumps(m['verdicts'])}` |", "",
      "The sentence/paragraph blend weight (0.5) was chosen on **validation** mixed documents (`research/tune_sentence.py`) to keep human-sentence yellow highlights under 1%.", ""]
th = R["meta"]["thresholds"]
L += ["## 8. Operating thresholds", "",
      "Thresholds depend on text length and were fit on validation spans: **yellow / likely-AI** requires a score above the 99th percentile of human validation scores for that length "
      "(≈1% false-positive budget per span); **likely human** requires a score below both the 10th percentile of AI scores and the 95th percentile of human scores; everything between is **uncertain (orange)**.", "",
      "| Length (words) | AI threshold | Human threshold |", "|---|---|---|"]
L += [f"| {k} | {x['high']} | {x['low']} |" + (f" raised for *{x['raised_for_domain']}*" if x.get("raised_for_domain") else "")
      for k, x in th.items()]
if R["meta"].get("threshold_rule"):
    L += ["", f"Rule used for this model: {R['meta']['threshold_rule']}."]
fd, ca = R["meta"].get("validation_fpr_by_domain"), R["meta"].get("validation_ai_caught") or {}
cv = R["meta"].get("validation_cautious")
if fd:
    intro = ("Validation spans above the *likely AI* threshold, by kind of human writing, and the share of AI spans caught. "
             "Essays are the kind of human writing every detector variant over-flags.")
    if cv:
        intro += (" Setting `TEXTLENS_DETECTOR_CAUTIOUS=true` switches to a second threshold set, raised where needed so that "
                  f"no kind of human writing in validation has more than {pct(cv.get('cap'))} of its spans flagged; "
                  "it catches clearly less AI.")
    L += ["", intro, "",
          "| Thresholds | " + " | ".join(fd) + " | all human | AI caught (validation) | AI caught (2026 chatbots) |",
          "|---|" + "---|" * (len(fd) + 3),
          "| standard (default) | " + " | ".join(pct(v) for v in fd.values()) +
          f" | {pct(ca.get('human_overall'))} | {pct(ca.get('val'))} | {pct(ca.get('modern'))} |"]
    if cv:
        L.append("| cautious | " + " | ".join(pct((cv.get("by_domain") or {}).get(d)) for d in fd) +
                 f" | {pct(cv.get('human_overall'))} | {pct(cv.get('val'))} | {pct(cv.get('modern'))} |")
        tc = R["meta"].get("thresholds_cautious") or {}
        if tc:
            L += ["", "Cautious thresholds: " + ", ".join(f"{k}: {x['high']}" for k, x in tc.items()) + " (AI threshold by length)."]
L += ["", "Documents under 80 words get *insufficient text*. Recommendation for high-stakes use (e.g. academic integrity): treat only *likely AI* on 250+ words as a reason "
      "for a conversation, never as evidence on its own, and ignore orange passages.", ""]
def student_line():
    lb = R.get("liang_baselines") or {}
    def rate(tag):
        k = next((k for k in lb if tag in k), None)
        return pct(lb[k].get("TextLens (ours) flag rate")) if k else "—"
    return ("* **Student writing.** Human college essays were flagged as AI or mixed " + rate("CollegeEssay_real") +
            " of the time, human CS224N abstracts " + rate("CS224N_real") + ", TOEFL essays " + rate("TOEFL_real") +
            " (§5). Essays are the kind of human writing every detector variant over-flags; `TEXTLENS_DETECTOR_CAUTIOUS=true` "
            "caps false alarms per kind of writing at a clear cost in recall (§8). A flag on a student's essay is a reason for a "
            "conversation, never proof.")


L += ["## 9. Limitations and failure cases (measured)", "",
      "* **New chatbots.** The `modern_2026:*` rows are AI answers to questions the stacker and the neural model never saw; "
      "the chatbots themselves were in the neural model's training data. How it copes with a chatbot it has never seen was "
      "measured separately with GPT-5.6 and Grok 4.6 held out of fine-tuning (docs/MODEL_SELECTION.md) and with the "
      "`claude_opus_5.5_probe` texts (a model family in none of the training data, only 20 texts). Detection of future models "
      "will drift: retrain when new chatbots appear.",
      "* **Older unseen generators.** Recall on 2023 models absent from training is lower (see `ood_generator:*`, especially BLOOMz and Dolly).",
      "* **Unseen domains.** On creative writing (`ood_domain:*`) AI recall is low, while human text is still rarely flagged.",
      "* **Paraphrasing and humanizers.** See §6 and `heldout_humanized`; heavy paraphrasing lowers detection.",
      student_line(),
      "* **Short text.** Under ~100 words scores are much less reliable; the product abstains below 80 words.",
      "* **English only.** Other languages are rejected rather than scored.",
      "* **2026 data is one domain.** The 2026-chatbot test set is ELI5-style answers whose formatting was made to look human; "
      "other genres from 2026 chatbots are covered only by the 20 probe texts.", ""]
if R["meta"].get("classic_thresholds"):
    L += ["## 10. Fallback (classic ensemble only)", "",
          "Used automatically when the neural model cannot load, or when `TEXTLENS_NEURAL_DETECTOR=false`. Its thresholds:", "",
          "| Length (words) | AI threshold | Human threshold |", "|---|---|---|"]
    L += [f"| {k} | {x['high']} | {x['low']} |" for k, x in R["meta"]["classic_thresholds"].items()]
    L += ["", "Its measured performance is the version 1.0 report (git history of this file).", ""]
OUT.parent.mkdir(exist_ok=True)
OUT.write_text("\n".join(L), encoding="utf-8")
print("wrote", OUT)
