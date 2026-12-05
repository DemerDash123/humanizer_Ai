"""Render docs/MODEL_SELECTION.md tables from the benchmark result files (no hand-typed numbers).

Inputs (research/results/): bench_results.json, speed_results.json (bench_transformers.py / bench_speed.py)
                            humanizer_summary.json, humanizer_cpu.json (eval_humanizer.py)
The narrative around the tables lives in research/model_selection_notes.md (written after looking at them).
"""
import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parents[2] / "docs" / "MODEL_SELECTION.md"
NOTES = Path(__file__).resolve().parent / "model_selection_notes.md"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else {}


pct = lambda x: "—" if x is None else f"{x*100:.1f}%"
num = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"
B, S, H, HC = load("bench_results.json"), load("speed_results.json"), load("humanizer_summary.json"), load("humanizer_cpu.json")
HG = load("human_groups.json")
_shipped = Path(__file__).resolve().parents[1] / "app" / "detection" / "artifacts" / "transformer" / "detector.json"
SHIPPED = json.loads(_shipped.read_text()).get("name") if _shipped.exists() else None

DET_INFO = {
    "textlens_current": ("TextLens 1.0 classic ensemble", "—", "this repo"),
    "desklib_deberta_large": ("desklib/ai-text-detector-v1.01", "DeBERTa-v3-large", "MIT"),
    "tabularis_modernbert_base": ("tabularisai/ai-text-detection", "ModernBERT-base", "MIT"),
    "vanguard_modernbert_large": ("ShantanuT01/vanguard-ai-text-detector", "ModernBERT-large", "MIT"),
    "fakespot_roberta_base": ("fakespot-ai/roberta-base-ai-text-detection-v1", "RoBERTa-base", "Apache-2.0"),
    "jaspai_modernbert_raidmix": ("jaspai/modernbert-ai-text-detector-raid-mix", "ModernBERT-base", "MIT"),
    "ettin_68m_onnx": ("Deckard618/textdet (ettin-68m)", "Ettin 68M encoder", "MIT"),
    "ettin_150m_onnx": ("Deckard618/textdet (ettin-150m)", "Ettin 150M encoder", "MIT"),
    "ft_logo": ("TextLens fine-tune, GPT-5.6 + Grok 4.6 held out", "RoBERTa-base (from Fakespot)", "Apache-2.0"),
    "ft_all": ("TextLens fine-tune, all 2026 chatbots", "RoBERTa-base (from Fakespot)", "Apache-2.0"),
    "ft2_all": ("TextLens fine-tune, all 2026 chatbots + 8,000 human ML abstracts", "RoBERTa-base (from Fakespot)", "Apache-2.0"),
    "soup": ("Weight average of the two fine-tunes above", "RoBERTa-base (from Fakespot)", "Apache-2.0"),
    "ft3_all": ("TextLens fine-tune, all 2026 chatbots + 8,000 human ML abstracts, 2026 spans weighted 2x, last checkpoint",
                "RoBERTa-base (from Fakespot)", "Apache-2.0"),
    "ft4_all": ("TextLens fine-tune, all 2026 chatbots + 8,000 human ML abstracts, 2026 spans not up-weighted, last checkpoint",
                "RoBERTa-base (from Fakespot)", "Apache-2.0"),
    "ft5_all": ("TextLens fine-tune, all 2026 chatbots + 8,000 human ML abstracts, 2026 spans 2x, human essays 3x, last checkpoint",
                "RoBERTa-base (from Fakespot)", "Apache-2.0"),
}
if SHIPPED in DET_INFO:
    t, b, lic = DET_INFO[SHIPPED]
    DET_INFO[SHIPPED] = (f"**{t} (shipped)**", b, lic)


def g(r, s, k):
    return (r.get("sets", {}).get(s) or {}).get(k)


def mean_of(r, prefix, k):
    v = [x.get(k) for n, x in r.get("sets", {}).items() if n.startswith(prefix) and x.get(k) is not None]
    return sum(v) / len(v) if v else None


L = []
if NOTES.exists():
    L.append(NOTES.read_text(encoding="utf-8").split("<!-- TABLES -->")[0].rstrip())
    L.append("")
L += ["## Detector candidates: accuracy (document level)", "",
      "Every model was given the same documents (first 600 words). Each model's threshold was set so that **1% of the "
      "validation human documents** score above it, then applied unchanged to every set below. *Human flagged* should be low, "
      "*AI caught* high. `2026 chatbots` = AI answers from seven 2026 models (GPT-5.6, Gemini 3.7 Flash, Grok 4.6, DeepSeek V4, "
      "Qwen 3.8 Max, GLM-5.3, Nemotron 3.5); `Claude probe` = 20 texts written for this test by Claude Opus 5.5.", "",
      "| Model | Base | Test AUC | Test: human flagged | Test: AI caught | 2026 chatbots caught | Claude probe caught | Non-native human flagged | Liang human/AI (flag/catch) | Humanized AI caught | Creative-writing AI caught | Unseen 2023 generators caught |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for name, r in B.items():
    title, base, _ = DET_INFO.get(name, (name, "", ""))
    if "error" in r:
        L.append(f"| {title} | {base} | failed: `{r['error'][:80]}` | | | | | | | | | |")
        continue
    L.append(" | ".join([
        f"| {title}", base, num(g(r, "test", "auc")), pct(g(r, "test", "human_flagged")), pct(g(r, "test", "ai_caught")),
        pct(g(r, "modern_2026_test", "ai_caught")), pct(g(r, "claude_probe", "ai_caught")), pct(g(r, "heldout_nonnative", "human_flagged")),
        f"{pct(g(r, 'heldout_liang', 'human_flagged'))} / {pct(g(r, 'heldout_liang', 'ai_caught'))}",
        pct(g(r, "heldout_humanized", "ai_caught")),
        pct(mean_of(r, "ood_domain:", "ai_caught")), pct(mean_of(r, "ood_generator:", "ai_caught"))]) + " |")
L += ["", "Some candidates were trained on public corpora that overlap with parts of the TextLens test split "
      "(e.g. RAID or M4-derived data), so their *Test* columns may be optimistic. The 2026-chatbot, Claude-probe, "
      "Liang and non-native columns are the fairest comparison.", ""]

if B:
    first = next(iter(B.values()))
    gens = sorted({k.split(":")[2] for r0 in B.values() for k in r0.get("sets", {}) if k.startswith("modern_2026_test:generator:")})
    if gens:
        L += ["### 2026 chatbots, per generator (test questions; share caught at the 1% threshold)", "",
              "For *TextLens fine-tune, GPT-5.6 + Grok 4.6 held out* those two chatbots were never seen in training, so their "
              "columns show how the approach copes with a new chatbot.", "",
              "| Model | " + " | ".join(x.split("/")[-1] for x in gens) + " |", "|---|" + "---|" * len(gens)]
        for name, r in B.items():
            if "error" in r:
                continue
            cells = [pct((r["sets"].get(f"modern_2026_test:generator:{x}:ai") or {}).get("rate_flagged")) for x in gens]
            L.append(f"| {DET_INFO.get(name, (name,))[0]} | " + " | ".join(cells) + " |")
        L.append("")

GROUP_NAMES = {"heldout_liang:cs224n_abstract:H": "CS224N student abstracts", "heldout_liang:college_essay:H": "College essays",
               "heldout_liang:student_essay_us:H": "US student essays", "heldout_nonnative:toefl:H": "TOEFL essays (non-native)",
               "test:arxiv:H": "arXiv papers (test split)", "test:essay:H": "Essays (test split)",
               "test:bawe:H": "BAWE student writing (test split)"}
_ORDER = ("heldout_liang", "heldout_nonnative", "heldout_gptzero", "test")
if HG:
    keys = sorted({k for v in HG.values() for k in v if k.endswith(":H")},
                  key=lambda k: (_ORDER.index(k.split(":")[0]) if k.split(":")[0] in _ORDER else 9, k))
    have = [(k, GROUP_NAMES.get(k, k[:-2].replace("heldout_", "").replace(":", ": ").replace("_", " "))) for k in keys]
    L += ["### Human writing flagged as AI, by group (same 1% threshold)", "",
          "The overall *human flagged* rate hides groups where a detector does much worse. These are the groups most "
          "at risk: students, non-native writers and academic abstracts.", "",
          "| Model | " + " | ".join(f"{t} (n={next((v[k]['n'] for v in HG.values() if k in v), '?')})" for k, t in have) + " |",
          "|---|" + "---|" * len(have)]
    for name, v in HG.items():
        L.append(f"| {DET_INFO.get(name, (name,))[0]} | " + " | ".join(pct((v.get(k) or {}).get("rate")) for k, _ in have) + " |")
    L.append("")

# Candidates from the first Colab session: its result files were lost when Colab reset the VM, so their rows come
# from the summaries that session printed (research/results/colab_log_2026-12-04.md; same documents, same threshold rule).
LOG = RES / "colab_log_2026-12-04.md"


def parse_log():
    import re
    blocks = re.findall(r"```\n(.*?)```", LOG.read_text(encoding="utf-8"), re.S)
    doc = [ln for ln in blocks[0].splitlines() if ln.strip()]
    head = [h.strip() for h in doc[0].split("|")]
    rows = {c[0]: dict(zip(head[1:], c[1:])) for c in ([x.strip() for x in ln.split("|")] for ln in doc[1:])}
    groups = {}
    for ln in blocks[1].splitlines():
        name, _, rest = ln.partition(": ")
        for item in rest.split(" | "):
            m = re.match(r"(\S+) ([\d.]+)% \(n=(\d+)\)", item.strip())
            if m:
                groups.setdefault(name, {})[m.group(1)] = (float(m.group(2)), int(m.group(3)))
    return rows, groups


def cell(v):
    v = (v or "-").replace("auc ", "").replace("H ", "").replace("AI ", "").strip()
    return "—" if v == "-" else v.replace(" ", " · ")


if LOG.exists():
    LR, LG = parse_log()
    old_rows = [m for m in LR if m not in B]
    if old_rows:
        cols = [("test", "Test: AUC · human flagged · AI caught"), ("modern_2026_test", "2026 chatbots (test questions)"),
                ("claude_probe", "Claude probe"), ("heldout_nonnative", "TOEFL human flagged"),
                ("heldout_liang", "Liang: AUC · human · AI"), ("heldout_humanized", "Humanized AI"),
                ("heldout_ai_polished", "AI-polished human text"), ("ood_domain:gpt", "Stories, GPT"),
                ("ood_domain:claude", "Stories, Claude"), ("ood_generator:bloomz", "BLOOMz"), ("ood_generator:dolly", "Dolly")]
        same = ""
        if "textlens_current" in LR and "textlens_current" in B:
            def as_logged(st):          # the current result for one set, written the way the log prints it
                x = B["textlens_current"].get("sets", {}).get(st) or {}
                if x.get("auc") is not None:
                    return f"auc {x['auc']:.3f} H {x['human_flagged']*100:.1f}% AI {x['ai_caught']*100:.1f}%"
                if x.get("ai_caught") is not None:
                    return f"AI {x['ai_caught']*100:.1f}%"
                return f"H {x['human_flagged']*100:.1f}%" if x.get("human_flagged") is not None else "-"
            diff = [k for k, v in LR["textlens_current"].items() if as_logged(k) != v]
            same = (" TextLens 1.0 was measured again in the final session and came out identical on all "
                    f"{len(LR['textlens_current'])} sets, so the two sessions are comparable." if not diff else
                    " TextLens 1.0 was measured again in the final session; it differs on " + ", ".join(diff) +
                    ", so compare across the two sessions with care.")
        L += ["### Candidates measured in the first Colab session", "",
              "The off-the-shelf detectors and the first fine-tunes were measured in an earlier Colab session. Its result files "
              "were lost when Colab reset the VM overnight, so these rows are the summaries that session printed "
              "([research/results/colab_log_2026-12-04.md](../backend/research/results/colab_log_2026-12-04.md)): same documents, "
              "same 1%-of-validation-humans threshold rule." + same, "",
              "| Model | " + " | ".join(t for _, t in cols) + " |", "|---|" + "---|" * len(cols)]
        for m in LR:
            if m in old_rows or m == "textlens_current":
                L.append(f"| {DET_INFO.get(m, (m,))[0]} | " + " | ".join(cell(LR[m].get(k)) for k, _ in cols) + " |")
        gk = [("heldout_liang:cs224n_abstract:H", "CS224N student abstracts"), ("heldout_liang:college_essay:H", "College essays"),
              ("heldout_liang:student_essay_us:H", "US student essays"), ("heldout_nonnative:toefl:H", "TOEFL essays"),
              ("heldout_gptzero:gptzero_set:H", "GPTZero set, human"), ("test:essay:H", "Essays (test split)")]
        gm = [m for m in LG if m not in HG or m == "textlens_current"]
        if gm:
            L += ["", "Human writing flagged, by group, in that session:", "",
                  "| Model | " + " | ".join(f"{t} (n={next((LG[m][k][1] for m in LG if k in LG[m]), '?')})" for k, t in gk) + " |",
                  "|---|" + "---|" * len(gk)]
            for m in gm:
                L.append(f"| {DET_INFO.get(m, (m,))[0]} | " + " | ".join(
                    f"{LG[m][k][0]:.1f}%" if k in LG[m] else "—" for k, _ in gk) + " |")
        L.append("")

if S:
    L += ["## Detector candidates: cost on a PC without a graphics card", "",
          "int8 ONNX models run with ONNX Runtime on **2 CPU threads** (Colab CPU), the way TextLens runs them. "
          "*Parity* compares the int8 model with the full-precision GPU model on the same 800 documents.", "",
          "| Model | int8 file | RAM for the model | 1 chunk of 512 tokens | 16 sentence windows | AUC int8 / full precision | logit correlation |",
          "|---|---|---|---|---|---|---|"]
    for name, r in S.items():
        title = DET_INFO.get(name, (name,))[0]
        if "error" in r:
            L.append(f"| {title} | export failed: `{r['error'][:80]}` | | | | | |")
            continue
        L.append(f"| {title} | {r.get('size_mb')} MB | {r.get('ram_mb')} MB | {r.get('ms_doc_chunk_512')} ms | {r.get('ms_16_windows')} ms | "
                 f"{num(r.get('parity_auc_int8'))} / {num(r.get('parity_auc_fp32'))} | {num(r.get('corr_logit_fp32_int8'))} |")
    L.append("")

if H:
    L += ["## Humanizer models: measured quality", "",
          "40 paragraphs (human news/Wikipedia/arXiv/essays, AI text from 2023 models, AI text from 2026 chatbots, non-native "
          "essays), rewritten through TextLens's own pipeline (natural/medium for all, academic/light for every fourth). "
          "*Facts kept* = TextLens's checker found every number, citation, acronym and name and nothing new. *Meaning* = "
          "embedding similarity original↔rewrite (all-mpnet-base-v2). Judge scores (1–5) come from Gemma 4 12B, which is "
          "not a candidate, shown original and rewrite without the model name. *CPU speed* = Ollama on 2 CPU threads, no GPU.", "",
          "| Model | Facts kept | Meaning (cosine) | Judge: meaning | Judge: clarity | Judge: grammar | Added claims | Words changed (medium / light) | CPU speed | Memory (4K context) | Errors |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in H.items():
        cpu = (HC.get(m) or {}).get("cpu_tok_s")
        ram = (HC.get(m) or {}).get("ram_gb")
        L.append(f"| {m} | {pct(r['facts_kept'])} | {num(r['meaning_cos'])} | {num(r['judge_meaning'], 2)} | {num(r['judge_clarity'], 2)} | "
                 f"{num(r['judge_grammar'], 2)} | {pct(r['added_facts'])} | {pct(r['changed_words_medium'])} / {pct(r['changed_words_light'])} | "
                 f"{'—' if cpu is None else f'{cpu} tokens/s'} | {'—' if ram is None else f'{ram} GB'} | {r['errors']}/{r['n']} |")
    L.append("")
if NOTES.exists() and "<!-- TABLES -->" in NOTES.read_text(encoding="utf-8"):
    L.append(NOTES.read_text(encoding="utf-8").split("<!-- TABLES -->")[1].strip())
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", OUT)
