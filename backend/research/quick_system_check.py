"""Flag rates of the whole TextLens pipeline (current detector.joblib: stacker + thresholds) on the sets that
decide which neural model ships: Liang et al. human and GPT subsets, the 2026-chatbot test answers and the
Claude probe texts. Same code path as evaluate.py and the app ("flagged" = verdict likely_ai or mixed).

Usage (Colab, TextLens environment, after train_stacker_tf.py for the model):
  TEXTLENS_RESEARCH_NEURAL=torch:/content/bench/onnx/<name> python research/quick_system_check.py <label>
Appends one JSON line to research/results/system_checks.jsonl and prints it.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from joblib import Parallel, delayed

import neural_research
from common import DATA
from app.detection.engine import Block, analyze_blocks
from app.services.extraction import blocks_from_plain

RESEARCH_DET = neural_research.from_env()
LI = Path(os.environ.get("DATA_ROOT", "/home/user")) / "weixin-liang/chatgpt-detector-bias/Data_and_Results"
SETS = [("Human_Data/TOEFL_real_91", 0), ("Human_Data/CollegeEssay_real_70", 0), ("Human_Data/CS224N_real_145", 0),
        ("Human_Data/HewlettStudentEssay_real_88", 0), ("GPT_Data/CollegeEssay_gpt3_31", 1), ("GPT_Data/CS224N_gpt3_145", 1)]


def run_doc(text):
    r = analyze_blocks([Block(id=b.id, text=b.text, kind=b.kind) for b in blocks_from_plain(text)], explain=False)
    return r["verdict"]


def rates(texts):
    par = dict(n_jobs=3, backend="threading") if RESEARCH_DET is not None else dict(n_jobs=4)
    v = Parallel(batch_size=16, **par)(delayed(run_doc)(t) for t in texts)
    n = len(v)
    return dict(n=n, flagged=round(sum(x in ("likely_ai", "mixed") for x in v) / max(1, n), 4),
                likely_ai=round(sum(x == "likely_ai" for x in v) / max(1, n), 4))


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "current"
    out = dict(label=label, neural=None if RESEARCH_DET is None else RESEARCH_DET.cfg.get("name"))
    for sub, lab in SETS:
        texts = [x["document"] for x in json.load(open(LI / sub / "data.json"))]
        out[f"{sub.split('/')[1]} [{'human' if lab == 0 else 'AI'}]"] = rates(texts)
    mt = DATA / "modern_test.jsonl"
    if mt.exists():
        out["2026 chatbots, test questions [AI]"] = rates([json.loads(l)["text"] for l in open(mt, encoding="utf-8")])
    probe = Path(__file__).resolve().parent / "probe_texts.json"
    if probe.exists():
        out["Claude probe [AI]"] = rates([x["text"] for x in json.loads(probe.read_text())])
    line = json.dumps(out)
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    with open(res / "system_checks.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
