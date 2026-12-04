"""Average the weights of two TextLens fine-tunes of the same base model ("model soup", Wortsman et al. 2022).

    python research/model_soup.py OUT_DIR MODEL_A MODEL_B [WEIGHT_A=0.5]

Both models must come from the same base checkpoint (finetune_neural.py with the same --base). The result is a
normal Hugging Face model directory that bench_transformers.py, bench_speed.py and phase 2 can use; its
textlens_finetune.json records both parents so the reports can say what it is.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def soup(out: Path, a: Path, b: Path, wa: float = 0.5) -> None:
    ma = AutoModelForSequenceClassification.from_pretrained(a, torch_dtype=torch.float32)
    mb = AutoModelForSequenceClassification.from_pretrained(b, torch_dtype=torch.float32)
    sa, sb = ma.state_dict(), mb.state_dict()
    assert sa.keys() == sb.keys(), "different architectures"
    mixed = {k: (wa * v + (1 - wa) * sb[k]) if v.is_floating_point() else v for k, v in sa.items()}
    ma.load_state_dict(mixed)
    out.mkdir(parents=True, exist_ok=True)
    ma.save_pretrained(out)
    AutoTokenizer.from_pretrained(a).save_pretrained(out)
    fa = json.loads((a / "textlens_finetune.json").read_text())
    fb = json.loads((b / "textlens_finetune.json").read_text())
    assert fa["base"] == fb["base"], "different base models"
    info = dict(fa, soup=dict(parents=[str(a), str(b)], weights=[wa, 1 - wa]),
                holdout=sorted(set(fa.get("holdout", [])) | set(fb.get("holdout", []))))
    info["args"] = dict(fa.get("args") or {}, arxiv_human=max(int((fa.get("args") or {}).get("arxiv_human") or 0),
                                                            int((fb.get("args") or {}).get("arxiv_human") or 0)))
    (out / "textlens_finetune.json").write_text(json.dumps(info, indent=1))
    for extra in ("special_tokens_map.json",):
        if (a / extra).exists() and not (out / extra).exists():
            shutil.copy(a / extra, out / extra)
    print("soup written to", out)


if __name__ == "__main__":
    soup(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.5)
