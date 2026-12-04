"""Export AI text from 2026 chatbots for training/evaluating the combined detector.

Writes research/data/modern_train.jsonl  (eli5-human-vs-ai train + validation splits, AI rows)
       research/data/modern_test.jsonl   (its test split, AI rows; questions never overlap with train)
Each line: {"text", "label": 1, "generator", "group"}. Needs the `datasets` package.
The human half of that dataset is not redistributed, so false-positive rates come from TextLens's
human sets.
"""
import json
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
ds = load_dataset("mild-rgb/eli5-human-vs-ai")
for name, splits in (("modern_train", ("train", "validation")), ("modern_test", ("test",))):
    n = 0
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for sp in splits:
            for row in ds[sp]:
                if row["label"] != "ai" or not row["text"]:
                    continue
                f.write(json.dumps(dict(text=row["text"], label=1, generator=row["model"],
                                        group=f"eli5:{row['question_id']}")) + "\n")
                n += 1
    print(name, n)
