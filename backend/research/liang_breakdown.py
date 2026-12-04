"""Per-group human/AI flag rates on the Liang et al. sets (and other held-out humans) for each benchmarked model."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/bench")
rows = [json.loads(l) for l in open(out / "texts.jsonl")]
res = json.loads((out / "bench_results.json").read_text())
table = {}          # model -> "set:domain:H|AI" -> {"rate": share flagged, "n": count}; saved as human_groups.json
for name, r in res.items():
    if "error" in r:
        continue
    f = out / f"scores_{name}.npy"
    if not f.exists() or len(np.load(f)) != len(rows):
        f = out / f"scores_{name}_subset.npy"
        if not f.exists():
            continue
    s = np.load(f)
    if r["info"].get("flipped"):
        s = 1 - s
    thr = r["info"]["threshold_1pct_val"]
    g = defaultdict(list)
    for row, sc in zip(rows, s):
        if row["set"] in ("heldout_liang", "heldout_nonnative", "heldout_gptzero") or \
                (row["set"] == "test" and row["domain"] in ("arxiv", "essay", "bawe", "ets", "pelic", "lang8")):
            g[(row["set"], row["domain"], row["label"])].append(sc)
    cells = []
    for (st, dom, lab), v in sorted(g.items()):
        v = np.array(v, dtype=float)
        if np.isnan(v).all():
            continue
        key = f"{st}:{dom}:{'H' if lab == 0 else 'AI'}"
        rate = float((v[~np.isnan(v)] >= thr).mean())
        table.setdefault(name, {})[key] = dict(rate=round(rate, 4), n=int((~np.isnan(v)).sum()))
        cells.append(f"{key} {rate*100:.1f}% (n={len(v)})")
    print(f"{name}: " + " | ".join(cells))
(out / "human_groups.json").write_text(json.dumps(table, indent=1))
