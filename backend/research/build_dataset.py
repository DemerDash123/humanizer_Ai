"""Build leak-free train/val/test splits from public detection corpora.

Sources (all downloaded from their public GitHub repositories):
  * M4 (mbzuai-nlp/M4)            - arXiv abstracts, PeerRead reviews, Reddit, WikiHow, Wikipedia
  * Ghostbuster (vivek3141/ghostbuster-data) - student essays, Reuters news, WritingPrompts stories,
                                     non-native/academic human corpora, paraphrase perturbations,
                                     AI text run through a commercial "humanizer"
  * Liang et al. (Weixin-Liang/ChatGPT-Detector-Bias) - TOEFL, college essays, CS224N abstracts

Leakage controls
  * every human/AI pair produced from the same prompt/source item shares a *group id*; splits are
    assigned per group, never per document
  * MinHash-LSH near-duplicate detection (Jaccard >= 0.7 on word 5-gram shingles); any cluster that
    touches more than one split is moved wholly into the earliest of {test, val, train}
  * documents later used as perturbation seeds are forced into the test split
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from datasketch import MinHash, MinHashLSH

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.detection.text_utils import normalize_for_model, word_count  # noqa: E402

ROOT = Path(os.environ.get("DATA_ROOT", "/home/user"))
M4 = ROOT / "mbzuai-nlp/M4/data"
GB = ROOT / "vivek3141/ghostbuster-data"
LI = ROOT / "weixin-liang/chatgpt-detector-bias/Data_and_Results"
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

rng = random.Random(13)
CAP_PER_FILE = 1200  # pairs sampled per (domain, generator) file
MIN_WORDS = 40

IN_DIST_M4 = {
    "arxiv": ["chatGPT", "cohere", "davinci", "flant5"],
    "peerread": ["chatgpt", "cohere", "davinci"],
    "reddit": ["chatGPT", "cohere", "davinci", "flant5"],
    "wikihow": ["chatGPT", "cohere", "davinci"],
    "wikipedia": ["chatgpt", "cohere", "davinci"],
}
OOD_GEN_M4 = {  # generators never seen in training
    "arxiv": ["bloomz", "dolly"],
    "peerread": ["bloomz", "dolly", "llama"],
    "reddit": ["bloomz", "dolly"],
    "wikihow": ["bloomz", "dolly2"],
    "wikipedia": ["bloomz", "dolly"],
}

PREFIX_RE = re.compile(r"^\s*(?:title|abstract|answer|review|summary)\s*:\s*", re.I)


def clean(t: str) -> str:
    t = PREFIX_RE.sub("", t or "")
    return normalize_for_model(t)


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def split_of_group(g: str) -> str:
    x = int(h("split:" + g)[:8], 16) / 0xFFFFFFFF
    return "train" if x < 0.70 else ("val" if x < 0.85 else "test")


records: list[dict] = []
seen_text: set[str] = set()


def add(text, label, domain, generator, group, source, role=None):
    text = clean(text)
    if word_count(text) < MIN_WORDS:
        return
    key = h(text[:2000])
    if key in seen_text:
        return
    seen_text.add(key)
    records.append(dict(text=text, label=label, domain=domain, generator=generator,
                        group=group, source=source, role=role))


# ---------------- M4 ----------------
def load_m4(domain, gen, role=None, human=True):
    fname = M4 / f"{domain}_{gen}.jsonl"
    rows = []
    for l in open(fname, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            continue
    rng.shuffle(rows)
    for r in rows[:CAP_PER_FILE]:
        sid = str(r.get("source_ID") or r.get("question_id") or r.get("prompt", "")[:200])
        group = f"m4:{domain}:{sid}"
        if human:
            ht = r.get("human_text")
            if isinstance(ht, list):
                ht = ht[0] if ht else ""
            add(ht, 0, domain, "human", group, "M4", role)
        mt = r.get("machine_text")
        if isinstance(mt, list):
            mt = mt[0] if mt else ""
        add(mt, 1, domain, f"{gen}".lower(), group, "M4", role)


for d, gens in IN_DIST_M4.items():
    for g in gens:
        load_m4(d, g)
for d, gens in OOD_GEN_M4.items():
    for g in gens:
        load_m4(d, g, role="ood_generator", human=False)

# ---------------- Ghostbuster ----------------
GB_TRAIN_GENS = ["gpt", "claude", "gpt_prompt1", "gpt_writing"]
GB_OOD_GENS = ["gpt_prompt2", "gpt_semantic"]  # different prompting strategies, held out


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")


def gb_domain(domain, role_override=None):
    base = GB / domain
    if domain == "essay":
        for f in sorted((base / "human").glob("*.txt")):
            add(read(f), 0, "essay", "human", f"gb:essay:{f.stem}", "Ghostbuster", role_override)
        for g in GB_TRAIN_GENS + GB_OOD_GENS:
            role = role_override or ("ood_generator" if g in GB_OOD_GENS else None)
            for f in sorted((base / g).glob("*.txt")):
                add(read(f), 1, "essay", g, f"gb:essay:{f.stem}", "Ghostbuster", role)
    else:
        def files(d):  # skip token-logprob dumps stored next to the texts
            return sorted(f for f in d.rglob("*.txt") if "logprob" not in str(f.relative_to(d)).lower())

        def gid(d, f):
            rel = f.relative_to(d)
            return f"gb:{domain}:{rel.parent.as_posix()}:{f.stem}"
        for f in files(base / "human"):
            add(read(f), 0, domain, "human", gid(base / "human", f), "Ghostbuster", role_override)
        for g in GB_TRAIN_GENS + GB_OOD_GENS:
            role = role_override or ("ood_generator" if g in GB_OOD_GENS else None)
            for f in files(base / g):
                add(read(f), 1, domain, g, gid(base / g, f), "Ghostbuster", role)


gb_domain("essay")
gb_domain("reuter")
gb_domain("wp", role_override="ood_domain")  # creative writing never seen in training

# human-only corpora: academic (BAWE) and learner English (ETS, PELIC, Lang-8)
for name in ["bawe", "ets", "pelic", "lang8"]:
    files = sorted((GB / "other" / name).glob("*.txt"))
    rng.shuffle(files)
    for f in files[:2000]:
        add(read(f), 0, name, "human", f"gb:{name}:{f.stem}", "Ghostbuster")

# held-out evaluation-only sets
for f in sorted((GB / "other" / "toefl91").glob("*.txt")):
    add(read(f), 0, "toefl", "human", f"gb:toefl:{f.stem}", "Ghostbuster", "heldout_nonnative")
for f in sorted((GB / "other" / "undetectable").glob("*.txt")):
    add(read(f), 1, "humanized", "undetectable.ai", f"gb:undetectable:{f.stem}", "Ghostbuster", "heldout_humanized")
for lab in ["gpt", "human"]:
    for f in sorted((GB / "other" / "gptzero" / lab).glob("*.txt")):
        add(read(f), 1 if lab == "gpt" else 0, "gptzero_set", "gpt" if lab == "gpt" else "human",
            f"gb:gptzero:{lab}:{f.stem}", "Ghostbuster", "heldout_gptzero")

# Liang et al.
LI_SETS = {
    "Human_Data/TOEFL_real_91": (0, "toefl", "heldout_nonnative"),
    "Human_Data/CollegeEssay_real_70": (0, "college_essay", "heldout_liang"),
    "Human_Data/CS224N_real_145": (0, "cs224n_abstract", "heldout_liang"),
    "Human_Data/HewlettStudentEssay_real_88": (0, "student_essay_us", "heldout_liang"),
    "Human_Data/TOEFL_gpt4polished_91": (1, "toefl_ai_polished", "heldout_ai_polished"),
    "Human_Data/HewlettStudentEssay_GPTsimplify_88": (1, "student_ai_simplified", "heldout_ai_polished"),
    "GPT_Data/CollegeEssay_gpt3_31": (1, "college_essay", "heldout_liang"),
    "GPT_Data/CS224N_gpt3_145": (1, "cs224n_abstract", "heldout_liang"),
    "GPT_Data/CollegeEssay_gpt3PromptEng_31": (1, "college_essay_selfedit", "heldout_ai_selfedit"),
    "GPT_Data/CS224N_gpt3PromptEng_145": (1, "cs224n_selfedit", "heldout_ai_selfedit"),
}
for sub, (lab, dom, role) in LI_SETS.items():
    d = LI / sub
    js = [d / "data.json"] if (d / "data.json").exists() else []
    if not js:
        print("WARN missing", d)
        continue
    data = json.load(open(js[0], encoding="utf-8"))
    for i, item in enumerate(data):
        txt = item.get("document") or item.get("text") or ""
        add(txt, lab, dom, "human" if lab == 0 else "gpt-3.5/4", f"li:{sub}:{i}", "Liang2023", role)

print("records", len(records))

# ---------------- split assignment ----------------
for r in records:
    if r["role"] is None:
        r["split"] = split_of_group(r["group"])
    else:
        r["split"] = r["role"]

# perturbation seeds -> force their groups to test
pert_seeds = {}
for idx_dir in sorted((GB / "perturb" / "word_adj").glob("*")):
    pass
seed_texts = []
for f in sorted((GB / "perturb" / "sent_paraph" / "0").glob("*.txt")):
    seed_texts.append((f.stem, clean(read(f))[:300]))
prefix_index = defaultdict(list)
for i, r in enumerate(records):
    prefix_index[r["text"][:120]].append(i)
forced = 0
for stem, st in seed_texts:
    for i in prefix_index.get(st[:120], []):
        g = records[i]["group"]
        for r in records:
            if r["group"] == g and r["split"] in ("train", "val"):
                r["split"] = "test"
                forced += 1
print("forced-to-test because of perturbation seeds:", forced)

# near-duplicate removal across splits
def shingles(t):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}


lsh = MinHashLSH(threshold=0.7, num_perm=64)
mhs = []
for i, r in enumerate(records):
    m = MinHash(num_perm=64, seed=1)
    for s in shingles(r["text"][:3000]):
        m.update(s.encode())
    mhs.append(m)
    lsh.insert(str(i), m)
priority = {"test": 0, "val": 1, "train": 2}
moved = dropped = 0
drop = set()
for i, r in enumerate(records):
    cands = [int(c) for c in lsh.query(mhs[i]) if int(c) != i]
    if not cands:
        continue
    for j in cands:
        a, b = records[i], records[j]
        if a["split"] == b["split"]:
            if a["label"] == b["label"] and i < j:
                drop.add(j)  # within-split duplicate
            continue
        # cross-split near duplicate: if one is an eval-only set, drop the training copy
        sa, sb = a["split"], b["split"]
        if sa in priority and sb in priority:
            loser = j if priority[sa] < priority[sb] else i
            drop.add(loser)
        else:
            # one side is a held-out set: remove the in-distribution copy
            loser = i if sa in priority else j
            drop.add(loser)
for k in drop:
    dropped += 1
records = [r for i, r in enumerate(records) if i not in drop]
print("near-duplicates dropped:", dropped)

stats = defaultdict(lambda: [0, 0])
for r in records:
    stats[r["split"]][r["label"]] += 1
for k, v in sorted(stats.items()):
    print(f"{k:22s} human={v[0]:6d} ai={v[1]:6d}")

with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as fo:
    for r in records:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")

# perturbation set (Ghostbuster robustness benchmark): level 0..10 of 10 perturbation types
labels = [int(x) for x in read(GB / "perturb" / "labels.txt").split()]
with open(OUT / "perturb.jsonl", "w", encoding="utf-8") as fo:
    for ptype in sorted(p.name for p in (GB / "perturb").iterdir() if p.is_dir()):
        for lvl_dir in (GB / "perturb" / ptype).iterdir():
            for f in lvl_dir.glob("*.txt"):
                idx = int(f.stem)
                if idx >= len(labels):
                    continue
                fo.write(json.dumps(dict(text=clean(read(f)), label=labels[idx], ptype=ptype,
                                         level=int(lvl_dir.name), idx=idx)) + "\n")
print("done")
