"""Measure Humanizer quality per model, through TextLens's own rewrite pipeline.

  items  (run with a Python that has `datasets`)   pick the fixed paragraph set
  gen    (run with the TextLens environment)  rewrite a fixed set of paragraphs with each model
  score  (run with a Python that has sentence-transformers)  meaning similarity + blind LLM judge
  cpu    time a few rewrites with Ollama forced onto the CPU (closer to a PC without a graphics card)

Paragraph set: 40 paragraphs of 70-220 words from the TextLens test split and held-out sets:
human (news, Wikipedia, arXiv, essays), AI from 2023 models, AI from 2026 models, and non-native essays.
Metrics per model:
  facts_kept        share of rewrites where every protected item (numbers, citations, acronyms, names given
                    as keep-terms) survived and no new numbers/citations appeared (TextLens verify())
  meaning_cos       cosine similarity of sentence embeddings, original vs rewrite (all-mpnet-base-v2)
  judge_meaning / judge_clarity / judge_grammar   1-5 ratings from a larger model that is not a candidate,
                    shown original and rewrite without the model name
  added_facts       share of rewrites where the judge saw a claim that was not in the original
  changed_words     1 - word-level similarity (how much was rewritten)
  cpu_tok_s         generation speed with Ollama on 2 CPU threads, no GPU
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

JUDGE_PROMPT = """You are grading an automatic copy-edit. Compare the ORIGINAL paragraph with the REVISION.
Score each from 1 (very poor) to 5 (excellent):
- meaning: does the revision keep every idea, fact, number and name of the original, adding nothing?
- clarity: is the revision clear, natural and easy to read (judge the revision on its own)?
- grammar: is the revision free of grammar, spelling and punctuation errors?
Also answer added_claim: true if the revision states any fact or claim that is not in the original.
Answer with JSON only, like {"meaning": 4, "clarity": 5, "grammar": 5, "added_claim": false}

ORIGINAL:
<<<A>>>

REVISION:
<<<B>>>"""


def pick_paragraphs(n_per=10, seed=3):
    from common import load_corpus
    from app.detection.text_utils import word_count
    rng = random.Random(seed)
    corpus = load_corpus()
    groups = {"human": [], "ai_2023": [], "nonnative": []}
    for r in corpus:
        paras = [p.strip() for p in re.split(r"\n\s*\n", r["text"]) if 70 <= word_count(p) <= 220]
        if not paras:
            continue
        p = paras[0]
        if r["split"] == "test" and r["label"] == 0 and r["domain"] in ("reuter", "wikipedia", "arxiv", "essay"):
            groups["human"].append((p, r["domain"]))
        elif r["split"] == "test" and r["label"] == 1 and r["domain"] in ("reuter", "wikipedia", "arxiv", "essay"):
            groups["ai_2023"].append((p, r["domain"]))
        elif r["split"] in ("heldout_nonnative",) or r["domain"] in ("ets", "pelic"):
            groups["nonnative"].append((p, r["domain"]))
    items = []
    for g, lst in groups.items():
        rng.shuffle(lst)
        items += [dict(group=g, domain=d, text=t) for t, d in lst[:n_per]]
    try:
        from datasets import load_dataset
        ds = load_dataset("mild-rgb/eli5-human-vs-ai", split="test")
        rows = [x for x in ds if x["label"] == "ai" and x["text"]]
        rng.shuffle(rows)
        k = 0
        for x in rows:
            ps = [p.strip() for p in re.split(r"\n\s*\n", x["text"]) if 70 <= word_count(p) <= 220]
            if ps:
                items.append(dict(group="ai_2026", domain=x["model"], text=ps[0])); k += 1
            if k >= n_per:
                break
    except Exception as e:  # noqa: BLE001
        print("WARN no 2026 set:", repr(e))
    return items


def gen(models: list[str], out: Path, engine_provider: str = "ollama"):
    from app.config import settings
    from app.humanizer import providers
    from app.humanizer.engine import change_stats, rewrite_paragraphs
    items = json.loads((out / "humanizer_items.json").read_text())   # made by the "items" step
    plan = [("natural", "medium")] * len(items)
    for i in range(0, len(items), 4):          # every 4th paragraph also gets an academic/light edit
        plan.append(("academic", "light"))
    jobs = [(i % len(items), st, it) for i, (st, it) in enumerate(plan)]
    res_path = out / "humanizer_gen.jsonl"
    done = set()
    if res_path.exists():          # keep finished rewrites; failed ones are retried
        kept = [r for r in map(json.loads, open(res_path)) if not r["error"]]
        res_path.write_text("".join(json.dumps(r) + "\n" for r in kept))
        done = {(r["model"], r["item"], r["style"], r["intensity"]) for r in kept}
    for m in models:
        settings.humanizer_provider = engine_provider
        settings.humanizer_model = m
        providers.reset_providers()
        ok, why = providers.get_provider().health()
        if not ok:
            print(f"SKIP {m}: {why}", flush=True)
            continue
        for idx, st, it in jobs:
            if (m, idx, st, it) in done:
                continue
            src = items[idx]["text"]
            t = time.time()
            res = rewrite_paragraphs([src], st, it)
            dt = time.time() - t
            if engine_provider == "groq":
                time.sleep(6)          # stay inside the free tier's tokens-per-minute limit
            rev = res.paragraphs[0]
            chk = res.checks[0] if res.checks else dict(ok=False, issues=res.errors, missing=[])
            row = dict(model=m, item=idx, group=items[idx]["group"], style=st, intensity=it, seconds=round(dt, 2),
                       error=res.errors[0] if res.errors else None, ok=bool(chk.get("ok")),
                       missing=len(chk.get("missing", [])), retried=bool(chk.get("retried")),
                       changed=round(1 - change_stats(src, rev)["similarity"], 3), original=src, revised=rev)
            with open(res_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        print("generated", m, flush=True)


def score(out: Path, judge: str, ollama="http://localhost:11434"):
    import httpx
    import numpy as np
    from sentence_transformers import SentenceTransformer
    rows = [json.loads(l) for l in open(out / "humanizer_gen.jsonl")]
    emb = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    a = emb.encode([r["original"] for r in rows], normalize_embeddings=True, batch_size=32)
    b = emb.encode([r["revised"] for r in rows], normalize_embeddings=True, batch_size=32)
    for r, x, y in zip(rows, a, b):
        r["meaning_cos"] = float(np.dot(x, y))
    jpath = out / "humanizer_judge.jsonl"
    cache = {}
    if jpath.exists():
        for l in open(jpath):
            j = json.loads(l)
            cache[(j["model"], j["item"], j["style"])] = j
    for r in rows:
        key = (r["model"], r["item"], r["style"])
        if key in cache or r["error"]:
            continue
        prompt = JUDGE_PROMPT.replace("<<<A>>>", r["original"]).replace("<<<B>>>", r["revised"])
        verdict = None
        for _ in range(2):
            resp = httpx.post(f"{ollama}/api/chat", json=dict(
                model=judge, stream=False, format="json", think=False,
                messages=[{"role": "user", "content": prompt}], options=dict(temperature=0, num_ctx=4096)), timeout=300)
            try:
                verdict = json.loads(resp.json()["message"]["content"])
                break
            except Exception:  # noqa: BLE001
                continue
        j = dict(model=r["model"], item=r["item"], style=r["style"], **(verdict or {}))
        cache[key] = j
        with open(jpath, "a") as f:
            f.write(json.dumps(j) + "\n")
    # ---- summary ----
    summ = {}
    for m in sorted({r["model"] for r in rows}):
        R = [r for r in rows if r["model"] == m]
        ok = [r for r in R if not r["error"]]
        J = [cache.get((r["model"], r["item"], r["style"]), {}) for r in ok]

        def avg(k):
            v = [float(j[k]) for j in J if isinstance(j.get(k), (int, float))]
            return round(sum(v) / len(v), 2) if v else None
        summ[m] = dict(
            n=len(R), errors=len(R) - len(ok),
            facts_kept=round(sum(r["ok"] for r in ok) / max(1, len(ok)), 3),
            meaning_cos=round(sum(r["meaning_cos"] for r in ok) / max(1, len(ok)), 3),
            judge_meaning=avg("meaning"), judge_clarity=avg("clarity"), judge_grammar=avg("grammar"),
            added_facts=round(sum(1 for j in J if j.get("added_claim") is True) / max(1, len(J)), 3),
            changed_words_medium=round(sum(r["changed"] for r in ok if r["intensity"] == "medium") /
                                       max(1, sum(1 for r in ok if r["intensity"] == "medium")), 3),
            changed_words_light=round(sum(r["changed"] for r in ok if r["intensity"] == "light") /
                                      max(1, sum(1 for r in ok if r["intensity"] == "light")), 3),
            by_group={g: round(sum(r["meaning_cos"] for r in ok if r["group"] == g) /
                               max(1, sum(1 for r in ok if r["group"] == g)), 3)
                      for g in sorted({r["group"] for r in ok})},
        )
    (out / "humanizer_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def cpu(models: list[str], out: Path, ollama="http://localhost:11434", n=3, threads=2):
    """Generation speed with the model forced onto the CPU (num_gpu=0)."""
    import httpx
    items = json.loads((out / "humanizer_items.json").read_text())[:n]
    sp = {}
    for m in models:
        toks, secs = 0, 0.0
        for it in items:
            r = httpx.post(f"{ollama}/api/chat", json=dict(
                model=m, stream=False, think=False,
                messages=[{"role": "system", "content": "Rewrite the user's paragraph to read clearly. Output only the paragraph."},
                          {"role": "user", "content": it["text"]}],
                options=dict(num_gpu=0, num_thread=threads, temperature=0.4, num_ctx=4096)), timeout=900).json()
            toks += r.get("eval_count", 0)
            secs += r.get("eval_duration", 0) / 1e9
        ram = None
        try:      # memory the loaded model takes (weights + 4K context), as Ollama reports it
            ps = httpx.get(f"{ollama}/api/ps", timeout=10).json().get("models", [])
            ram = next((round(x["size"] / 1e9, 2) for x in ps if x.get("name") in (m, f"{m}:latest")), None)
        except Exception:  # noqa: BLE001
            pass
        sp[m] = dict(cpu_tok_s=round(toks / max(secs, 1e-9), 2), threads=threads, ram_gb=ram)
        try:      # unload before the next model, so only one sits in memory
            httpx.post(f"{ollama}/api/generate", json=dict(model=m, keep_alive=0), timeout=60)
        except Exception:  # noqa: BLE001
            pass
        print(m, sp[m], flush=True)
    (out / "humanizer_cpu.json").write_text(json.dumps(sp, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "gen", "score", "cpu"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--judge", default="gemma4:12b-it-qat")
    ap.add_argument("--provider", default="ollama")
    a = ap.parse_args()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    ms = [m for m in a.models.split(",") if m]
    if a.cmd == "items":   # needs the `datasets` package (system Python on Colab)
        (o / "humanizer_items.json").write_text(json.dumps(pick_paragraphs(), indent=1))
        print("items:", len(json.loads((o / "humanizer_items.json").read_text())))
    elif a.cmd == "gen":
        gen(ms, o, a.provider)
    elif a.cmd == "score":
        score(o, a.judge)
    else:
        cpu(ms, o)
