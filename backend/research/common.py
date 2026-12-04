import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.detection.text_utils import sentences, word_count  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


def load_corpus():
    return [json.loads(l) for l in open(DATA / "corpus.jsonl", encoding="utf-8")]


def truncate_words(text, max_words=600):
    out, n = [], 0
    for s in sentences(text):
        w = word_count(s.text)
        if n + w > max_words and out:
            break
        out.append(s.text)
        n += w
    return " ".join(out)


def sample_spans(rec, rng: random.Random, kinds=("doc", "para", "short")):
    text = rec["text"]
    sents = [s.text for s in sentences(text)]
    out = []
    if "doc" in kinds:
        out.append(("doc", truncate_words(text)))
    if "para" in kinds and len(sents) > 3:
        target = rng.randint(60, 180)
        i = rng.randrange(0, len(sents))
        buf, n = [], 0
        while i < len(sents) and n < target:
            buf.append(sents[i]); n += word_count(sents[i]); i += 1
        if n >= 40:
            out.append(("para", " ".join(buf)))
    if "short" in kinds and len(sents) >= 2:
        k = rng.choice([2, 3])
        i = rng.randrange(0, max(1, len(sents) - k + 1))
        t = " ".join(sents[i:i + k])
        if word_count(t) >= 15:
            out.append(("short", t))
    return out


def length_bucket(nwords):
    if nwords < 40:
        return "lt40"
    if nwords < 100:
        return "40-100"
    if nwords < 250:
        return "100-250"
    return "250+"
