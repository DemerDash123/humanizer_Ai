import json
from pathlib import Path

from app.detection.engine import Block, analyze_blocks
from app.services.extraction import blocks_from_plain

S = json.load(open(Path(__file__).parent / "fixtures" / "samples.json"))["samples"]


def blocks(text):
    return [Block(id=b.id, text=b.text, kind=b.kind) for b in blocks_from_plain(text)]


def test_human_essay_not_flagged():
    r = analyze_blocks(blocks(S[0]["human"]))
    assert r["verdict"] in ("likely_human", "uncertain")
    assert r["ai_fraction"] < 15


def test_ai_essay_flagged():
    r = analyze_blocks(blocks(S[0]["ai"]))
    assert r["verdict"] in ("likely_ai", "mixed")
    assert r["ai_fraction"] > 50


def test_mixed_document_localisation():
    h = S[1]["human"].split("\n\n")
    a = S[1]["ai"].split("\n\n")
    text = "\n\n".join(h[:2] + a[:3] + h[2:4])
    bl = blocks(text)
    r = analyze_blocks(bl)
    ai_ids = {b.id for b in bl if any(b.text == p.strip() for p in a[:3])}
    flagged_words = sum(s["words"] for s in r["sentences"] if s["label"] == "ai" and s["block_id"] in ai_ids)
    false_words = sum(s["words"] for s in r["sentences"] if s["label"] == "ai" and s["block_id"] not in ai_ids)
    assert flagged_words > false_words


def test_short_text_is_insufficient():
    r = analyze_blocks(blocks("This is a short note about lunch tomorrow."))
    assert r["verdict"] == "insufficient_text"


def test_non_english_unsupported():
    t = ("Der schnelle braune Fuchs springt über den faulen Hund. " * 20)
    r = analyze_blocks(blocks(t))
    assert r["verdict"] == "unsupported_language"


def test_offsets_match_block_text():
    bl = blocks(S[2]["ai"])
    r = analyze_blocks(bl)
    m = {b.id: b.text for b in bl}
    for s in r["sentences"]:
        assert 0 <= s["start"] < s["end"] <= len(m[s["block_id"]])


def test_headings_not_scored():
    bl = [Block("h", "Introduction", "heading")] + blocks(S[0]["human"])
    r = analyze_blocks(bl)
    assert all(s["block_id"] != "h" for s in r["sentences"])


def test_optional_transformer_is_combined_when_available():
    """With a (fake) transformer + combiner installed, unit/document scores change and the result says so;
    without them the classical result is unchanged."""
    import numpy as np
    from app.detection import neural
    from app.detection.engine import Block, analyze_blocks

    text = ("The committee reviewed the proposal in detail and raised several practical concerns about the "
            "timeline, the budget and the staffing plan, which were then discussed at length. ") * 6
    blocks = [Block(id="b0", text=text, kind="paragraph")]
    base = analyze_blocks(blocks, explain=False)
    assert base["detectors"] == ["classical ensemble"]

    class Fake(neural._Base):
        variant = "fake"
        def _logits_batch(self, texts):
            return np.full(len(texts), 6.0)       # very confident "AI"
    thr = {b: dict(high=0.9, low=0.1) for b in ("lt40", "40-100", "100-250", "250+")}
    comb = neural.Combiner(dict(weights={b: [0.0, 0.0, 1.0] for b in thr}, thresholds=thr))
    neural.set_neural(Fake(), comb)
    try:
        r = analyze_blocks(blocks, explain=False)
    finally:
        neural.set_neural(None, None)
    assert "desklib DeBERTa-v3-large" in r["detectors"]
    assert r["paragraphs"][0]["score"] > 0.99 and r["paragraphs"][0]["label"] == "ai"
    assert r["ai_score"] > 99
    assert analyze_blocks(blocks, explain=False)["ai_score"] == base["ai_score"]


def test_split_pieces_covers_all_words():
    from app.detection.neural import split_pieces
    t = " ".join(f"w{i}" for i in range(1000))
    ps = split_pieces(t, 320)
    assert len(ps) == 4 and sum(len(p.split()) for p in ps) == 1000
