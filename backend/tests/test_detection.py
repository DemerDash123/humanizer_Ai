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


def test_cautious_thresholds_are_used_only_when_asked(monkeypatch):
    """TEXTLENS_DETECTOR_CAUTIOUS switches to the stricter stored thresholds; without them nothing changes."""
    from app.config import settings
    from app.detection import engine
    m = engine.get_model()
    normal = engine.thresholds(m, 300)
    strict = {b: dict(t, high=min(0.9999, t["high"] + 0.01)) for b, t in m.active_meta()["thresholds"].items()}
    monkeypatch.setitem(m.meta, "thresholds_cautious", strict)
    assert engine.thresholds(m, 300) == normal                       # off by default
    monkeypatch.setattr(settings, "detector_cautious", True)
    assert engine.thresholds(m, 300)["high"] > normal["high"]
    monkeypatch.setitem(m.meta, "thresholds_cautious", None)
    assert engine.thresholds(m, 300) == normal                       # model without a cautious set
