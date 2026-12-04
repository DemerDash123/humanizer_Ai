from app.detection.text_utils import normalize_for_model, paragraphs, sentences, unwrap_hard_breaks


def test_sentence_offsets_roundtrip():
    t = "Dr. Smith arrived at 3.5 p.m. today. He said: \"It works!\" Did it? Yes, e.g. in Fig. 2 it does."
    ss = sentences(t)
    assert [s.text for s in ss] == [t[s.start:s.end] for s in ss]
    assert len(ss) == 4
    assert ss[0].text.startswith("Dr. Smith")


def test_paragraph_spans():
    t = "First para line.\n\nSecond para\ncontinues.\n\n\nThird."
    ps = paragraphs(t)
    assert [p.text for p in ps] == ["First para line.", "Second para\ncontinues.", "Third."]
    for p in ps:
        assert t[p.start:p.end] == p.text


def test_unwrap_and_dehyphenate():
    assert unwrap_hard_breaks("An exam-\nple of wrapped\ntext.\n\nNext.") == "An example of wrapped text.\n\nNext."


def test_normalize_quotes():
    assert normalize_for_model("“Hi” it’s") == '"Hi" it\'s'
