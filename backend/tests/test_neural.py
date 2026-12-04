"""Neural (ONNX) detector plumbing, tested with a tiny hand-built ONNX model and tokenizer."""
import copy
import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from onnx import TensorProto, helper  # noqa: E402

from app.detection import transformer as tfm  # noqa: E402
from app.detection.engine import Block, analyze_blocks, get_model  # noqa: E402

WORDS = ["the", "a", "of", "and", "to", "in", "is", "delve", "tapestry", "pivotal", "seamless", "moreover",
         "guitar", "practice", "lol", "honestly", "week", "fingers", "chord", "song"]
AI_WORDS = {"delve", "tapestry", "pivotal", "seamless", "moreover"}


def _tiny_model(d):
    """ai_logit = 4 * (share of tokens whose id >= 7, i.e. 'AI words') - 1."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"[UNK]": 0, **{w: i + 1 for i, w in enumerate(WORDS)}}
    ids_ai = sorted(vocab[w] for w in AI_WORDS)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(d / "tokenizer.json"))
    lo, hi = ids_ai[0], ids_ai[-1]
    nodes = [
        helper.make_node("Constant", [], ["lo"], value=helper.make_tensor("lo", TensorProto.INT64, [], [lo])),
        helper.make_node("Constant", [], ["hi"], value=helper.make_tensor("hi", TensorProto.INT64, [], [hi])),
        helper.make_node("GreaterOrEqual", ["input_ids", "lo"], ["ge"]),
        helper.make_node("LessOrEqual", ["input_ids", "hi"], ["le"]),
        helper.make_node("And", ["ge", "le"], ["isai"]),
        helper.make_node("Cast", ["isai"], ["isai_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["attention_mask"], ["m_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["isai_f", "m_f"], ["hit"]),
        helper.make_node("ReduceSum", ["hit", "ax"], ["nhit"], keepdims=0),
        helper.make_node("ReduceSum", ["m_f", "ax"], ["ntok"], keepdims=0),
        helper.make_node("Div", ["nhit", "ntok"], ["share"]),
        helper.make_node("Mul", ["share", "four"], ["s4"]),
        helper.make_node("Sub", ["s4", "one"], ["ai_logit"]),
    ]
    inits = [helper.make_tensor("ax", TensorProto.INT64, [1], [1]),
             helper.make_tensor("four", TensorProto.FLOAT, [], [4.0]),
             helper.make_tensor("one", TensorProto.FLOAT, [], [1.0])]
    g = helper.make_graph(nodes, "tiny",
                          [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "t"]),
                           helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "t"])],
                          [helper.make_tensor_value_info("ai_logit", TensorProto.FLOAT, ["b"])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(d / "model.onnx"))
    (d / "detector.json").write_text(json.dumps(dict(name="tiny-test", source="test", max_len=64, output="ai_logit")))


@pytest.fixture()
def tiny_dir(tmp_path):
    _tiny_model(tmp_path)
    return tmp_path


def test_logits_cache_and_long_texts(tiny_dir):
    det = tfm.TransformerDetector(tiny_dir, threads=1)
    a = "moreover the tapestry is pivotal and seamless"
    b = "honestly lol the guitar practice week"
    lg = det.logits([a, b, a])
    assert lg[0] > 0 > lg[1]
    assert lg[0] == pytest.approx(lg[2])
    assert det.logits([a])[0] == pytest.approx(lg[0])          # cached
    long = " ".join(["guitar practice"] * 400 + ["delve tapestry"] * 400)   # 1600 words -> pieces
    v = det.logits([long])[0]
    assert np.isfinite(v) and -1.0 <= v <= 3.0


@pytest.fixture()
def neural_model(tiny_dir, monkeypatch):
    """The shipped classic model, extended with a stacker that uses the tiny neural component."""
    from sklearn.linear_model import LogisticRegression
    base = get_model()
    m = copy.copy(base)
    m.meta = copy.deepcopy(base.meta)
    det = tfm.TransformerDetector(tiny_dir, threads=1)
    texts = ["moreover the tapestry is pivotal and seamless " * 6, "honestly lol the guitar practice week " * 6] * 10
    comp = m.component_scores(texts)
    comp["tf"] = det.logits(texts)
    use = tuple(base.meta["stack_use"]) + ("tf",)
    Z = m.stack_features(comp, use)
    y = np.array([1, 0] * 10)
    m.stacker_classic = base.stacker
    m.meta["classic"] = dict(stack_use=list(base.meta["stack_use"]), thresholds=base.meta["thresholds"])
    m.meta["stack_use"] = list(use)
    m.stacker = LogisticRegression(max_iter=2000).fit(Z, y)
    monkeypatch.setattr(tfm, "TF_DIR", tiny_dir)
    tfm.reset_for_tests(det, tried=True)
    yield m
    tfm.reset_for_tests(None, tried=False)


def test_neural_stack_used_when_available(neural_model):
    m = neural_model
    assert m.neural_active()
    p, comp = m.predict_proba(["moreover the tapestry is pivotal and seamless " * 8])
    assert "tf" in comp and 0.0 <= p[0] <= 1.0
    assert m.active_meta() is m.meta


def test_falls_back_to_classic_when_neural_missing(neural_model):
    m = neural_model
    tfm.reset_for_tests(None, tried=True)          # model files missing / failed to load
    assert not m.neural_active()
    text = "honestly lol the guitar practice week " * 8
    p, comp = m.predict_proba([text])
    assert "tf" not in comp
    p_classic = m.stacker_classic.predict_proba(m.stack_features(comp, tuple(m.meta["classic"]["stack_use"])))[:, 1]
    assert p[0] == pytest.approx(p_classic[0])
    assert m.active_meta() is m.meta["classic"]


def test_engine_runs_with_neural_component(neural_model, monkeypatch):
    import app.detection.engine as eng
    monkeypatch.setattr(eng, "get_model", lambda: neural_model)
    para = ("Social media has fundamentally changed the way young people communicate and form relationships. "
            "While platforms offer opportunities for connection, they also introduce challenges that deserve careful "
            "consideration from parents, teachers and the young people themselves. ")
    r = analyze_blocks([Block(id=f"b{i}", text=para) for i in range(4)], explain=False)
    assert r["verdict"] in {"likely_ai", "likely_human", "mixed", "uncertain"}
    assert r["counts"]["sentences"] > 0


def test_switched_off_by_setting(tiny_dir, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(tfm, "TF_DIR", tiny_dir)
    monkeypatch.setattr(settings, "neural_detector", False)
    tfm.reset_for_tests(None, tried=False)
    assert tfm.get_detector() is None
    assert tfm.status()["active"] is False
    tfm.reset_for_tests(None, tried=False)


def test_loads_model_from_parts(tiny_dir):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
    from split_model import split
    a = "moreover the tapestry is pivotal and seamless"
    want = tfm.TransformerDetector(tiny_dir, threads=1).logits([a])[0]
    parts = split(tiny_dir, size_bytes=300)
    (tiny_dir / "model.onnx").unlink()
    assert len(parts) >= 2 and tfm.model_parts(tiny_dir) == parts
    assert json.loads((tiny_dir / "detector.json").read_text())["sha256"]
    assert tfm.TransformerDetector(tiny_dir, threads=1).logits([a])[0] == pytest.approx(want)


def test_damaged_parts_fall_back_to_classic(tiny_dir, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
    from split_model import split
    split(tiny_dir, size_bytes=300)
    (tiny_dir / "model.onnx").unlink()
    p = tfm.model_parts(tiny_dir)[-1]
    p.write_bytes(p.read_bytes()[:-8])                 # truncated download / missing bytes
    monkeypatch.setattr(tfm, "TF_DIR", tiny_dir)
    tfm.reset_for_tests(None, tried=False)
    assert tfm.get_detector() is None
    assert tfm.status() == dict(active=False, reason="could not load (ValueError)")
    tfm.reset_for_tests(None, tried=False)
