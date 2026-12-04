"""Choice of the local Ollama rewriting model for the desktop app."""
from app.humanizer.local_models import choose_model, total_ram_gb

ALL = ["qwen3.5:4b", "qwen3.5:2b", "qwen2.5:3b", "phi4-mini:latest", "nomic-embed-text:latest"]


def test_default_on_a_big_pc_is_the_best_model():
    assert choose_model(ALL, "qwen3.5:4b", explicit=False, ram_gb=16) is None          # keep qwen3.5:4b
    assert choose_model(["qwen2.5:3b", "qwen3.5:2b"], "qwen3.5:4b", False, 16) == "qwen3.5:2b"


def test_small_pc_prefers_a_smaller_model():
    assert choose_model(ALL, "qwen3.5:4b", explicit=False, ram_gb=5.9) == "qwen2.5:3b"
    assert choose_model(["qwen3.5:4b"], "qwen3.5:4b", False, 5.9) is None              # the only one installed
    assert choose_model(["qwen3.5:4b", "phi4-mini:latest"], "qwen3.5:4b", False, 5.9) == "phi4-mini:latest"


def test_a_model_the_user_chose_is_kept_if_installed():
    assert choose_model(ALL, "qwen3.5:4b", explicit=True, ram_gb=5.9) is None
    assert choose_model(ALL, "llama3.2:3b", explicit=True, ram_gb=16) == "qwen3.5:4b"  # not installed


def test_tags_embeddings_and_unknown_models():
    assert choose_model(["qwen3.5:4b-q8_0"], "qwen3.5:4b", False, 16) == "qwen3.5:4b-q8_0"
    assert choose_model(["qwen3.5:27b", "qwen3.5:2b"], "qwen3.5:4b", False, 16) == "qwen3.5:2b"
    assert choose_model(["phi4-mini-reasoning:latest", "mistral:7b-instruct"], "qwen3.5:4b", False, 16) == "mistral:7b-instruct"
    assert choose_model(["nomic-embed-text:latest"], "qwen3.5:4b", False, 16) is None
    assert choose_model([], "qwen3.5:4b", False, None) is None


def test_ram_is_readable_here():
    ram = total_ram_gb()
    assert ram is None or 0.5 < ram < 4096
