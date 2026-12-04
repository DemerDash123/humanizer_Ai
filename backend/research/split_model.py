"""Split the neural detector's model.onnx into parts small enough for GitHub (100 MB per-file limit).

    python research/split_model.py [artifacts/transformer dir] [--mb 45]

Writes model.onnx.part00, .part01, ... next to model.onnx and records the whole file's SHA-256 in
detector.json. TextLens loads the parts directly (joined in memory, checked against the SHA-256), and
installer/build_installer.sh joins them into one model.onnx. model.onnx itself is git-ignored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "app" / "detection" / "artifacts" / "transformer"


def split(d: Path, mb: int = 45, size_bytes: int | None = None) -> list[Path]:
    data = (d / "model.onnx").read_bytes()
    for old in d.glob("model.onnx.part[0-9]*"):
        old.unlink()
    size = size_bytes or mb * 1024 * 1024
    parts = []
    for i in range(0, len(data), size):
        p = d / f"model.onnx.part{i // size:02d}"
        p.write_bytes(data[i:i + size])
        parts.append(p)
    cfg_path = d / "detector.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["sha256"] = hashlib.sha256(data).hexdigest()
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return parts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default=str(DEFAULT))
    ap.add_argument("--mb", type=int, default=45)
    a = ap.parse_args()
    for p in split(Path(a.dir), a.mb):
        print(p.name, p.stat().st_size)
