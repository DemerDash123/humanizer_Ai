"""Encrypted-at-rest file storage. Every blob is Fernet-encrypted (AES-128-CBC + HMAC)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from cryptography.fernet import Fernet

from .config import settings, storage_key

_f = None


def _fernet():
    global _f
    if _f is None:
        _f = Fernet(storage_key().encode())
    return _f


def root() -> Path:
    p = settings.data_dir / "storage"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe(user_id: str, doc_id: str) -> Path:
    for s in (user_id, doc_id):
        if not s.isalnum():
            raise ValueError("invalid id")
    return root() / user_id / doc_id


def put(user_id: str, doc_id: str, name: str, data: bytes):
    if not name.replace("_", "").replace(".", "").replace("-", "").isalnum():
        raise ValueError("invalid name")
    d = _safe(user_id, doc_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(_fernet().encrypt(data))


def get(user_id: str, doc_id: str, name: str) -> bytes | None:
    p = _safe(user_id, doc_id) / name
    if not p.exists():
        return None
    return _fernet().decrypt(p.read_bytes())


def put_json(user_id, doc_id, name, obj):
    put(user_id, doc_id, name, json.dumps(obj).encode())


def get_json(user_id, doc_id, name):
    b = get(user_id, doc_id, name)
    return json.loads(b) if b is not None else None


def delete(user_id: str, doc_id: str, name: str | None = None):
    d = _safe(user_id, doc_id)
    if name is None:
        shutil.rmtree(d, ignore_errors=True)
    else:
        (d / name).unlink(missing_ok=True)


def delete_user(user_id: str):
    if not user_id.isalnum():
        raise ValueError("invalid id")
    shutil.rmtree(root() / user_id, ignore_errors=True)
