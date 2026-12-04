import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pytest

TMP = tempfile.mkdtemp(prefix="textlens-test-")
os.environ["TEXTLENS_DATA_DIR"] = TMP
os.environ["TEXTLENS_ENV"] = "test"
os.environ["TEXTLENS_HUMANIZER_PROVIDER"] = "disabled"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FILES = Path(__file__).parent / "fixtures" / "files"


@pytest.fixture(scope="session")
def app():
    from app.main import app as fastapi_app
    return fastapi_app


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient
    from app.security import limiter
    limiter.reset()
    with TestClient(app) as c:
        yield c


def _register(c, email):
    r = c.post("/api/auth/register", json={"email": email, "password": "correct horse battery", "name": "T"})
    assert r.status_code == 200, r.text
    c.headers["X-CSRF-Token"] = r.json()["csrf"]
    return r.json()


_n = [0]


@pytest.fixture()
def user(client):
    _n[0] += 1
    return _register(client, f"user{_n[0]}_{time.time_ns()}@example.com")


def upload(c, name, data=None):
    data = data if data is not None else (FILES / name).read_bytes()
    r = c.post("/api/documents", files=[("files", (name, data, "application/octet-stream"))])
    assert r.status_code == 200, r.text
    return r.json()["results"][0]


def wait_analysis(c, aid, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        resp = c.get(f"/api/analyses/{aid}")
        r = resp.json()
        assert "status" in r, (resp.status_code, r, aid)
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.3)
    raise TimeoutError


def wait_revision(c, rid, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        resp = c.get(f"/api/revisions/{rid}")
        r = resp.json()
        assert "status" in r, (resp.status_code, r, rid)
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.2)
    raise TimeoutError


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(TMP, ignore_errors=True)
