import json
import io
import re

import docx
import pymupdf as fitz
import pytest

from conftest import FILES, upload, wait_analysis, wait_revision


# ---------------------------------------------------------------- auth & security
def test_requires_login(client):
    assert client.get("/api/documents").status_code == 401


def test_register_login_logout(client):
    r = client.post("/api/auth/register", json={"email": "a@example.com", "password": "short"})
    assert r.status_code == 422
    r = client.post("/api/auth/register", json={"email": "Al@Example.com", "password": "a-long-password", "name": "Al"})
    assert r.status_code == 200
    assert "tl_session" in r.headers["set-cookie"] and "HttpOnly" in r.headers["set-cookie"]
    csrf = r.json()["csrf"]
    assert client.post("/api/auth/register", json={"email": "al@example.com", "password": "a-long-password"}).status_code == 409
    # CSRF required for state-changing requests
    assert client.post("/api/auth/logout").status_code == 403
    assert client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf}).status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/login", json={"email": "al@example.com", "password": "wrong-password"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "al@example.com", "password": "a-long-password"}).status_code == 200


def test_login_rate_limited(client):
    codes = [client.post("/api/auth/login", json={"email": "x@example.com", "password": "nope"}).status_code for _ in range(12)]
    assert 429 in codes


def test_security_headers(client):
    r = client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_users_are_isolated(client, user):
    doc = client.post("/api/documents/text", json={"name": "secret", "text": "Private words " * 30}).json()
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as other:
        r = other.post("/api/auth/register", json={"email": "other@example.com", "password": "another-password"})
        other.headers["X-CSRF-Token"] = r.json()["csrf"]
        assert other.get(f"/api/documents/{doc['id']}").status_code == 404
        assert other.delete(f"/api/documents/{doc['id']}").status_code == 404
        assert other.get(f"/api/documents/{doc['id']}/original").status_code == 404


# ---------------------------------------------------------------- uploads & detection
@pytest.mark.parametrize("name", ["mixed.docx", "mixed.pdf", "mixed.txt"])
def test_upload_analyze_export(client, user, name):
    up = upload(client, name)
    assert up["ok"], up
    doc = up["document"]
    a = client.post(f"/api/documents/{doc['id']}/analyses").json()
    res = wait_analysis(client, a["id"])
    assert res["status"] == "done", res
    r = res["result"]
    assert r["verdict"] in ("mixed", "likely_ai", "uncertain")
    flagged = [s for s in r["sentences"] if s["label"] == "ai"]
    assert flagged, "the AI-written discussion section should be highlighted"
    blocks = {b["id"]: b for b in res["blocks"]}
    for s in flagged:
        assert blocks[s["block_id"]]["text"][s["start"]:s["end"]].strip()

    pdf = client.get(f"/api/analyses/{a['id']}/export?format=pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    d = fitz.open(stream=pdf.content, filetype="pdf")
    annots = [an for p in d for an in p.annots()] if name == "mixed.pdf" else []
    if name == "mixed.pdf":
        assert len(annots) >= 1
        # highlighted text in the annotated PDF matches flagged sentences
        page_text = " ".join(p.get_text() for p in d)
        assert "annotated copy" in page_text
    wd = client.get(f"/api/analyses/{a['id']}/export?format=docx")
    assert wd.status_code == 200
    w = docx.Document(io.BytesIO(wd.content))
    hl = [r for p in w.paragraphs for r in p.runs if r._r.find(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}highlight") is not None]
    assert hl, "annotated Word file should contain yellow highlights"
    full = "\n".join(p.text for p in w.paragraphs)
    # original wording preserved: every original paragraph appears verbatim
    for b in res["blocks"]:
        if b["kind"] == "paragraph" and name != "mixed.pdf":
            assert b["text"] in full
    js = client.get(f"/api/analyses/{a['id']}/export?format=json")
    assert js.status_code == 200 and js.json()["verdict"] == r["verdict"]
    pages = client.get(f"/api/analyses/{a['id']}/pages").json()["pages"]
    assert pages >= 1
    png = client.get(f"/api/analyses/{a['id']}/pages/0")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"


def test_original_never_modified(client, user):
    data = (FILES / "mixed.docx").read_bytes()
    doc = upload(client, "mixed.docx", data)["document"]
    a = client.post(f"/api/documents/{doc['id']}/analyses").json()
    wait_analysis(client, a["id"])
    client.get(f"/api/analyses/{a['id']}/export?format=docx")
    assert client.get(f"/api/documents/{doc['id']}/original").content == data


def test_multiple_upload_with_errors(client, user):
    files = [("files", (n, (FILES / n).read_bytes(), "application/octet-stream")) for n in ["mixed.txt", "corrupt.pdf", "fake.docx"]]
    r = client.post("/api/documents", files=files).json()["results"]
    assert [x["ok"] for x in r] == [True, False, False]
    assert "corrupt" in r[1]["error"].lower()


def test_paste_text_and_limits(client, user):
    assert client.post("/api/documents/text", json={"text": "   "}).status_code == 422
    from app.config import settings
    big = "word " * (settings.max_paste_chars // 5 + 10)
    assert client.post("/api/documents/text", json={"text": big}).status_code == 422


def test_docx_annotation_keeps_formatting(client, user):
    doc = upload(client, "mixed.docx")["document"]
    a = client.post(f"/api/documents/{doc['id']}/analyses").json()
    wait_analysis(client, a["id"])
    w = docx.Document(io.BytesIO(client.get(f"/api/analyses/{a['id']}/export?format=docx&summary=false").content))
    orig = docx.Document(FILES / "mixed.docx")
    assert [p.style.name for p in w.paragraphs] == [p.style.name for p in orig.paragraphs]
    assert [p.text for p in w.paragraphs] == [p.text for p in orig.paragraphs]
    assert len(w.tables) == len(orig.tables)


# ---------------------------------------------------------------- humanizer (fake provider)
class FakeProvider:
    name = "fake"
    local = True
    model = "fake-1"
    base_url = None
    calls = 0

    def info(self):
        from app.humanizer.providers import ProviderInfo
        return ProviderInfo("fake", "fake-1", None, True, True)

    def health(self):
        return True, "ok"

    def complete(self, system, user):
        FakeProvider.calls += 1
        text = user.split("ORIGINAL:\n", 1)[-1]
        out = []
        for p in text.split("\n\n"):
            p = re.sub(r"\bAdditionally, ", "Also, ", p)
            p = re.sub(r"\butilize\b", "use", p)
            out.append(p)
        return "Here is the revised text:\n" + "\n\n".join(out)


class DroppingProvider(FakeProvider):
    def complete(self, system, user):
        return re.sub(r"\d+", "", user.split("ORIGINAL:\n", 1)[-1])


class DownProvider(FakeProvider):
    def complete(self, system, user):
        from app.humanizer.providers import ProviderError
        raise ProviderError("Could not connect to the fake server.")


@pytest.fixture()
def fake_provider():
    from app.humanizer import providers
    providers.set_provider(FakeProvider())
    yield
    providers.set_provider(None)


TEXT = ("Additionally, researchers utilize 3 methods described in [12]. The sample included 1,024 participants.\n\n"
        "This second paragraph stays the same because nothing in it needs to change at all today.")


def test_humanize_full_flow(client, user, fake_provider):
    doc = client.post("/api/documents/text", json={"name": "h", "text": TEXT}).json()
    rev = client.post(f"/api/documents/{doc['id']}/revisions", json={"style": "academic", "intensity": "light"}).json()
    r = wait_revision(client, rev["id"])
    assert r["status"] == "done", r
    p0 = r["paragraphs"][0]
    assert p0["revised"].startswith("Also, researchers use 3 methods")
    assert any(h["op"] != "equal" for h in p0["hunks"])
    assert r["checks"][0]["ok"]
    # accept only part: save manual final, export in all formats, original kept separately
    final = [p0["original"], r["paragraphs"][1]["final"]]
    final[0] = "Also, researchers utilize 3 methods described in [12]. The sample included 1,024 participants."
    assert client.put(f"/api/revisions/{rev['id']}", json={"final": final}).status_code == 200
    txt = client.get(f"/api/revisions/{rev['id']}/export?format=txt").text
    assert txt.startswith("Also, researchers utilize")
    assert client.get(f"/api/revisions/{rev['id']}/export?format=docx").status_code == 200
    assert client.get(f"/api/revisions/{rev['id']}/export?format=pdf").content[:4] == b"%PDF"
    assert client.get(f"/api/documents/{doc['id']}/original").text == TEXT
    # restore original export
    assert client.get(f"/api/revisions/{rev['id']}/export?format=txt&version=original").text.startswith("Additionally")
    # re-analyse revised text
    a = client.post(f"/api/documents/{doc['id']}/analyses", json={"revision_id": rev["id"]}).json()
    res = wait_analysis(client, a["id"])
    assert res["status"] == "done" and res["revision_id"] == rev["id"]


def test_humanize_selected_blocks_only(client, user, fake_provider):
    doc = client.post("/api/documents/text", json={"name": "h", "text": TEXT.replace("This second", "Additionally, this second")}).json()
    full = client.get(f"/api/documents/{doc['id']}").json()
    second = full["blocks"][1]["id"]
    rev = client.post(f"/api/documents/{doc['id']}/revisions", json={"block_ids": [second]}).json()
    r = wait_revision(client, rev["id"])
    assert not r["paragraphs"][0]["changed"]
    assert r["paragraphs"][1]["changed"]


def test_humanize_docx_preserves_formatting(client, user, fake_provider):
    doc = upload(client, "mixed.docx")["document"]
    rev = client.post(f"/api/documents/{doc['id']}/revisions", json={}).json()
    wait_revision(client, rev["id"])
    w = docx.Document(io.BytesIO(client.get(f"/api/revisions/{rev['id']}/export?format=docx").content))
    orig = docx.Document(FILES / "mixed.docx")
    assert [p.style.name for p in w.paragraphs] == [p.style.name for p in orig.paragraphs]
    assert len(w.tables) == 1


def test_humanizer_flags_dropped_numbers(client, user):
    from app.humanizer import providers
    providers.set_provider(DroppingProvider())
    try:
        doc = client.post("/api/documents/text", json={"name": "h", "text": TEXT}).json()
        rev = client.post(f"/api/documents/{doc['id']}/revisions", json={}).json()
        r = wait_revision(client, rev["id"])
        chk = r["checks"][0]
        assert not chk["ok"] and "1,024" in chk["missing"] and chk.get("retried")
    finally:
        providers.set_provider(None)


def test_humanizer_provider_failure(client, user):
    from app.humanizer import providers
    providers.set_provider(DownProvider())
    try:
        doc = client.post("/api/documents/text", json={"name": "h", "text": TEXT}).json()
        rev = client.post(f"/api/documents/{doc['id']}/revisions", json={}).json()
        r = wait_revision(client, rev["id"])
        assert r["status"] == "failed" and "connect" in r["error"].lower()
    finally:
        providers.set_provider(None)


def test_humanizer_not_configured(client, user):
    doc = client.post("/api/documents/text", json={"name": "h", "text": TEXT}).json()
    r = client.post(f"/api/documents/{doc['id']}/revisions", json={})
    assert r.status_code == 503


def test_openai_compatible_provider_against_local_server():
    """Exercise the real HTTP provider code against a stub OpenAI-compatible server."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from app.humanizer.providers import OpenAICompatibleProvider, ProviderError

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] == "missing":
                self.send_response(404); self.end_headers(); return
            out = json.dumps({"choices": [{"message": {"content": body["messages"][1]["content"].upper()}}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)

        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/v1"
    p = OpenAICompatibleProvider("ollama", base, "m", None, True)
    assert p.complete("sys", "hello") == "HELLO"
    assert p.health()[0]
    with pytest.raises(ProviderError, match="not found"):
        OpenAICompatibleProvider("ollama", base, "missing", None, True).complete("s", "u")
    srv.shutdown()
    with pytest.raises(ProviderError, match="connect"):
        OpenAICompatibleProvider("ollama", "http://127.0.0.1:9/v1", "m", None, True).complete("s", "u")


# ---------------------------------------------------------------- history & privacy
def test_rename_delete_and_storage_cleanup(client, user):
    from app.config import settings
    doc = client.post("/api/documents/text", json={"name": "to delete", "text": "Some words here " * 30}).json()
    a = client.post(f"/api/documents/{doc['id']}/analyses").json()
    wait_analysis(client, a["id"])
    assert client.patch(f"/api/documents/{doc['id']}", json={"name": "renamed"}).json()["name"] == "renamed"
    d = settings.data_dir / "storage" / user["id"] / doc["id"]
    assert d.exists()
    # stored content is encrypted (plaintext not present on disk)
    assert b"Some words here" not in (d / "original.bin").read_bytes()
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 200
    assert not d.exists()
    assert client.get(f"/api/analyses/{a['id']}").status_code == 404


def test_delete_all_and_account(client, user):
    from app.config import settings
    client.post("/api/documents/text", json={"text": "Hello there " * 30})
    assert client.delete("/api/me/data").status_code == 200
    assert client.get("/api/documents").json() == []
    assert client.delete("/api/me").status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    assert not (settings.data_dir / "storage" / user["id"]).exists()


def test_stats(client, user):
    client.post("/api/documents/text", json={"text": "Hello there " * 30})
    s = client.get("/api/stats").json()
    assert s["documents"] == 1 and s["words"] >= 60


def test_restart_resumes_queued_analysis(client, user):
    """Simulate a crash: an analysis left 'running' in the DB is resumed on startup."""
    from app import jobs
    from app.db import Analysis, SessionLocal
    doc = client.post("/api/documents/text", json={"text": open(FILES / "mixed.txt").read()}).json()
    db = SessionLocal()
    a = Analysis(user_id=user["id"], document_id=doc["id"], status="running")
    db.add(a); db.commit(); aid = a.id; db.close()
    jobs.recover_on_startup()
    assert wait_analysis(client, aid)["status"] == "done"


def test_footnote_highlight_in_annotated_docx():
    import zipfile
    from app.services.annotate import annotate_docx
    from app.services.extraction import extract_docx
    data = (FILES / "mixed.docx").read_bytes()
    e = extract_docx(data)
    fn = next(b for b in e.blocks if b.kind == "footnote")
    body = next(b for b in e.blocks if b.kind == "paragraph")
    result = {"sentences": [dict(block_id=fn.id, start=0, end=len(fn.text), label="ai", score=0.99, words=8),
                            dict(block_id=body.id, start=0, end=10, label="uncertain", score=0.6, words=2)],
              "counts": {"ai_sentences": 1, "uncertain_sentences": 1}, "verdict": "mixed", "ai_score": 50, "ai_fraction": 10,
              "uncertain_fraction": 5, "human_fraction": 85, "total_words": 10, "analysed_words": 10,
              "reliability": {"level": "low", "note": ""}, "explanation": "", "model_version": "t"}
    out = annotate_docx(data, e.blocks, result, "t")
    z = zipfile.ZipFile(io.BytesIO(out))
    assert b'w:highlight w:val="yellow"' in z.read("word/footnotes.xml")
    assert b'w:fill="FFC56E"' in z.read("word/document.xml")


def test_single_user_mode_opens_without_sign_in(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "single_user", True)
    r = client.get("/api/auth/me")
    assert r.status_code == 200, r.text
    me = r.json()
    assert me["local"] is True
    # Same local profile on the next visit, and the CSRF protection still applies to writes.
    assert client.get("/api/auth/me").json()["id"] == me["id"]
    assert client.post("/api/documents/text", json={"name": "n", "text": "Some words " * 30}).status_code == 403
    r = client.post("/api/documents/text", json={"name": "n", "text": "Some words " * 30},
                    headers={"X-CSRF-Token": me["csrf"]})
    assert r.status_code == 200, r.text
    client.cookies.clear()
    assert client.get("/api/auth/me").json()["id"] == me["id"]


def test_single_user_mode_off_by_default(client):
    assert client.get("/api/auth/me").status_code == 401


def test_cloud_engine_choice_and_key_storage(client, user, fake_provider, monkeypatch, tmp_path):
    from app.config import settings
    from app.humanizer import providers
    monkeypatch.setattr(settings, "humanizer_cloud_api_key", None)
    providers.set_provider(None, "cloud")
    doc = client.post("/api/documents/text", json={"name": "c", "text": TEXT}).json()
    # cloud engine not configured -> clear error, local engine still works
    r = client.post(f"/api/documents/{doc['id']}/revisions", json={"engine": "cloud"})
    assert r.status_code == 503 and "cloud engine" in r.json()["detail"]
    assert client.post(f"/api/documents/{doc['id']}/revisions", json={"engine": "nonsense"}).status_code == 422
    st = client.get("/api/settings/provider").json()
    assert st["engines"]["cloud"]["configured"] is False and st["cloud_editable"] is False
    assert "detector" in st
    # server mode: the browser may not change keys
    assert client.put("/api/settings/cloud", json={"api_key": "gsk_" + "a" * 30}).status_code == 403
    # desktop mode: key goes to the settings file, is never returned, and the cloud engine becomes usable
    f = tmp_path / "settings.env"
    f.write_text("# comment\nTEXTLENS_HUMANIZER_MODEL=qwen3.5:4b\n")
    monkeypatch.setattr(settings, "single_user", True)
    monkeypatch.setattr(settings, "settings_file", f)
    assert client.put("/api/settings/cloud", json={"api_key": "not a key!"}).status_code == 400
    r = client.put("/api/settings/cloud", json={"api_key": "gsk_" + "a" * 30, "model": "openai/gpt-oss-120b"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["configured"] and body["provider"] == "groq" and "gsk_" not in json.dumps(body)
    text = f.read_text()
    assert "TEXTLENS_HUMANIZER_MODEL=qwen3.5:4b" in text and "# comment" in text
    assert "TEXTLENS_HUMANIZER_CLOUD_API_KEY=gsk_" in text
    assert "gsk_" not in json.dumps(client.get("/api/settings/provider").json())
    # remove the key again
    r = client.put("/api/settings/cloud", json={"remove_key": True, "model": "openai/gpt-oss-120b"})
    assert r.json()["configured"] is False and "CLOUD_API_KEY" not in f.read_text()
    providers.set_provider(None, "cloud")
