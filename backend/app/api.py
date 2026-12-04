"""REST API. All routes require an authenticated session except /auth/* and /health."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import func

from . import jobs, storage
from .config import settings
from .db import Analysis, Document, Revision, Session as DBSession, User
from .security import (client_ip, create_session, current_session, current_user, get_db, hash_password,
                       limiter, verify_password, COOKIE)
from .services.extraction import ExtractionError, Prepared, XBlock, blocks_from_plain, extract_prepared, prepare

router = APIRouter(prefix="/api")


# ------------------------------------------------------------------ helpers
def _doc_or_404(db, user, doc_id) -> Document:
    d = db.get(Document, doc_id)
    if d is None or d.user_id != user.id:
        raise HTTPException(404, "Document not found.")
    return d


def _analysis_or_404(db, user, aid) -> Analysis:
    a = db.get(Analysis, aid)
    if a is None or a.user_id != user.id:
        raise HTTPException(404, "Analysis not found.")
    return a


def _revision_or_404(db, user, rid) -> Revision:
    r = db.get(Revision, rid)
    if r is None or r.user_id != user.id:
        raise HTTPException(404, "Revision not found.")
    return r


def _safe_name(name: str, default="document") -> str:
    base = Path(name or default).name
    base = re.sub(r"[^\w.\- ()]+", "_", base).strip(" .") or default
    return base[:180]


def _download(data: bytes, filename: str, media: str):
    from urllib.parse import quote
    return Response(content=data, media_type=media, headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
        "Cache-Control": "no-store"})


MEDIA = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
         "txt": "text/plain; charset=utf-8"}


def _doc_summary(d: Document, db):
    last = (db.query(Analysis).filter(Analysis.document_id == d.id).order_by(Analysis.created_at.desc()).first())
    nrev = db.query(func.count(Revision.id)).filter(Revision.document_id == d.id).scalar()
    return dict(id=d.id, name=d.name, filename=d.filename, source=d.source, format=d.fmt, work_format=d.work_format,
                size=d.size, words=d.words, created_at=d.created_at.isoformat(), warnings=d.meta.get("warnings", []),
                pages=d.meta.get("pages"), revisions=nrev,
                last_analysis=_analysis_summary(last) if last else None)


def _analysis_summary(a: Analysis):
    return dict(id=a.id, document_id=a.document_id, revision_id=a.revision_id, status=a.status, error=a.error,
                verdict=a.verdict, ai_score=a.ai_score, ai_fraction=a.ai_fraction, model_version=a.model_version,
                created_at=a.created_at.isoformat(), finished_at=a.finished_at.isoformat() if a.finished_at else None)


def _rev_summary(r: Revision):
    return dict(id=r.id, document_id=r.document_id, name=r.name, style=r.style, intensity=r.intensity,
                provider=r.provider, model=r.model, status=r.status, error=r.error,
                created_at=r.created_at.isoformat(), updated_at=r.updated_at.isoformat() if r.updated_at else None)


def _store_document(db, user, *, name, filename, source, prepared: Prepared, original: bytes) -> Document:
    ext = extract_prepared(prepared)
    d = Document(user_id=user.id, name=name, filename=filename, source=source, fmt=prepared.fmt,
                 work_format=prepared.work_format, size=len(original), sha256=hashlib.sha256(original).hexdigest(),
                 words=ext.word_count,
                 meta=dict(warnings=ext.warnings, pages=ext.pages, ocr_pages=ext.ocr_pages, converted_from=ext.converted_from))
    db.add(d)
    db.flush()
    storage.put(user.id, d.id, "original.bin", original)
    if prepared.work_bytes is not original:
        storage.put(user.id, d.id, "work.bin", prepared.work_bytes)
    storage.put_json(user.id, d.id, "extraction.json", ext.to_json())
    db.commit()
    return d


def _work_bytes(d: Document) -> bytes:
    return storage.get(d.user_id, d.id, "work.bin") or storage.get(d.user_id, d.id, "original.bin")


# ------------------------------------------------------------------ health / auth
@router.get("/health")
def health():
    from .detection.engine import get_model
    try:
        m = get_model()
        det = dict(ok=True, version=m.meta.get("version"), neural=m.neural_active())
    except Exception:
        det = dict(ok=False)
    return dict(status="ok", detector=det)


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=256)
    name: str = Field(default="", max_length=120)


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(max_length=256)


def _me(u: User, s: DBSession):
    return dict(id=u.id, email=u.email, name=u.name, csrf=s.csrf, training_consent=u.training_consent,
                local=settings.single_user)


LOCAL_EMAIL = "local@textlens.local"


def _local_user(db) -> User:
    u = db.query(User).filter(User.email == LOCAL_EMAIL).first()
    if u is None:
        import secrets as _s
        u = User(email=LOCAL_EMAIL, name="Local profile", password_hash=hash_password(_s.token_urlsafe(32)))
        db.add(u)
        db.commit()
    return u


@router.post("/auth/register")
def register(body: RegisterIn, request: Request, response: Response, db=Depends(get_db)):
    limiter.check(f"auth:{client_ip(request)}", settings.rate_auth_per_min)
    if not settings.allow_registration:
        raise HTTPException(403, "Registration is disabled on this server.")
    email = body.email.lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(409, "An account with this email already exists.")
    u = User(email=email, name=body.name.strip(), password_hash=hash_password(body.password))
    db.add(u)
    db.commit()
    s = create_session(db, u, response)
    return _me(u, s)


@router.post("/auth/login")
def login(body: LoginIn, request: Request, response: Response, db=Depends(get_db)):
    limiter.check(f"auth:{client_ip(request)}", settings.rate_auth_per_min)
    u = db.query(User).filter(User.email == body.email.lower()).first()
    if u is None or not verify_password(u.password_hash, body.password):
        raise HTTPException(401, "Incorrect email or password.")
    s = create_session(db, u, response)
    return _me(u, s)


@router.post("/auth/logout")
def logout(response: Response, s: DBSession = Depends(current_session), db=Depends(get_db)):
    db.delete(db.get(DBSession, s.id))
    db.commit()
    response.delete_cookie(COOKIE, path="/")
    return dict(ok=True)


@router.get("/auth/me")
def me(request: Request, response: Response, db=Depends(get_db)):
    try:
        s = current_session(request, db)
        u = db.get(User, s.user_id)
        if u is None:
            raise HTTPException(401, "Not signed in.")
        return _me(u, s)
    except HTTPException:
        if not settings.single_user:
            raise
    # Desktop single-user mode: open straight into the app with the local profile.
    u = _local_user(db)
    s = create_session(db, u, response)
    return _me(u, s)


# ------------------------------------------------------------------ documents
@router.post("/documents")
async def upload(request: Request, files: list[UploadFile] = File(...), u: User = Depends(current_user), db=Depends(get_db)):
    limiter.check(f"upload:{u.id}", settings.rate_analyze_per_min)
    if len(files) > settings.max_files_per_upload:
        raise HTTPException(400, f"Upload at most {settings.max_files_per_upload} files at once.")
    results = []
    for f in files:
        fname = _safe_name(f.filename or "upload")
        data = await f.read(settings.max_upload_bytes + 1)
        try:
            if len(data) > settings.max_upload_bytes:
                raise ExtractionError(f"The file is larger than the {settings.max_upload_bytes // (1024*1024)} MB limit.")
            from starlette.concurrency import run_in_threadpool
            prepared = await run_in_threadpool(prepare, data, fname)
            d = await run_in_threadpool(lambda: _store_document(db, u, name=Path(fname).stem, filename=fname, source="upload",
                                                                prepared=prepared, original=data))
            results.append(dict(filename=fname, ok=True, document=_doc_summary(d, db)))
        except ExtractionError as e:
            db.rollback()
            results.append(dict(filename=fname, ok=False, error=str(e)))
    return dict(results=results)


class TextIn(BaseModel):
    name: str = Field(default="Pasted text", max_length=200)
    text: str

    @field_validator("text")
    @classmethod
    def _len(cls, v):
        if not v.strip():
            raise ValueError("Text is empty.")
        if len(v) > settings.max_paste_chars:
            raise ValueError(f"Text is longer than {settings.max_paste_chars:,} characters.")
        return v


@router.post("/documents/text")
def create_text(body: TextIn, u: User = Depends(current_user), db=Depends(get_db)):
    limiter.check(f"upload:{u.id}", settings.rate_analyze_per_min)
    data = body.text.encode("utf-8")
    try:
        p = Prepared("txt", "txt", data)
        d = _store_document(db, u, name=_safe_name(body.name, "Pasted text"), filename=_safe_name(body.name, "Pasted text") + ".txt",
                            source="paste", prepared=p, original=data)
    except ExtractionError as e:
        raise HTTPException(400, str(e))
    return _doc_summary(d, db)


@router.get("/documents")
def list_documents(q: str = "", u: User = Depends(current_user), db=Depends(get_db)):
    qs = db.query(Document).filter(Document.user_id == u.id)
    if q:
        qs = qs.filter(Document.name.ilike(f"%{q[:100]}%"))
    return [_doc_summary(d, db) for d in qs.order_by(Document.created_at.desc()).limit(500)]


@router.get("/documents/{doc_id}")
def get_document(doc_id: str, u: User = Depends(current_user), db=Depends(get_db)):
    d = _doc_or_404(db, u, doc_id)
    ext = storage.get_json(u.id, d.id, "extraction.json") or {}
    out = _doc_summary(d, db)
    out["blocks"] = ext.get("blocks", [])
    out["analyses"] = [_analysis_summary(a) for a in sorted(d.analyses, key=lambda a: a.created_at, reverse=True)]
    out["revision_list"] = [_rev_summary(r) for r in sorted(d.revisions, key=lambda r: r.created_at, reverse=True)]
    return out


class RenameIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)


@router.patch("/documents/{doc_id}")
def rename_document(doc_id: str, body: RenameIn, u: User = Depends(current_user), db=Depends(get_db)):
    d = _doc_or_404(db, u, doc_id)
    d.name = body.name.strip()
    db.commit()
    return _doc_summary(d, db)


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, u: User = Depends(current_user), db=Depends(get_db)):
    d = _doc_or_404(db, u, doc_id)
    storage.delete(u.id, d.id)
    db.delete(d)
    db.commit()
    return dict(ok=True)


@router.get("/documents/{doc_id}/original")
def download_original(doc_id: str, u: User = Depends(current_user), db=Depends(get_db)):
    d = _doc_or_404(db, u, doc_id)
    data = storage.get(u.id, d.id, "original.bin")
    return _download(data, d.filename, "application/octet-stream")


# ------------------------------------------------------------------ analyses
class AnalyzeIn(BaseModel):
    revision_id: str | None = None


@router.post("/documents/{doc_id}/analyses")
def start_analysis(doc_id: str, body: AnalyzeIn | None = None, u: User = Depends(current_user), db=Depends(get_db)):
    limiter.check(f"analyze:{u.id}", settings.rate_analyze_per_min)
    d = _doc_or_404(db, u, doc_id)
    rid = body.revision_id if body else None
    if rid:
        r = _revision_or_404(db, u, rid)
        if r.document_id != d.id:
            raise HTTPException(400, "Revision does not belong to this document.")
    a = Analysis(user_id=u.id, document_id=d.id, revision_id=rid, status="queued")
    db.add(a)
    db.commit()
    jobs.submit_analysis(a.id)
    return _analysis_summary(a)


@router.get("/analyses/{aid}")
def get_analysis(aid: str, u: User = Depends(current_user), db=Depends(get_db)):
    a = _analysis_or_404(db, u, aid)
    out = _analysis_summary(a)
    if a.status == "done":
        out["result"] = storage.get_json(u.id, a.document_id, f"analysis_{a.id}.json")
        d = db.get(Document, a.document_id)
        if a.revision_id:
            rev = storage.get_json(u.id, d.id, f"rev_{a.revision_id}.json") or {}
            out["blocks"] = [dict(b, text=t) for b, t in zip(rev.get("blocks", []), rev.get("final", []))]
        else:
            out["blocks"] = (storage.get_json(u.id, d.id, "extraction.json") or {}).get("blocks", [])
        out["document"] = dict(id=d.id, name=d.name, format=d.fmt, work_format=d.work_format, warnings=d.meta.get("warnings", []),
                               pages=d.meta.get("pages"))
    return out


@router.delete("/analyses/{aid}")
def delete_analysis(aid: str, u: User = Depends(current_user), db=Depends(get_db)):
    a = _analysis_or_404(db, u, aid)
    storage.delete(u.id, a.document_id, f"analysis_{a.id}.json")
    storage.delete(u.id, a.document_id, f"annot_{a.id}.pdf")
    db.delete(a)
    db.commit()
    return dict(ok=True)


def _annotated(db, u, a: Analysis, fmt: str, include_uncertain=True, summary=True) -> tuple[bytes, str]:
    from .services import annotate
    from .services.extraction import Extracted, extract_pdf
    if a.status != "done":
        raise HTTPException(409, "The analysis is not finished yet.")
    d = db.get(Document, a.document_id)
    result = storage.get_json(u.id, d.id, f"analysis_{a.id}.json")
    ext = storage.get_json(u.id, d.id, "extraction.json")
    blocks = [XBlock(**{k: b[k] for k in ("id", "text", "kind", "page", "ocr", "loc")}) for b in ext["blocks"]]
    name = d.name
    if a.revision_id:
        rev = storage.get_json(u.id, d.id, f"rev_{a.revision_id}.json")
        blocks = [XBlock(id=b["id"], text=t, kind=b["kind"]) for b, t in zip(rev["blocks"], rev["final"])]
        name = f"{d.name} (revision)"
        data, blocks2 = annotate.text_docx_with_locs(blocks)
        docx_b = annotate.annotate_docx(data, blocks2, result, name, summary, include_uncertain)
        if fmt == "docx":
            return docx_b, "docx"
        return annotate.html_pdf(blocks, result, name), "pdf"
    work = _work_bytes(d)
    if d.work_format == "pdf":
        if fmt == "pdf":
            e = extract_pdf(work)
            return annotate.annotate_pdf(work, e.charmaps, result, name, summary, include_uncertain), "pdf"
        data, blocks2 = annotate.text_docx_with_locs([b for b in blocks if b.kind != "furniture"])
        return annotate.annotate_docx(data, blocks2, result, name, summary, include_uncertain), "docx"
    if d.work_format == "docx":
        docx_b = annotate.annotate_docx(work, blocks, result, name, summary, include_uncertain)
        if fmt == "docx":
            return docx_b, "docx"
        pdf = annotate.docx_to_pdf(docx_b)
        return (pdf if pdf else annotate.html_pdf(blocks, result, name)), "pdf"
    # txt / paste
    data, blocks2 = annotate.text_docx_with_locs(blocks)
    if fmt == "docx":
        return annotate.annotate_docx(data, blocks2, result, name, summary, include_uncertain), "docx"
    return annotate.html_pdf(blocks, result, name), "pdf"


@router.get("/analyses/{aid}/export")
def export_analysis(aid: str, format: str = Query("pdf", pattern="^(pdf|docx|json)$"), uncertain: bool = True,
                    summary: bool = True, u: User = Depends(current_user), db=Depends(get_db)):
    a = _analysis_or_404(db, u, aid)
    d = db.get(Document, a.document_id)
    if format == "json":
        import json
        res = storage.get_json(u.id, d.id, f"analysis_{a.id}.json")
        return _download(json.dumps(res, indent=2).encode(), f"{d.name}-analysis.json", "application/json")
    data, kind = _annotated(db, u, a, format, uncertain, summary)
    return _download(data, f"{d.name}-annotated.{kind}", MEDIA[kind])


@router.get("/analyses/{aid}/pages")
def analysis_pages(aid: str, u: User = Depends(current_user), db=Depends(get_db)):
    """Page count of the annotated rendering (page view)."""
    import pymupdf as fitz
    a = _analysis_or_404(db, u, aid)
    pdf = _page_pdf(db, u, a)
    return dict(pages=fitz.open(stream=pdf, filetype="pdf").page_count)


def _page_pdf(db, u, a) -> bytes:
    cached = storage.get(u.id, a.document_id, f"annot_{a.id}.pdf")
    if cached:
        return cached
    pdf, _ = _annotated(db, u, a, "pdf", True, False)
    storage.put(u.id, a.document_id, f"annot_{a.id}.pdf", pdf)
    return pdf


@router.get("/analyses/{aid}/pages/{n}")
def analysis_page_png(aid: str, n: int, zoom: float = 1.5, u: User = Depends(current_user), db=Depends(get_db)):
    from .services.annotate import render_page_png
    a = _analysis_or_404(db, u, aid)
    try:
        png = render_page_png(_page_pdf(db, u, a), n, zoom)
    except IndexError:
        raise HTTPException(404, "Page not found.")
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


# ------------------------------------------------------------------ humanizer
STYLE_RE = "^(natural|academic|professional|simple|formal|personal)$"
INT_RE = "^(light|medium|strong)$"


ENGINE_RE = "^(local|cloud)$"


class HumanizeIn(BaseModel):
    engine: str = Field("local", pattern=ENGINE_RE)
    style: str = Field("natural", pattern=STYLE_RE)
    intensity: str = Field("medium", pattern=INT_RE)
    keep_terms: list[str] = Field(default_factory=list, max_length=100)
    instructions: str = Field("", max_length=500)
    block_ids: list[str] | None = None        # rewrite only these blocks (selected passages)
    base_revision_id: str | None = None       # continue from an existing revision
    name: str = Field("", max_length=200)


@router.post("/documents/{doc_id}/revisions")
def start_revision(doc_id: str, body: HumanizeIn, u: User = Depends(current_user), db=Depends(get_db)):
    from .humanizer.providers import get_provider
    limiter.check(f"humanize:{u.id}", settings.rate_humanize_per_min)
    d = _doc_or_404(db, u, doc_id)
    prov = get_provider(body.engine)
    info = prov.info()
    if not info.configured:
        what = "cloud engine" if body.engine == "cloud" else "language model"
        raise HTTPException(503, f"The Humanizer has no {what} configured. See Settings for setup instructions.")
    ext = storage.get_json(u.id, d.id, "extraction.json")
    blocks = [dict(id=b["id"], kind=b["kind"]) for b in ext["blocks"] if b["kind"] != "furniture"]
    original = [b["text"] for b in ext["blocks"] if b["kind"] != "furniture"]
    revised = None
    if body.base_revision_id:
        base = _revision_or_404(db, u, body.base_revision_id)
        brev = storage.get_json(u.id, d.id, f"rev_{base.id}.json")
        revised = brev.get("final")
    only = None
    if body.block_ids is not None:
        ids = set(body.block_ids)
        only = [i for i, b in enumerate(blocks) if b["id"] in ids]
        if not only:
            raise HTTPException(400, "None of the selected passages were found.")
    n = db.query(func.count(Revision.id)).filter(Revision.document_id == d.id).scalar() + 1
    r = Revision(user_id=u.id, document_id=d.id, name=body.name or f"Revision {n}", style=body.style,
                 intensity=body.intensity, provider=info.name, model=info.model, status="queued")
    db.add(r)
    db.flush()
    storage.put_json(u.id, d.id, f"rev_{r.id}.json", dict(blocks=blocks, original=original, revised=revised,
                                                          final=revised or list(original), checks=[], errors=[]))
    db.commit()
    jobs.submit_revision(r.id, dict(keep_terms=body.keep_terms, instructions=body.instructions, only=only,
                                    engine=body.engine))
    return _rev_summary(r)


@router.get("/revisions/{rid}")
def get_revision(rid: str, u: User = Depends(current_user), db=Depends(get_db)):
    from .humanizer.engine import change_stats, word_diff
    r = _revision_or_404(db, u, rid)
    out = _rev_summary(r)
    rev = storage.get_json(u.id, r.document_id, f"rev_{r.id}.json") or {}
    paras = []
    for i, b in enumerate(rev.get("blocks", [])):
        o = rev["original"][i]
        v = (rev.get("revised") or rev["original"])[i]
        f = rev["final"][i]
        paras.append(dict(id=b["id"], kind=b["kind"], original=o, revised=v, final=f,
                          hunks=word_diff(o, v) if o != v else [dict(op="equal", a=o, b=o)], changed=o != v))
    out.update(paragraphs=paras, checks=rev.get("checks", []), errors=rev.get("errors", []))
    if paras:
        out["stats"] = change_stats("\n".join(p["original"] for p in paras), "\n".join(p["final"] for p in paras))
    return out


class SaveRevisionIn(BaseModel):
    final: list[str] | None = None
    name: str | None = Field(None, max_length=200)


@router.put("/revisions/{rid}")
def save_revision(rid: str, body: SaveRevisionIn, u: User = Depends(current_user), db=Depends(get_db)):
    r = _revision_or_404(db, u, rid)
    rev = storage.get_json(u.id, r.document_id, f"rev_{r.id}.json")
    if body.final is not None:
        if len(body.final) != len(rev["blocks"]):
            raise HTTPException(400, "Paragraph count does not match the document.")
        if sum(len(x) for x in body.final) > settings.max_paste_chars:
            raise HTTPException(400, "Revised text is too long.")
        rev["final"] = body.final
        storage.put_json(u.id, r.document_id, f"rev_{r.id}.json", rev)
    if body.name:
        r.name = body.name.strip()
    from .db import now
    r.updated_at = now()
    db.commit()
    return _rev_summary(r)


@router.delete("/revisions/{rid}")
def delete_revision(rid: str, u: User = Depends(current_user), db=Depends(get_db)):
    r = _revision_or_404(db, u, rid)
    for a in db.query(Analysis).filter(Analysis.revision_id == r.id).all():
        storage.delete(u.id, r.document_id, f"analysis_{a.id}.json")
        storage.delete(u.id, r.document_id, f"annot_{a.id}.pdf")
    storage.delete(u.id, r.document_id, f"rev_{r.id}.json")
    db.delete(r)
    db.commit()
    return dict(ok=True)


@router.get("/revisions/{rid}/export")
def export_revision(rid: str, format: str = Query("docx", pattern="^(pdf|docx|txt)$"),
                    version: str = Query("final", pattern="^(final|original)$"),
                    u: User = Depends(current_user), db=Depends(get_db)):
    from .services import annotate
    from .services.extraction import W, docx_paragraph_elements, para_runs
    r = _revision_or_404(db, u, rid)
    d = db.get(Document, r.document_id)
    rev = storage.get_json(u.id, d.id, f"rev_{r.id}.json")
    texts = rev["final"] if version == "final" else rev["original"]
    blocks = [XBlock(id=b["id"], text=t, kind=b["kind"]) for b, t in zip(rev["blocks"], texts)]
    fname = f"{d.name}-{'revised' if version == 'final' else 'original'}"
    if format == "txt":
        body = "\n\n".join(b.text for b in blocks)
        return _download(body.encode("utf-8"), fname + ".txt", MEDIA["txt"])
    if d.work_format == "docx":
        # preserve original Word formatting: replace changed paragraphs in a copy of the original
        import docx
        ext = storage.get_json(u.id, d.id, "extraction.json")
        loc = {b["id"]: b["loc"] for b in ext["blocks"]}
        doc = docx.Document(io.BytesIO(_work_bytes(d)))
        parts = {pn: list(root.iter(W + "p")) for pn, root in docx_paragraph_elements(doc)}
        for b, orig in zip(blocks, rev["original"]):
            if b.text == orig:
                continue
            L = loc.get(b.id)
            if not L or L["part"] != "body":
                continue
            p = parts["body"][L["p"]]
            runs = para_runs(p)
            if not runs:
                continue
            first = runs[0]
            for ch in [c for c in first if c.tag != W + "rPr"]:
                first.remove(ch)
            from lxml import etree
            t = etree.SubElement(first, W + "t")
            t.text = b.text
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            for other in runs[1:]:
                other.getparent().remove(other)
        buf = io.BytesIO()
        doc.save(buf)
        data = buf.getvalue()
        if format == "docx":
            return _download(data, fname + ".docx", MEDIA["docx"])
        pdf = annotate.docx_to_pdf(data)
        return _download(pdf or annotate.html_pdf(blocks, None, d.name), fname + ".pdf", MEDIA["pdf"])
    if format == "docx":
        return _download(annotate.blocks_to_docx(blocks, d.name), fname + ".docx", MEDIA["docx"])
    return _download(annotate.html_pdf(blocks, None, d.name), fname + ".pdf", MEDIA["pdf"])


class PassageIn(BaseModel):
    engine: str = Field("local", pattern=ENGINE_RE)
    text: str = Field(min_length=1, max_length=20000)
    style: str = Field("natural", pattern=STYLE_RE)
    intensity: str = Field("medium", pattern=INT_RE)
    keep_terms: list[str] = Field(default_factory=list, max_length=100)
    instructions: str = Field("", max_length=500)


@router.post("/humanize/passage")
def humanize_passage(body: PassageIn, u: User = Depends(current_user)):
    """Synchronous rewrite of one passage (used for 'rewrite selection' inside the editor)."""
    from starlette.concurrency import run_in_threadpool  # noqa: F401
    from .humanizer.engine import rewrite_paragraphs, word_diff
    limiter.check(f"humanize:{u.id}", settings.rate_humanize_per_min)
    paras = [p for p in re.split(r"\n\s*\n", body.text) if p.strip()] or [body.text]
    res = rewrite_paragraphs(paras, body.style, body.intensity, body.keep_terms, body.instructions, engine=body.engine)
    if res.errors and not res.checks:
        raise HTTPException(502, res.errors[0])
    revised = "\n\n".join(res.paragraphs)
    return dict(original=body.text, revised=revised, hunks=word_diff(body.text, revised), checks=res.checks, errors=res.errors)


# ------------------------------------------------------------------ settings / dashboard / privacy
def _engine_status(engine: str) -> dict:
    from .humanizer.providers import get_provider
    p = get_provider(engine)
    info = p.info()
    ok, msg = p.health() if info.configured else (False, "not configured")
    return dict(provider=info.name, model=info.model, base_url=info.base_url, local=info.local,
                configured=info.configured, reachable=ok, status=msg)


@router.get("/settings/provider")
def provider_status(u: User = Depends(current_user)):
    from .detection.transformer import status as neural_status
    local = _engine_status("local")
    return dict(local, engines=dict(local=local, cloud=_engine_status("cloud")),
                cloud_editable=bool(settings.single_user and settings.settings_file),
                detector=neural_status())


CLOUD_MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "minimaxai/minimax-m2.7", "openai/gpt-oss-20b",
                "llama-3.3-70b-versatile")


class CloudIn(BaseModel):
    api_key: str | None = Field(None, max_length=300)   # None or "" = keep the stored key
    model: str = Field("openai/gpt-oss-120b", pattern=r"^[\w./:-]{1,100}$")
    remove_key: bool = False


def _write_setting_lines(path: Path, values: dict[str, str | None]):
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    out, done = [], set()
    for line in lines:
        k = line.split("=", 1)[0].strip()
        if k in values:
            done.add(k)
            if values[k] is not None:
                out.append(f"{k}={values[k]}")
            continue
        out.append(line)
    out += [f"{k}={v}" for k, v in values.items() if k not in done and v is not None]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    tmp.replace(path)


@router.put("/settings/cloud")
def set_cloud_engine(body: CloudIn, u: User = Depends(current_user)):
    """Desktop app only: store the Groq key/model in the local settings file (never sent back)."""
    from .humanizer.providers import set_provider
    if not (settings.single_user and settings.settings_file):
        raise HTTPException(403, "The cloud engine is configured by the server administrator in .env.")
    key = (body.api_key or "").strip()
    if key and not re.fullmatch(r"[A-Za-z0-9_\-]{10,300}", key):
        raise HTTPException(400, "That does not look like an API key.")
    values: dict[str, str | None] = {"TEXTLENS_HUMANIZER_CLOUD_PROVIDER": "groq",
                                     "TEXTLENS_HUMANIZER_CLOUD_MODEL": body.model}
    if body.remove_key:
        values["TEXTLENS_HUMANIZER_CLOUD_API_KEY"] = None
        settings.humanizer_cloud_api_key = None
    elif key:
        values["TEXTLENS_HUMANIZER_CLOUD_API_KEY"] = key
        settings.humanizer_cloud_api_key = key
    _write_setting_lines(Path(settings.settings_file), values)
    settings.humanizer_cloud_provider = "groq"
    settings.humanizer_cloud_model = body.model
    set_provider(None, "cloud")
    return _engine_status("cloud")


@router.get("/stats")
def stats(u: User = Depends(current_user), db=Depends(get_db)):
    docs = db.query(func.count(Document.id)).filter(Document.user_id == u.id).scalar()
    analyses = db.query(Analysis).filter(Analysis.user_id == u.id, Analysis.status == "done").all()
    revs = db.query(func.count(Revision.id)).filter(Revision.user_id == u.id).scalar()
    words = db.query(func.coalesce(func.sum(Document.words), 0)).filter(Document.user_id == u.id).scalar()
    verdicts = {}
    for a in analyses:
        verdicts[a.verdict] = verdicts.get(a.verdict, 0) + 1
    recent = db.query(Analysis).filter(Analysis.user_id == u.id).order_by(Analysis.created_at.desc()).limit(8).all()
    names = {d.id: d.name for d in db.query(Document).filter(Document.id.in_([a.document_id for a in recent])).all()}
    return dict(documents=docs, analyses=len(analyses), revisions=revs, words=int(words), verdicts=verdicts,
                recent=[dict(_analysis_summary(a), document_name=names.get(a.document_id, "")) for a in recent])


@router.delete("/me/data")
def delete_all_data(u: User = Depends(current_user), db=Depends(get_db)):
    for d in db.query(Document).filter(Document.user_id == u.id).all():
        db.delete(d)
    db.commit()
    storage.delete_user(u.id)
    return dict(ok=True)


@router.delete("/me")
def delete_account(response: Response, u: User = Depends(current_user), db=Depends(get_db)):
    storage.delete_user(u.id)
    db.delete(u)
    db.commit()
    response.delete_cookie(COOKIE, path="/")
    return dict(ok=True)
