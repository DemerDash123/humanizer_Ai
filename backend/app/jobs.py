"""In-process background jobs for detection and humanization (thread pool).

State lives in the database, so jobs that were interrupted by a restart are resumed
(analyses) or marked failed with a clear message (humanizer runs, to avoid surprise LLM spend).
"""
from __future__ import annotations

import logging
import traceback
from concurrent.futures import ThreadPoolExecutor

from .config import settings
from .db import Analysis, Document, Revision, SessionLocal, now
from . import storage

log = logging.getLogger("textlens.jobs")
pool = ThreadPoolExecutor(max_workers=settings.analysis_workers, thread_name_prefix="tl-job")


def blocks_for(doc: Document, revision_id: str | None):
    from .detection.engine import Block
    if revision_id:
        rev = storage.get_json(doc.user_id, doc.id, f"rev_{revision_id}.json")
        if rev is None:
            raise RuntimeError("Revision content not found.")
        out = []
        for i, (b, t) in enumerate(zip(rev["blocks"], rev["final"])):
            out.append(Block(id=b["id"], text=t, kind=b["kind"]))
        return out
    ext = storage.get_json(doc.user_id, doc.id, "extraction.json")
    return [Block(id=b["id"], text=b["text"], kind=b["kind"], page=b.get("page"), ocr=b.get("ocr", False)) for b in ext["blocks"]]


def run_analysis(analysis_id: str):
    from .detection.engine import analyze_blocks
    db = SessionLocal()
    try:
        a = db.get(Analysis, analysis_id)
        if a is None:
            return
        a.status = "running"
        db.commit()
        doc = db.get(Document, a.document_id)
        try:
            blocks = blocks_for(doc, a.revision_id)
            result = analyze_blocks(blocks)
            storage.put_json(doc.user_id, doc.id, f"analysis_{a.id}.json", result)
            a.status, a.verdict, a.ai_score, a.ai_fraction = "done", result["verdict"], result["ai_score"], result["ai_fraction"]
            a.model_version = result.get("model_version")
        except Exception as e:  # never leak document content in logs
            log.error("analysis %s failed: %s", analysis_id, type(e).__name__)
            log.debug(traceback.format_exc())
            a.status, a.error = "failed", "The analysis failed unexpectedly. Please try again."
        a.finished_at = now()
        db.commit()
    finally:
        db.close()


def submit_analysis(analysis_id: str):
    pool.submit(run_analysis, analysis_id)


def run_revision(revision_id: str, params: dict):
    from .humanizer.engine import rewrite_paragraphs
    db = SessionLocal()
    try:
        r = db.get(Revision, revision_id)
        if r is None:
            return
        rev = storage.get_json(r.user_id, r.document_id, f"rev_{r.id}.json")
        try:
            paras = rev["original"]
            skip = {i for i, b in enumerate(rev["blocks"]) if b["kind"] in ("heading", "furniture")}
            only = params.get("only")
            if only is not None:
                skip |= {i for i in range(len(paras)) if i not in set(only)}
            res = rewrite_paragraphs(paras, r.style, r.intensity, params.get("keep_terms"), params.get("instructions", ""), skip,
                                     engine=params.get("engine", "local"))
            base = rev.get("revised") or paras
            revised = [res.paragraphs[i] if i not in skip else base[i] for i in range(len(paras))]
            rev["revised"] = revised
            rev["final"] = list(revised)
            rev["checks"] = rev.get("checks", []) + res.checks
            rev["errors"] = res.errors
            storage.put_json(r.user_id, r.document_id, f"rev_{r.id}.json", rev)
            if res.errors and not res.checks:
                r.status, r.error = "failed", res.errors[0]
            else:
                r.status = "done"
                r.error = res.errors[0] if res.errors else None
        except Exception as e:
            log.error("revision %s failed: %s", revision_id, type(e).__name__)
            r.status, r.error = "failed", "The humanizer failed unexpectedly. Please try again."
        db.commit()
    finally:
        db.close()


def submit_revision(revision_id: str, params: dict):
    pool.submit(run_revision, revision_id, params)


def recover_on_startup():
    db = SessionLocal()
    try:
        for a in db.query(Analysis).filter(Analysis.status.in_(["queued", "running"])).all():
            a.status = "queued"
            db.commit()
            submit_analysis(a.id)
        for r in db.query(Revision).filter(Revision.status.in_(["queued", "running"])).all():
            r.status, r.error = "failed", "Interrupted by a server restart. Run the humanizer again."
        db.commit()
    finally:
        db.close()
