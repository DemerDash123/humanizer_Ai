"""Document ingestion: validation, text extraction with structure, OCR, and char->layout maps.

Each extracted block keeps a locator so the annotator can later highlight exact character
ranges in a *copy* of the original file. Extraction is deterministic so it can be re-run at
export time instead of storing large layout maps.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from ..config import settings
from ..detection.text_utils import clean_text, word_count

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = "{%s}" % W_NS

SUPPORTED_EXT = {".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".odt", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


class ExtractionError(Exception):
    """User-facing extraction problem (message is safe to display)."""


@dataclass
class XBlock:
    id: str
    text: str
    kind: str = "paragraph"
    page: int | None = None
    ocr: bool = False
    loc: dict = field(default_factory=dict)


@dataclass
class Extracted:
    format: str
    blocks: list[XBlock]
    warnings: list[str] = field(default_factory=list)
    pages: int | None = None
    ocr_pages: list[int] = field(default_factory=list)
    converted_from: str | None = None
    # per-block char -> bbox map (pdf only, not persisted)
    charmaps: dict = field(default_factory=dict, repr=False)

    def to_json(self):
        d = asdict(self)
        d.pop("charmaps", None)
        return d

    @property
    def word_count(self):
        return sum(word_count(b.text) for b in self.blocks if b.kind != "furniture")


# ---------------------------------------------------------------- validation
def sniff(data: bytes, ext: str) -> str:
    """Return the canonical format after checking magic bytes against the extension."""
    head = data[:8]
    if ext == ".pdf":
        if b"%PDF" not in data[:1024]:
            raise ExtractionError("This file has a .pdf extension but is not a valid PDF.")
        return "pdf"
    if ext in (".docx", ".odt"):
        if not head.startswith(b"PK"):
            raise ExtractionError(f"This {ext} file is not a valid {ext[1:].upper()} package (it may be corrupted or renamed).")
        _check_zip(data, ext)
        return ext[1:]
    if ext == ".doc":
        if not head.startswith(b"\xd0\xcf\x11\xe0"):
            if head.startswith(b"{\\rtf"):
                return "rtf"
            raise ExtractionError("This .doc file is not a valid legacy Word document.")
        return "doc"
    if ext == ".rtf":
        if not data.lstrip()[:5] == b"{\\rtf":
            raise ExtractionError("This .rtf file does not contain RTF data.")
        return "rtf"
    if ext in (".txt", ".md"):
        if b"\x00" in data[:4096] and not (data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff")):
            raise ExtractionError("This text file contains binary data and cannot be read as text.")
        return "txt"
    if ext in IMAGE_EXT:
        sigs = [b"\x89PNG", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", b"BM", b"RIFF"]
        if not any(data.startswith(s) for s in sigs):
            raise ExtractionError("This image file is corrupted or not a supported image type.")
        return "image"
    raise ExtractionError(f"Unsupported file type '{ext}'. Supported: PDF, DOCX, DOC, RTF, ODT, TXT, MD and images (OCR).")


def _check_zip(data: bytes, ext: str):
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ExtractionError("The document package is corrupted (invalid ZIP structure).")
    infos = z.infolist()
    if len(infos) > 5000:
        raise ExtractionError("The document contains too many internal parts.")
    total = sum(i.file_size for i in infos)
    if total > settings.max_uncompressed_bytes:
        raise ExtractionError("The document expands to an unusually large size and was rejected for safety.")
    names = {i.filename for i in infos}
    if ext == ".docx" and "word/document.xml" not in names:
        raise ExtractionError("This .docx file has no main document part; it may be corrupted.")
    if ext == ".odt" and "content.xml" not in names:
        raise ExtractionError("This .odt file has no content part; it may be corrupted.")


# ---------------------------------------------------------------- text
def decode_text(data: bytes) -> str:
    for bom, enc in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(bom):
            return data.decode(enc)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def blocks_from_plain(text: str, prefix="t") -> list[XBlock]:
    text = clean_text(text)
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) == 1 and text.count("\n") > 3:
        # single-newline separated paragraphs (common when pasting)
        lines = [l for l in text.split("\n") if l.strip()]
        avg = sum(len(l) for l in lines) / max(1, len(lines))
        if avg > 60:
            paras = lines
    out = []
    for i, p in enumerate(paras):
        t = re.sub(r"\s*\n\s*", " ", p.strip())
        kind = "paragraph"
        if word_count(t) <= 12 and not re.search(r"[.!?:;,]$", t) and (t.isupper() or t.istitle() or t.startswith("#")):
            kind = "heading"
        if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", t):
            kind = "list_item"
        out.append(XBlock(id=f"{prefix}{i}", text=t, kind=kind, loc={"para": i}))
    return out


def extract_text(data: bytes) -> Extracted:
    text = decode_text(data)
    if not text.strip():
        raise ExtractionError("The text file is empty.")
    return Extracted(format="txt", blocks=blocks_from_plain(text))


# ---------------------------------------------------------------- PDF
def _rect_union(r, b):
    return (min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3]))


def _ocr_page(page, pno: int, ext: Extracted, blocks: list[XBlock]):
    import pytesseract
    from PIL import Image
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    zoom = settings.ocr_dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        d = pytesseract.image_to_data(img, lang="eng", output_type=pytesseract.Output.DICT, timeout=120)
    except RuntimeError:
        ext.warnings.append(f"OCR timed out on page {pno + 1}; its text is missing from the analysis.")
        return
    except pytesseract.TesseractNotFoundError:
        ext.warnings.append("OCR is not available (Tesseract is not installed); scanned pages were skipped.")
        return
    paras: dict[tuple, list] = {}
    confs = []
    for i, word in enumerate(d["text"]):
        if not word.strip():
            continue
        key = (d["block_num"][i], d["par_num"][i])
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        bbox = (x / zoom, y / zoom, (x + w) / zoom, (y + h) / zoom)
        paras.setdefault(key, []).append((word, bbox))
        try:
            c = float(d["conf"][i])
            if c >= 0:
                confs.append(c)
        except (TypeError, ValueError):
            pass
    for n, (key, ws) in enumerate(sorted(paras.items())):
        text, cmap = "", []
        for j, (w, bb) in enumerate(ws):
            if j:
                if text.endswith("-") and w[:1].islower():
                    text = text[:-1]; cmap.pop()
                else:
                    text += " "; cmap.append(None)
            text += w
            cmap.extend([bb] * len(w))
        bid = f"p{pno}-o{n}"
        blocks.append(XBlock(id=bid, text=text, page=pno, ocr=True, loc={"page": pno}))
        ext.charmaps[bid] = cmap
    if confs and statistics.mean(confs) < 70:
        ext.warnings.append(f"OCR confidence on page {pno + 1} is low ({statistics.mean(confs):.0f}/100); text may contain recognition errors.")


def extract_pdf(data: bytes, allow_ocr: bool = True) -> Extracted:
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        raise ExtractionError("The PDF could not be opened; it appears to be corrupted.")
    if doc.needs_pass:
        raise ExtractionError("The PDF is password-protected. Remove the password and upload it again.")
    if doc.page_count == 0:
        raise ExtractionError("The PDF has no readable pages; it appears to be corrupted.")
    if doc.page_count > settings.max_pages:
        raise ExtractionError(f"The PDF has {doc.page_count} pages; the limit is {settings.max_pages}.")
    ext = Extracted(format="pdf", blocks=[], pages=doc.page_count)
    raw_blocks: list[XBlock] = []
    line_positions = Counter()
    sizes_all = []
    page_raw = []
    for pno in range(doc.page_count):
        page = doc[pno]
        try:
            rd = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_MEDIABOX_CLIP)
        except Exception:
            ext.warnings.append(f"Page {pno + 1} could not be read and was skipped.")
            page_raw.append(None)
            continue
        txt_len = sum(len(ch["c"].strip()) for b in rd["blocks"] if b["type"] == 0 for l in b["lines"] for s in l["spans"] for ch in s["chars"])
        has_images = bool(page.get_images()) or any(b["type"] == 1 for b in rd["blocks"])
        if txt_len < 25 and has_images:
            page_raw.append("ocr")
            continue
        page_raw.append(rd)
        H = page.rect.height
        for b in rd["blocks"]:
            if b["type"] != 0:
                continue
            for l in b["lines"]:
                t = "".join(ch["c"] for s in l["spans"] for ch in s["chars"]).strip()
                if not t:
                    continue
                y = l["bbox"][1] / H
                if y < 0.08 or y > 0.92:
                    line_positions[re.sub(r"\d+", "#", t)] += 1
                for s in l["spans"]:
                    sizes_all.extend([round(s["size"], 1)] * len(s["chars"]))
    body_size = statistics.median(sizes_all) if sizes_all else 10
    for pno, rd in enumerate(page_raw):
        if rd is None:
            continue
        if rd == "ocr":
            if allow_ocr and settings.ocr_enabled:
                ext.ocr_pages.append(pno)
                _ocr_page(doc[pno], pno, ext, raw_blocks)
            else:
                ext.warnings.append(f"Page {pno + 1} looks scanned; OCR is disabled so it was skipped.")
            continue
        H = doc[pno].rect.height
        for bn, b in enumerate(rd["blocks"]):
            if b["type"] != 0:
                continue
            text, cmap = "", []
            sizes, bold_chars, nchars = [], 0, 0
            for li, l in enumerate(b["lines"]):
                lchars = [(ch["c"], tuple(ch["bbox"])) for s in l["spans"] for ch in s["chars"]]
                for s in l["spans"]:
                    sizes.append(s["size"])
                    if s["flags"] & 16:
                        bold_chars += len(s["chars"])
                    nchars += len(s["chars"])
                lt = "".join(c for c, _ in lchars)
                if not lt.strip():
                    continue
                if text:
                    if text.rstrip().endswith("-") and lt.lstrip()[:1].islower():
                        while text and text[-1] == " ":
                            text = text[:-1]; cmap.pop()
                        text = text[:-1]; cmap.pop()
                    elif not text.endswith(" "):
                        text += " "; cmap.append(None)
                for c, bb in lchars:
                    text += c; cmap.append(bb)
            # collapse whitespace, keeping the map aligned
            t2, m2 = "", []
            for c, bb in zip(text, cmap):
                if c.isspace():
                    if t2 and not t2.endswith(" "):
                        t2 += " "; m2.append(bb)
                else:
                    t2 += c; m2.append(bb)
            while t2.endswith(" "):
                t2 = t2[:-1]; m2.pop()
            if not t2:
                continue
            kind = "paragraph"
            y = b["bbox"][1] / H
            if (y < 0.08 or y > 0.92) and line_positions[re.sub(r"\d+", "#", t2)] >= 3:
                kind = "furniture"
            elif re.fullmatch(r"(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?", t2, re.I):
                kind = "furniture"
            elif word_count(t2) <= 20 and (max(sizes) >= body_size * 1.18 or (nchars and bold_chars / nchars > 0.8 and not t2.endswith("."))):
                kind = "heading"
            elif re.match(r"^\s*(?:[•\-–*]|\d+[.)]|[a-z][.)])\s+", t2):
                kind = "list_item"
            bid = f"p{pno}-b{bn}"
            raw_blocks.append(XBlock(id=bid, text=t2, kind=kind, page=pno, loc={"page": pno, "block": bn}))
            ext.charmaps[bid] = m2
    ext.blocks = raw_blocks
    if ext.ocr_pages:
        ext.warnings.append(f"{len(ext.ocr_pages)} page(s) were scanned images and were read with OCR. "
                            "OCR errors can affect detection accuracy and highlighting positions.")
    if any(b["type"] == 1 for rd in page_raw if isinstance(rd, dict) for b in rd["blocks"]):
        ext.warnings.append("Images and figures are not analysed; only text is.")
    if not ext.blocks:
        raise ExtractionError("No text could be extracted from this PDF (it may be empty or image-only with OCR unavailable).")
    return ext


# ---------------------------------------------------------------- DOCX
def run_text(r) -> str:
    out = []
    for ch in r:
        tag = ch.tag
        if tag == W + "t":
            out.append(ch.text or "")
        elif tag == W + "tab":
            out.append("\t")
        elif tag in (W + "br", W + "cr"):
            out.append("\n")
        elif tag == W + "noBreakHyphen":
            out.append("-")
    return "".join(out)


def para_runs(p):
    """Runs belonging directly to paragraph p (including those in hyperlinks/smart tags,
    excluding runs of nested paragraphs in text boxes)."""
    runs = []
    for r in p.iter(W + "r"):
        anc = r.getparent()
        while anc is not None and anc.tag != W + "p":
            anc = anc.getparent()
        if anc is p:
            runs.append(r)
    return runs


def para_text(p) -> str:
    return "".join(run_text(r) for r in para_runs(p))


def docx_paragraph_elements(doc):
    """All w:p elements of the main body in document order, and footnotes/endnotes parts."""
    parts = [("body", doc.element.body)]
    for rel in doc.part.rels.values():
        if rel.reltype.endswith("/footnotes") or rel.reltype.endswith("/endnotes"):
            tp = rel.target_part
            el = getattr(tp, "element", None)
            if el is None:
                el = getattr(tp, "_tl_element", None)
                if el is None:
                    from lxml import etree
                    el = etree.fromstring(tp.blob)
                    tp._tl_element = el  # cached so edits made by the annotator are kept
            parts.append((rel.reltype.rsplit("/", 1)[1], el))
    return parts


def extract_docx(data: bytes, fmt="docx") -> Extracted:
    import docx

    try:
        d = docx.Document(io.BytesIO(data))
    except Exception:
        raise ExtractionError("The Word document could not be opened; it appears to be corrupted.")
    ext = Extracted(format=fmt, blocks=[])
    styles = {}
    for part_name, root in docx_paragraph_elements(d):
        for i, p in enumerate(root.iter(W + "p")):
            t = para_text(p)
            if not t.strip():
                continue
            kind = "paragraph"
            ppr = p.find(W + "pPr")
            style = ""
            if ppr is not None:
                ps = ppr.find(W + "pStyle")
                if ps is not None:
                    style = ps.get(W + "val", "")
                if ppr.find(W + "numPr") is not None:
                    kind = "list_item"
            sl = style.lower()
            if sl.startswith("heading") or sl in ("title", "subtitle") or sl.startswith("titre"):
                kind = "heading"
            elif "list" in sl:
                kind = "list_item"
            anc = p.getparent()
            in_table = False
            while anc is not None:
                if anc.tag == W + "tc":
                    in_table = True; break
                anc = anc.getparent()
            if in_table and kind == "paragraph":
                kind = "table_cell"
            if part_name in ("footnotes", "endnotes"):
                kind = "footnote"
                if not t.strip() or word_count(t) == 0:
                    continue
            if part_name == "body" and kind == "paragraph" and re.match(r"^(references|bibliography|works cited)\s*$", t.strip(), re.I):
                kind = "heading"
            ext.blocks.append(XBlock(id=f"{part_name[0]}{i}", text=t, kind=kind, loc={"part": part_name, "p": i}))
    if not ext.blocks:
        raise ExtractionError("The Word document contains no text.")
    if d.inline_shapes:
        ext.warnings.append("Images in the document are not analysed; only text is.")
    return ext


# ---------------------------------------------------------------- LibreOffice conversion
def libreoffice_convert(data: bytes, src_ext: str, target: str = "docx") -> bytes:
    exe = settings.soffice_path or shutil.which("soffice") or shutil.which("libreoffice")
    if not exe:
        raise ExtractionError(f"Converting {src_ext} files requires LibreOffice, which is not installed on the server.")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"input{src_ext}"
        src.write_bytes(data)
        env = dict(os.environ, HOME=td)
        try:
            subprocess.run([exe, "--headless", "--norestore", "--nolockcheck", f"-env:UserInstallation=file://{td}/profile",
                            "--convert-to", target, "--outdir", td, str(src)],
                           check=True, capture_output=True, timeout=settings.convert_timeout_s, env=env)
        except subprocess.TimeoutExpired:
            raise ExtractionError("Document conversion timed out; the file may be too complex or corrupted.")
        except subprocess.CalledProcessError:
            raise ExtractionError("LibreOffice could not convert this document; it may be corrupted.")
        out = Path(td) / f"input.{target.split(':')[0]}"
        if not out.exists() or out.stat().st_size == 0:
            raise ExtractionError("Document conversion produced no output; the file may be corrupted.")
        return out.read_bytes()


def image_to_pdf(data: bytes) -> bytes:
    try:
        img = fitz.open(stream=data, filetype=None)
        pdfb = img.convert_to_pdf()
    except Exception:
        raise ExtractionError("The image could not be read; it may be corrupted.")
    return pdfb


# ---------------------------------------------------------------- dispatcher
@dataclass
class Prepared:
    """Original bytes plus the 'working' file used for extraction and annotation."""
    fmt: str               # sniffed original format
    work_format: str       # pdf | docx | txt
    work_bytes: bytes


def prepare(data: bytes, filename: str) -> Prepared:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise ExtractionError(f"Unsupported file type '{ext or 'none'}'. Supported: PDF, DOCX, DOC, RTF, ODT, TXT, MD and images (OCR).")
    if len(data) == 0:
        raise ExtractionError("The file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise ExtractionError(f"The file is larger than the {settings.max_upload_bytes // (1024*1024)} MB limit.")
    fmt = sniff(data, ext)
    if fmt == "pdf":
        return Prepared(fmt, "pdf", data)
    if fmt == "docx":
        return Prepared(fmt, "docx", data)
    if fmt in ("doc", "rtf", "odt"):
        src_ext = {"doc": ".doc", "rtf": ".rtf", "odt": ".odt"}[fmt]
        return Prepared(fmt, "docx", libreoffice_convert(data, src_ext, "docx"))
    if fmt == "txt":
        return Prepared(fmt, "txt", data)
    if fmt == "image":
        return Prepared(fmt, "pdf", image_to_pdf(data))
    raise ExtractionError("Unsupported file.")


def extract_prepared(p: Prepared) -> Extracted:
    if p.work_format == "pdf":
        e = extract_pdf(p.work_bytes)
    elif p.work_format == "docx":
        e = extract_docx(p.work_bytes, fmt=p.fmt)
    else:
        e = extract_text(p.work_bytes)
    if p.fmt in ("doc", "rtf", "odt"):
        e.converted_from = p.fmt
        e.warnings.append(f"The .{p.fmt} file was converted to Word format with LibreOffice for analysis; "
                          "some complex formatting may differ in the annotated download.")
    if p.fmt == "image":
        e.converted_from = "image"
        e.format = "image"
    if e.word_count > settings.max_words:
        raise ExtractionError(f"The document has {e.word_count:,} words; the limit is {settings.max_words:,}.")
    return e
