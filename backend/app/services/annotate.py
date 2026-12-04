"""Produce annotated copies of documents: highlights are written onto a *copy* of the working
file (PDF or DOCX) at the exact character ranges reported by the detector. The original upload
is never modified.
"""
from __future__ import annotations

import copy
import html
import io
import shutil

import pymupdf as fitz

from .extraction import W, XBlock, docx_paragraph_elements, libreoffice_convert, para_runs, run_text

YELLOW = (1.0, 0.93, 0.0)
ORANGE = (1.0, 0.62, 0.1)
VERDICT_LABEL = {
    "likely_ai": "Likely AI-generated", "likely_human": "Likely human-written", "mixed": "Mixed / edited",
    "uncertain": "Inconclusive", "insufficient_text": "Insufficient text", "unsupported_language": "Unsupported language",
}


def highlight_ranges(result: dict, include_uncertain: bool = True) -> dict[str, list[tuple]]:
    """Merge consecutive flagged sentences per block into ranges: block_id -> [(start, end, label, score)]."""
    out: dict[str, list] = {}
    for s in result.get("sentences", []):
        lab = s["label"]
        if lab == "human" or (lab == "uncertain" and not include_uncertain):
            continue
        rs = out.setdefault(s["block_id"], [])
        if rs and rs[-1][2] == lab and s["start"] - rs[-1][1] <= 2:
            st, _, l, sc = rs[-1]
            rs[-1] = (st, s["end"], l, max(sc, s["score"]))
        else:
            rs.append((s["start"], s["end"], lab, s["score"]))
    return out


def _reason(label, score):
    kind = "Elevated AI-text indicators" if label == "ai" else "Uncertain - review recommended"
    return f"{kind} (AI-indicator score {score*100:.0f}/100). Statistical indicator only, not proof of authorship."


def summary_lines(result: dict, name: str) -> list[str]:
    c = result["counts"]
    return [
        f"Document: {name}",
        f"Assessment: {VERDICT_LABEL.get(result['verdict'], result['verdict'])}",
        f"Document AI-indicator score: {result['ai_score']:.0f}/100",
        f"Share of analysed words: AI-indicated {result['ai_fraction']:.0f}% | uncertain {result['uncertain_fraction']:.0f}% | human-indicated {result['human_fraction']:.0f}%",
        f"Words: {result['total_words']:,} total, {result['analysed_words']:,} analysed | flagged sentences: {c['ai_sentences']} AI, {c['uncertain_sentences']} uncertain",
        f"Reliability: {result['reliability']['level']} - {result['reliability']['note']}",
        "Legend: yellow = elevated AI-text indicators; orange = uncertain, needs review; no highlight = likely human or not analysed.",
        result["explanation"],
        f"Detector model version {result.get('model_version')}.",
    ]


# ------------------------------------------------------------------ PDF
def annotate_pdf(work_pdf: bytes, charmaps: dict, result: dict, name: str, include_summary=True,
                 include_uncertain=True) -> bytes:
    doc = fitz.open(stream=work_pdf, filetype="pdf")
    ranges = highlight_ranges(result, include_uncertain)
    page_of = {}
    for bid in ranges:
        if bid.startswith("p") and "-" in bid:
            page_of[bid] = int(bid[1:].split("-")[0])
    for bid, rs in ranges.items():
        cmap = charmaps.get(bid)
        if cmap is None or bid not in page_of:
            continue
        page = doc[page_of[bid]]
        for start, end, lab, score in rs:
            boxes = [b for b in cmap[start:end] if b is not None]
            if not boxes:
                continue
            lines: list[list[float]] = []
            for b in boxes:
                yc = (b[1] + b[3]) / 2
                for L in lines:
                    if abs(((L[1] + L[3]) / 2) - yc) < (L[3] - L[1]) * 0.5 and b[0] >= L[0] - 2:
                        L[0], L[1], L[2], L[3] = min(L[0], b[0]), min(L[1], b[1]), max(L[2], b[2]), max(L[3], b[3])
                        break
                else:
                    lines.append(list(b))
            rects = [fitz.Rect(*L) for L in lines if L[2] > L[0] and L[3] > L[1]]
            if not rects:
                continue
            a = page.add_highlight_annot(rects)
            a.set_colors(stroke=YELLOW if lab == "ai" else ORANGE)
            a.set_info(title="TextLens", content=_reason(lab, score))
            a.update()
    if include_summary:
        _insert_pdf_summary(doc, result, name)
    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out


def _insert_pdf_summary(doc, result, name):
    w, h = (doc[0].rect.width, doc[0].rect.height) if doc.page_count else (595, 842)
    page = doc.new_page(0, width=w, height=h)
    lines = summary_lines(result, name)
    body = "".join(f"<p>{html.escape(l)}</p>" for l in lines[1:])
    htmls = (f"<h2 style='font-family:sans-serif'>AI-writing analysis - annotated copy</h2>"
             f"<p style='font-family:sans-serif;color:#555'>{html.escape(lines[0])}</p>"
             f"<div style='font-family:sans-serif;font-size:10pt'>{body}</div>"
             "<p style='font-family:sans-serif;font-size:9pt;color:#666'>The following pages are the original document. "
             "Highlights were added by TextLens; the wording is unchanged.</p>")
    page.insert_htmlbox(fitz.Rect(48, 48, w - 48, h - 48), htmls)


def render_page_png(pdf_bytes: bytes, pno: int, zoom: float = 1.5) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if pno < 0 or pno >= doc.page_count:
        raise IndexError("page out of range")
    zoom = max(0.5, min(zoom, 3.0))
    pix = doc[pno].get_pixmap(matrix=fitz.Matrix(zoom, zoom), annots=True)
    return pix.tobytes("png")


# ------------------------------------------------------------------ DOCX
def _split_run(r, k: int):
    """Split run r at char offset k; returns the new right-hand run."""
    rpr = r.find(W + "rPr")
    children = [c for c in r if c.tag != W + "rPr"]
    new = copy.deepcopy(r)
    for c in list(new):
        if c.tag != W + "rPr":
            new.remove(c)
    pos = 0
    for c in children:
        t = run_text_child(c)
        L = len(t)
        if pos >= k:
            r.remove(c)
            new.append(c)
        elif pos + L > k:
            cut = k - pos
            c.text, rest = t[:cut], t[cut:]
            c.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            nt = copy.deepcopy(c)
            nt.text = rest
            new.append(nt)
        pos += L
    r.addnext(new)
    return new


def run_text_child(c):
    tag = c.tag
    if tag == W + "t":
        return c.text or ""
    if tag in (W + "tab", W + "br", W + "cr", W + "noBreakHyphen"):
        return "x"
    return ""


def _mark_run(r, label):
    from lxml import etree
    rpr = r.find(W + "rPr")
    if rpr is None:
        rpr = etree.SubElement(r, W + "rPr")
        r.remove(rpr)
        r.insert(0, rpr)
    for old in rpr.findall(W + "highlight") + rpr.findall(W + "shd"):
        rpr.remove(old)
    if label == "ai":
        el = etree.SubElement(rpr, W + "highlight")
        el.set(W + "val", "yellow")
    else:
        el = etree.SubElement(rpr, W + "shd")
        el.set(W + "val", "clear"); el.set(W + "color", "auto"); el.set(W + "fill", "FFC56E")


def highlight_paragraph(p, ranges):
    """Apply highlight ranges [(start,end,label,score)] to w:p element p."""
    marked = []
    for start, end, label, score in ranges:
        runs = para_runs(p)
        pos = 0
        for r in runs:
            t = run_text(r)
            L = len(t)
            rs, re_ = pos, pos + L
            pos = re_
            if re_ <= start or rs >= end or L == 0:
                continue
            target = r
            if start > rs:
                target = _split_run(r, start - rs)
                rs = start
            if end < re_:
                _split_run(target, end - rs)
            _mark_run(target, label)
            marked.append((target, label, score))
    return marked


def annotate_docx(work_docx: bytes, blocks: list[XBlock], result: dict, name: str, include_summary=True,
                  include_uncertain=True, add_comments=True) -> bytes:
    import docx

    d = docx.Document(io.BytesIO(work_docx))
    ranges = highlight_ranges(result, include_uncertain)
    loc = {b.id: b.loc for b in blocks}
    parts = {pn: list(root.iter(W + "p")) for pn, root in docx_paragraph_elements(d)}
    commented = 0
    for bid, rs in ranges.items():
        L = loc.get(bid)
        if not L:
            continue
        plist = parts.get(L["part"])
        if not plist or L["p"] >= len(plist):
            continue
        marked = highlight_paragraph(plist[L["p"]], rs)
        if add_comments and marked and L["part"] == "body" and commented < 300:
            try:
                from docx.text.run import Run
                from docx.text.paragraph import Paragraph
                par = Paragraph(plist[L["p"]], d.part)
                runs = [Run(m[0], par) for m in marked]
                lab, sc = marked[0][1], max(m[2] for m in marked)
                d.add_comment(runs, text=_reason(lab, sc), author="TextLens", initials="TL")
                commented += 1
            except Exception:
                add_comments = False  # comments unsupported for this file; highlights still applied
    for part_root in [r for pn, r in docx_paragraph_elements(d) if pn != "body"]:
        _sync_part(d, part_root)
    if include_summary:
        _insert_docx_summary(d, result, name)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _sync_part(d, root):
    """Footnote/endnote parts without a python-docx element class are edited as parsed XML;
    write the edited XML back into the part before saving."""
    from lxml import etree
    for rel in d.part.rels.values():
        tp = getattr(rel, "target_part", None)
        if tp is not None and getattr(tp, "_tl_element", None) is root:
            tp._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _insert_docx_summary(d, result, name):
    from docx.enum.text import WD_BREAK
    body = d.element.body
    first = None
    for el in body:
        if el.tag in (W + "p", W + "tbl"):
            first = el
            break
    lines = summary_lines(result, name)
    new = d.add_paragraph("AI-writing analysis - annotated copy")
    try:
        new.style = d.styles["Title"]
    except KeyError:
        pass
    added = [new]
    for l in lines:
        added.append(d.add_paragraph(l))
    note = d.add_paragraph("The original document follows. Highlights and comments were added by TextLens; the wording is unchanged.")
    note.runs[0].add_break(WD_BREAK.PAGE)
    added.append(note)
    for p in added:
        el = p._p
        body.remove(el)
        if first is not None:
            first.addprevious(el)
        else:
            body.append(el)


def blocks_to_docx(blocks: list[XBlock], title: str | None = None) -> bytes:
    """Create a clean DOCX from text blocks (used for pasted text, TXT, and humanizer output)."""
    import docx

    d = docx.Document()
    if title:
        d.core_properties.title = title
    for b in blocks:
        if b.kind == "heading":
            d.add_heading(b.text, level=2)
        elif b.kind == "list_item":
            d.add_paragraph(b.text, style="List Bullet" if not b.text[:1].isdigit() else "List Number")
        else:
            d.add_paragraph(b.text)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def text_docx_with_locs(blocks: list[XBlock]) -> tuple[bytes, list[XBlock]]:
    """DOCX built from blocks, plus blocks re-pointed at their new paragraph positions."""
    data = blocks_to_docx(blocks)
    import docx
    d = docx.Document(io.BytesIO(data))
    plist = list(d.element.body.iter(W + "p"))
    out, j = [], 0
    from .extraction import para_text
    for b in blocks:
        while j < len(plist) and para_text(plist[j]) != b.text:
            j += 1
        out.append(XBlock(id=b.id, text=b.text, kind=b.kind, loc={"part": "body", "p": j}))
        j += 1
    return data, out


def html_pdf(blocks: list[XBlock], result: dict | None, name: str) -> bytes:
    """PDF rendered from blocks with <mark> highlights (used when no layout source exists)."""
    ranges = highlight_ranges(result) if result else {}
    parts = []
    for b in blocks:
        t = b.text
        rs = sorted(ranges.get(b.id, []))
        segs, pos = [], 0
        for s, e, lab, sc in rs:
            segs.append(html.escape(t[pos:s]))
            color = "#ffec00" if lab == "ai" else "#ffb347"
            segs.append(f"<span style='background-color:{color}'>{html.escape(t[s:e])}</span>")
            pos = e
        segs.append(html.escape(t[pos:]))
        inner = "".join(segs)
        if b.kind == "heading":
            parts.append(f"<h3>{inner}</h3>")
        elif b.kind == "list_item":
            parts.append(f"<p style='margin-left:18px'>{inner}</p>")
        else:
            parts.append(f"<p>{inner}</p>")
    head = ""
    if result:
        head = "<h2>AI-writing analysis - annotated copy</h2>" + "".join(
            f"<p style='font-size:9pt'>{html.escape(l)}</p>" for l in summary_lines(result, name)) + "<hr/>"
    story = fitz.Story(html=f"<body style='font-family:serif;font-size:11pt'>{head}{''.join(parts)}</body>")
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (56, 56, -56, -56)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def docx_to_pdf(docx_bytes: bytes) -> bytes | None:
    from ..config import settings
    if not (settings.soffice_path or shutil.which("soffice") or shutil.which("libreoffice")):
        return None
    return libreoffice_convert(docx_bytes, ".docx", "pdf")
