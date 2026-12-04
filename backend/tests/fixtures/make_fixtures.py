"""Generate test documents (run once; outputs are committed). Requires pandoc + LibreOffice."""
import json
import subprocess
import tempfile
from pathlib import Path

import pymupdf as fitz

HERE = Path(__file__).parent
OUT = HERE / "files"
OUT.mkdir(exist_ok=True)
S = json.load(open(HERE / "samples.json"))["samples"]


def paras(t):
    ps = [p.strip() for p in t.split("\n\n") if p.strip()]
    if len(ps) == 1:  # split long single paragraph into ~3 parts at sentence boundaries
        import re
        ss = re.split(r"(?<=[.!?])\s+", ps[0])
        k = max(1, len(ss) // 3)
        ps = [" ".join(ss[i:i + k]) for i in range(0, len(ss), k)]
    return ps


h, a = paras(S[0]["human"]), paras(S[0]["ai"])
h2 = paras(S[1]["human"])
md = ["# Coursework essay", "", "## Introduction", ""]
md += [p + "\n" for p in h[:3]]
md += ["## Discussion", ""]
md += [p + "\n" for p in a[:4]]
md += ["Key points from the reading[^1]:", "", "- Training load must be balanced with adequate recovery between competitions.",
       "- Mental health support should be available to every athlete in a professional team.", ""]
md += ["| Aspect | Observation |", "|---|---|",
       "| Physical | Elite athletes often train for more than thirty hours per week during the season. |",
       "| Mental | Pressure from sponsors and the media can affect confidence and performance. |", ""]
md += ["## Conclusion", ""] + [p + "\n" for p in h2[:3]]
md += ["", "[^1]: Lecture notes, week 4, cited for illustration only."]
(OUT / "mixed.md").write_text("\n".join(md), encoding="utf-8")
subprocess.run(["pandoc", str(OUT / "mixed.md"), "-o", str(OUT / "mixed.docx")], check=True)
(OUT / "mixed.txt").write_text("\n\n".join(h[:3] + a[:4] + h2[:3]), encoding="utf-8")
with tempfile.TemporaryDirectory() as td:
    for fmt, name in [("pdf", "mixed.pdf"), ("doc", "mixed.doc"), ("rtf", "mixed.rtf"), ("odt", "mixed.odt")]:
        subprocess.run(["soffice", "--headless", f"-env:UserInstallation=file://{td}/p", "--convert-to", fmt,
                        "--outdir", td, str(OUT / "mixed.docx")], check=True, capture_output=True, timeout=180)
        (OUT / name).write_bytes((Path(td) / f"mixed.{fmt}").read_bytes())

# scanned PDF: rasterise each page, rebuild an image-only PDF
src = fitz.open(OUT / "mixed.pdf")
scan = fitz.open()
for i, page in enumerate(src):
    pix = page.get_pixmap(dpi=200, colorspace=fitz.csGRAY)
    if i == 0:
        (OUT / "scan.png").write_bytes(pix.tobytes("png"))
    p = scan.new_page(width=page.rect.width, height=page.rect.height)
    p.insert_image(p.rect, stream=pix.tobytes("jpeg", jpg_quality=75))
scan.save(OUT / "scanned.pdf")

# broken / hostile inputs
(OUT / "corrupt.pdf").write_bytes(b"%PDF-1.7\n1 0 obj << /Type /Catalog >>\n" + bytes(range(256)) * 20)
(OUT / "fake.docx").write_bytes(b"This is plain text pretending to be a Word document.")
(OUT / "empty.txt").write_bytes(b"")
(OUT / "binary.txt").write_bytes(b"\x00\x01\x02" * 1000)
enc = fitz.open(OUT / "mixed.pdf")
enc.save(OUT / "encrypted.pdf", encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
(OUT / "script.exe").write_bytes(b"MZ\x90\x00")
print("fixtures written:", sorted(p.name for p in OUT.iterdir()))
