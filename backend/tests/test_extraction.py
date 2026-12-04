import pytest

from app.services.extraction import ExtractionError, extract_prepared, prepare
from conftest import FILES


@pytest.mark.parametrize("name,fmt", [("mixed.docx", "docx"), ("mixed.pdf", "pdf"), ("mixed.txt", "txt"),
                                      ("mixed.doc", "doc"), ("mixed.rtf", "rtf"), ("mixed.odt", "odt")])
def test_formats_extract_structure(name, fmt):
    p = prepare((FILES / name).read_bytes(), name)
    e = extract_prepared(p)
    assert p.fmt == fmt
    assert e.word_count > 800
    kinds = {b.kind for b in e.blocks}
    assert "paragraph" in kinds
    if fmt in ("docx", "doc", "rtf", "odt"):
        assert {"heading", "list_item", "table_cell"} <= kinds
        assert "footnote" in kinds or fmt != "docx"


def test_pdf_headings_and_charmap():
    p = prepare((FILES / "mixed.pdf").read_bytes(), "mixed.pdf")
    e = extract_prepared(p)
    assert any(b.kind == "heading" for b in e.blocks)
    for b in e.blocks:
        assert len(e.charmaps[b.id]) == len(b.text)


def test_scanned_pdf_uses_ocr():
    p = prepare((FILES / "scanned.pdf").read_bytes(), "scanned.pdf")
    e = extract_prepared(p)
    assert e.ocr_pages
    assert any("OCR" in w for w in e.warnings)
    assert e.word_count > 500
    assert all(b.ocr for b in e.blocks)


def test_image_ocr():
    p = prepare((FILES / "scan.png").read_bytes(), "scan.png")
    e = extract_prepared(p)
    assert e.format == "image" and e.word_count > 100


@pytest.mark.parametrize("name,msg", [
    ("corrupt.pdf", "corrupt"), ("fake.docx", "not a valid"), ("empty.txt", "empty"), ("binary.txt", "binary"),
    ("encrypted.pdf", "password"), ("script.exe", "Unsupported"),
])
def test_bad_files_explained(name, msg):
    with pytest.raises(ExtractionError) as ei:
        extract_prepared(prepare((FILES / name).read_bytes(), name))
    assert msg.lower() in str(ei.value).lower()


def test_size_limit():
    with pytest.raises(ExtractionError, match="larger"):
        prepare(b"a" * (26 * 1024 * 1024), "big.txt")


def test_zip_bomb_rejected():
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", "<a/>")
        z.writestr("big.bin", b"\0" * (300 * 1024 * 1024))
    with pytest.raises(ExtractionError, match="large"):
        prepare(buf.getvalue(), "bomb.docx")
