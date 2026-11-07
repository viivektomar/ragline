"""Run: .venv/bin/python test_pipeline.py  (no Docling needed)"""
import tempfile
from pathlib import Path

import pymupdf

import pipeline as P


def test():
    tmp = Path(tempfile.mkdtemp())

    # sniff trusts bytes: a PDF named .txt is still a PDF
    fake = tmp / "lies.txt"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Big Heading", fontsize=24)
    for i in range(12):
        page.insert_text((72, 130 + i * 14), f"Body line {i} with ordinary text in it.", fontsize=11)
    doc.save(fake)
    assert P.sniff(fake) == "application/pdf"
    (tmp / "a.md").write_text("# Title\n\nhello")
    assert P.sniff(tmp / "a.md") == "text/markdown"

    # garbage + gate
    assert P.garbage_ratio("normal text") == 0
    assert P.garbage_ratio("��ab") == 0.5
    assert P.nonword_ratio("o r !4;-1i^4/ 4lA /t /'J-'VV ^4-t") > P.MAX_NONWORD  # bad OCR layer
    assert P.nonword_ratio("C Y B E R T R U C K delivered 1,234 cars.") == 0  # letter-spaced caption is fine
    printer_codes = {"chars": 139, "garbage": 0, "nonword": 0.47}  # blank page with GPO codes: too short to judge
    assert not P.is_junk(printer_codes) and P.is_junk({**printer_codes, "chars": 580})
    scanned = {"chars": 0, "image_cov": 0.95}
    plain = {"chars": 900, "image_cov": 0, "garbage": 0, "nonword": 0.1, "invisible": 0, "vector_lines": 0, "two_col": False}
    assert P.route({**plain, **scanned}) == "ocr"
    assert P.route(plain) == "pymupdf"
    assert P.route({**plain, "image_cov": 1.0, "invisible": 1.0}) == "ocr"  # scan with someone else's OCR layer
    assert P.gate([], scanned) == ["empty"]
    assert P.gate([], {"chars": 0, "image_cov": 0.0}) == []  # truly blank page passes

    # batching
    assert list(P.contiguous([1, 2, 3, 7, 8], size=2)) == [[1, 2], [3], [7, 8]]

    # retry: transient errors retried, then succeed
    calls = []
    P.time.sleep = lambda s: None

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError
        return "ok"
    assert P.with_retry(flaky) == "ok" and len(calls) == 3

    # end to end on the born-digital PDF: pymupdf route, heading detected, path carried
    d = P.parse(fake)
    assert d.metadata["pages"][0]["used"] == "pymupdf", d.metadata["pages"]
    assert d.elements[0].element_type == "heading" and d.elements[0].level == 1
    assert d.elements[1].heading_path == ["Big Heading"]
    assert d.markdown.startswith("<!-- page 1 -->\n\n# Big Heading")

    # profile must not glue lines together ("03" + "Financial" -> "03Financial" looked like junk)
    toc = pymupdf.open()
    pg = toc.new_page()
    for i, w in enumerate(["Highlights", "03", "Financial", "Summary", "04", "Operational"] * 8):
        pg.insert_text((72, 60 + i * 14), w)
    assert P.profile(pg)["nonword"] == 0

    # markdown input keeps heading levels
    md = P.parse(tmp / "a.md")
    assert [e.element_type for e in md.elements] == ["heading", "paragraph"]
    print("all checks passed")


if __name__ == "__main__":
    test()
