"""File type from the bytes, not the extension."""
import zipfile
from pathlib import Path

MAGIC = [
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
]
OOXML = {
    "word/": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "ppt/": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xl/": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def sniff(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(2048)
    for sig, mime in MAGIC:
        if head.startswith(sig):
            return mime
    if b"%PDF-" in head[:1024]:  # spec allows junk before the header
        return "application/pdf"
    if head.startswith(b"PK\x03\x04"):  # docx/pptx/xlsx are all zips; look inside
        names = zipfile.ZipFile(path).namelist()
        return next((m for p, m in OOXML.items() if any(n.startswith(p) for n in names)), "application/zip")
    if b"\x00" in head:
        return "application/octet-stream"
    if head.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        return "text/html"
    # bytes can't tell markdown from plain text: the one place the extension decides
    return "text/markdown" if path.suffix.lower() in (".md", ".markdown") else "text/plain"
