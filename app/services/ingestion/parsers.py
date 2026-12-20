"""Turn each supported format into headings, body text and indivisible table rows."""

import re
from collections.abc import Iterator
from io import BytesIO
from pathlib import PurePosixPath

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, Tag
from markdown_it import MarkdownIt
from pypdf import PdfReader

from app.models.errors import ServiceError
from app.services.ingestion.chunker import Block, Passage, chunk

MEDIA = {
    ".pdf": {"application/pdf"},
    ".md": {"text/markdown", "text/plain"},
    ".markdown": {"text/markdown", "text/plain"},
    ".html": {"text/html"},
    ".htm": {"text/html"},
}
HTML_START = re.compile(
    r"^\s*(?:<!--.*?-->\s*)*<(?:!doctype\s+html|html|head|body|main|article|section|"
    r"div|h[1-6]|p|table|ul|ol)\b",
    re.I | re.S,
)
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+[A-Z]")
FAULT_ROW = re.compile(r"^[A-Z]{1,6}-\d+[A-Z]?\b")
HEADINGS = {f"h{i}" for i in range(1, 7)}


def source_key(filename: str) -> str:
    if (
        not filename
        or len(filename) > 180
        or not filename.isprintable()
        or "/" in filename
        or "\\" in filename
        or not PurePosixPath(filename).stem.strip(". ")
    ):
        raise ServiceError(422, "invalid_filename", "Use a short filename without a directory.")
    return PurePosixPath(filename).stem.strip().casefold()


def _markup(html: str) -> Iterator[Block]:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup.find_all(["head", "script", "style", "template", "noscript"]):
        element.decompose()

    def visit(node: Tag | NavigableString) -> Iterator[Block]:
        if isinstance(node, NavigableString):
            if not isinstance(node, Comment) and node.strip():
                yield Block(node.strip())
        elif node.name in HEADINGS:
            yield Block(node.get_text(" ", strip=True), level=int(node.name[1]))
        elif node.name == "tr":
            cells = node.find_all(["th", "td"])
            if any(cell.name == "td" for cell in cells):
                yield Block(" | ".join(c.get_text(" ", strip=True) for c in cells), row=True)
        elif node.name in ("p", "pre", "dt", "dd", "li", "blockquote") and not node.find(
            [*HEADINGS, "table", "ol", "ul"]
        ):
            yield Block(node.get_text(" ", strip=True))
        else:
            for child in node.children:
                if isinstance(child, Tag | NavigableString):
                    yield from visit(child)

    yield from visit(soup.body or soup)


def _pdf(data: bytes) -> Iterator[Block]:
    try:
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted or len(reader.pages) > 250:
            raise ServiceError(422, "invalid_pdf", "Supply an unencrypted PDF up to 250 pages.")
        for page, source in enumerate(reader.pages, 1):
            for raw in source.extract_text().splitlines():
                line = raw.strip()
                number = NUMBERED.match(line)
                if FAULT_ROW.match(line) or "|" in line:
                    yield Block(line, page, row=True)
                elif number and len(line) <= 100:
                    yield Block(line, page, number[1].count(".") + 1)
                elif line.isupper() and len(line) <= 70:
                    yield Block(line, page, level=1)
                else:
                    yield Block(line, page)
    except ServiceError:
        raise
    except Exception as exc:
        # pypdf may also raise built-in exceptions for malformed object graphs.
        raise ServiceError(422, "invalid_pdf", "Cannot read this PDF.") from exc


def parse(filename: str, media_type: str, data: bytes) -> list[Passage]:
    source_key(filename)
    suffix = PurePosixPath(filename).suffix.lower()
    mime = media_type.partition(";")[0].strip().lower()
    if mime not in MEDIA.get(suffix, set()):
        raise ServiceError(415, "unsupported_media", "Check the file extension and media type.")
    if not data.strip():
        raise ServiceError(422, "empty_document", "The file is empty.")
    if suffix == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise ServiceError(415, "unsupported_media", "Missing PDF signature.")
        return chunk(_pdf(data))
    if data.startswith((b"MZ", b"PK\x03\x04", b"%PDF-", b"\x7fELF")):
        raise ServiceError(415, "unsupported_media", "Binary signature in a text file.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ServiceError(415, "unsupported_media", "Text files must be UTF-8.") from exc
    if re.search(r"[\x00-\x08\x0b\x0e-\x1f]", text):
        raise ServiceError(415, "unsupported_media", "Binary content in a text file.")
    is_html = mime == "text/html"
    if bool(HTML_START.match(text)) != is_html:
        raise ServiceError(415, "unsupported_media", "Markup does not match the declared type.")
    if not is_html:
        text = MarkdownIt("commonmark", {"html": False}).enable("table").render(text)
    try:
        return chunk(_markup(text))
    except RecursionError as exc:
        raise ServiceError(422, "invalid_text", "Markup is nested too deeply.") from exc
