from hashlib import sha256
from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import ContentStream, DictionaryObject, NameObject

from app.models.errors import ServiceError
from app.services.ingestion.chunker import OVERLAP, TOKEN_CAP, Block, chunk
from app.services.ingestion.parsers import parse

MARKDOWN = b"""# 4 Troubleshooting
## 4.2 Drive faults

| Code | Meaning | Action |
| --- | --- | --- |
| E-214 | Encoder missing | File a ticket |
| E-241 | Map expired | Request a map |
"""
HTML = b"""<!doctype html><html><head><title>Ignore</title></head>
<body><h1>4 Troubleshooting</h1><h2>4.2 Drive faults</h2>
<script>ignore()</script><table><tr><th>Code</th><th>Meaning</th><th>Action</th></tr>
<tr><td>E-214</td><td>Encoder missing</td><td>File a ticket</td></tr>
<tr><td>E-241</td><td>Map expired</td><td>Request a map</td></tr></table></body></html>"""


def pdf_fixture() -> bytes:
    output = BytesIO()
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for rows in [
        ["4 Troubleshooting", "4.2 Drive faults", "E-214 | Encoder missing | File a ticket"],
        ["E-241 | Map expired | Request a map"],
    ]:
        page = writer.add_blank_page(width=600, height=800)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = ContentStream(None, writer)
        content = "BT /F1 12 Tf 40 720 Td " + " ".join(f"({r}) Tj 0 -18 Td" for r in rows) + " ET"
        stream.set_data(content.encode())
        page.replace_contents(stream)
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize(
    ("name", "mime", "data", "last_page"),
    [
        ("rover.md", "text/markdown", MARKDOWN, 1),
        ("rover.html", "text/html; charset=UTF-8", HTML, 1),
        ("rover.pdf", "application/pdf", pdf_fixture(), 2),
    ],
)
def test_citations_and_rows(name: str, mime: str, data: bytes, last_page: int) -> None:
    passages = parse(name, mime, data)
    assert [p.text for p in passages] == [
        "E-214 | Encoder missing | File a ticket",
        "E-241 | Map expired | Request a map",
    ]
    assert [p.page for p in passages] == [1, last_page]
    assert {p.section_path for p in passages} == {"4 Troubleshooting > 4.2 Drive faults"}
    for passage in passages:
        assert passage.content_hash == sha256(passage.text.encode()).hexdigest()
        assert passage.token_count == len(passage.text.split())


def test_windows_never_cross_section_boundaries() -> None:
    text = " ".join(str(i) for i in range(TOKEN_CAP + 10))
    a, b, c = chunk([Block("Drive", level=1), Block(text), Block("Other", level=1), Block("end")])
    assert a.token_count == TOKEN_CAP and b.token_count == OVERLAP + 10
    assert a.text.split()[-OVERLAP:] == b.text.split()[:OVERLAP]
    assert (c.section_path, c.text) == ("Other", "end")


@pytest.mark.parametrize(
    ("filename", "mime", "data", "code"),
    [
        ("x.md", "text/markdown", b"MZabc", "unsupported_media"),
        ("x.pdf", "application/pdf", b"MZabc", "unsupported_media"),
        ("x.html", "text/html", b"markdown", "unsupported_media"),
        ("x.md", "text/plain", b"\xff", "unsupported_media"),
        ("x.md", "text/plain", b"hi\x00there", "unsupported_media"),
        ("x.md", "text/plain", b"# Only a heading", "empty_document"),
        ("x.md", "text/plain", b"   ", "empty_document"),
        ("x.md", "text/markdown", HTML, "unsupported_media"),
        ("../x.md", "text/plain", b"test", "invalid_filename"),
        ("bad.pdf", "application/pdf", b"%PDF-1.5\ninvalid", "invalid_pdf"),
    ],
)
def test_invalid_input(filename: str, mime: str, data: bytes, code: str) -> None:
    with pytest.raises(ServiceError) as caught:
        parse(filename, mime, data)
    assert caught.value.code == code


def test_oversized_table_row_is_never_truncated() -> None:
    with pytest.raises(ServiceError, match="table row"):
        chunk([Block("word " * (TOKEN_CAP + 1), row=True)])
