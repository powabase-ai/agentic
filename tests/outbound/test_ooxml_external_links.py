"""Uploaded docx/pptx files lose their external relationships before
LibreOffice converts them, and the converter runs with a dead proxy, so it
fetches nothing a document names."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest

from agentic.ingest.extractor.base import ExtractionError
from agentic.ingest.extractor.docx import DocxExtractor
from agentic.ingest.extractor.ooxml import (
    NotAnOfficePackageError,
    converter_env,
    strip_external_relationships,
)
from agentic.ingest.extractor.pptx import PptxExtractor

_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_IMAGE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
_LINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
_CT = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Default Extension="png" ContentType="image/png"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    "</Types>"
)
_ROOT_RELS = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{_REL_NS}">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
    "</Relationships>"
)
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0000003010100c9fe92ef0000000049454e44ae426082"
)


def _doc_xml(link_id: str = "rId5") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        "<w:body><w:p><w:r><w:t>hello</w:t></w:r></w:p><w:p><w:r><w:drawing>"
        '<wp:inline><wp:extent cx="952500" cy="952500"/><wp:docPr id="1" name="P"/>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic><pic:nvPicPr><pic:cNvPr id="1" name="x"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:link="{link_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="952500" cy="952500"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        "</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p></w:body></w:document>"
    )


def _docx(url: str, mode: str = 'TargetMode="External"') -> bytes:
    doc_rels = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{_REL_NS}">'
        f'<Relationship Id="rId5" Type="{_IMAGE}" Target="{url}" {mode}/>'
        f'<Relationship Id="rId6" Type="{_LINK}" Target="{url}" TargetMode="External"/>'
        f'<Relationship Id="rId7" Type="{_IMAGE}" Target="media/image1.png"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CT)
        z.writestr("_rels/.rels", _ROOT_RELS)
        z.writestr("word/document.xml", _doc_xml())
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        z.writestr("word/media/image1.png", _PNG)
    return buf.getvalue()


def _rels_of(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {n: z.read(n) for n in z.namelist() if n.endswith(".rels")}


@pytest.mark.parametrize(
    "mode",
    ['TargetMode="External"', 'TargetMode="external"', "TargetMode=' External '"],
)
def test_external_relationships_are_removed(mode):
    data = strip_external_relationships(_docx("http://10.0.0.1/secret.png", mode))
    rels = _rels_of(data)["word/_rels/document.xml.rels"]
    assert b"10.0.0.1" not in rels
    assert b"External" not in rels and b"external" not in rels
    assert b'Target="media/image1.png"' in rels  # internal parts stay


def test_other_parts_are_copied_unchanged():
    original = _docx("http://10.0.0.1/x")
    stripped = strip_external_relationships(original)
    with (
        zipfile.ZipFile(io.BytesIO(original)) as a,
        zipfile.ZipFile(io.BytesIO(stripped)) as b,
    ):
        assert a.namelist() == b.namelist()
        for name in a.namelist():
            if not name.endswith(".rels"):
                assert a.read(name) == b.read(name), name


def test_package_without_external_links_is_unchanged_inside():
    original = _docx("media/other.png", mode="")
    stripped = strip_external_relationships(original)
    assert (
        _rels_of(stripped)["word/_rels/document.xml.rels"].count(b"Relationship ") == 2
    )


@pytest.mark.parametrize(
    "data", [b"", b"not a zip", b"<html><img src='http://10.0.0.1/'></html>"]
)
def test_non_package_is_refused(data):
    with pytest.raises(NotAnOfficePackageError):
        strip_external_relationships(data)


def test_relationships_with_a_dtd_are_refused():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "b">]><Relationships/>',
        )
    with pytest.raises(NotAnOfficePackageError):
        strip_external_relationships(buf.getvalue())


def test_converter_env_points_every_proxy_at_a_closed_port(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("HTTPS_PROXY", "http://corp-proxy:3128")
    env = converter_env()
    assert "NO_PROXY" not in env and "no_proxy" not in env
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        assert env[name] == "http://127.0.0.1:9"


@pytest.mark.parametrize(
    "extractor, suffix", [(DocxExtractor(), "docx"), (PptxExtractor(), "pptx")]
)
def test_converter_gets_the_stripped_file_and_the_dead_proxy(extractor, suffix):
    seen = {}

    def fake_run(cmd, **kwargs):
        path = cmd[-1]
        with open(path, "rb") as f:
            seen["rels"] = _rels_of(f.read())
        seen["env"] = kwargs.get("env")
        with open(os.path.join(os.path.dirname(path), "input.pdf"), "wb") as f:
            f.write(b"%PDF-1.4")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    with patch("subprocess.run", fake_run):
        extractor._convert_to_pdf(_docx("http://10.0.0.1/secret.png"))
    assert all(b"10.0.0.1" not in r for r in seen["rels"].values())
    assert seen["env"]["http_proxy"] == "http://127.0.0.1:9"


def test_converter_refuses_a_file_that_is_not_a_package():
    with patch("subprocess.run") as run:
        with pytest.raises(ExtractionError, match="Not a valid DOCX file"):
            DocxExtractor()._convert_to_pdf(b"<html><img src='http://x/'></html>")
    run.assert_not_called()


@pytest.mark.skipif(shutil.which("libreoffice") is None, reason="needs LibreOffice")
@pytest.mark.timeout(180)
def test_libreoffice_fetches_nothing(tmp_path):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _any(self):
            hits.append((self.command, self.path))
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(_PNG)))
            self.end_headers()
            self.wfile.write(_PNG)

        do_GET = do_HEAD = do_OPTIONS = do_PROPFIND = _any

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/internal/secret.png"
        pdf = DocxExtractor()._convert_to_pdf(_docx(url))
        assert pdf.startswith(b"%PDF")
        assert hits == []
    finally:
        srv.shutdown()
        srv.server_close()


def _zip(entries: dict[str, bytes], compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_a_package_that_unpacks_too_large_is_refused(monkeypatch):
    from agentic.ingest.extractor import ooxml

    monkeypatch.setattr(ooxml, "_MAX_UNPACKED_BYTES", 64 * 1024)
    monkeypatch.setattr(ooxml, "_COPY_CHUNK", 4 * 1024)
    # 1 MiB of zeros deflates to about 1 KiB: a small upload, a large unpack.
    data = _zip(
        {
            "[Content_Types].xml": _CT.encode(),
            "word/media/big.bin": b"\0" * (1024 * 1024),
        }
    )
    assert len(data) < 64 * 1024
    with pytest.raises(NotAnOfficePackageError, match="too large when unpacked"):
        strip_external_relationships(data)


def test_an_oversized_relationships_part_is_refused_without_unpacking_it(monkeypatch):
    from agentic.ingest.extractor import ooxml

    monkeypatch.setattr(ooxml, "_MAX_RELS_BYTES", 1024)
    data = _zip({"_rels/.rels": b" " * (1024 * 1024)})
    with pytest.raises(
        NotAnOfficePackageError, match="too large for a relationships part"
    ):
        strip_external_relationships(data)


def test_a_damaged_entry_is_refused_as_not_a_package():
    data = bytearray(
        _zip({"[Content_Types].xml": _CT.encode(), "word/document.xml": b"x" * 5000})
    )
    # Corrupt the compressed bytes of the second entry (after its local header).
    start = data.find(b"word/document.xml") + len("word/document.xml")
    for i in range(start + 10, start + 40):
        data[i] ^= 0xFF
    with pytest.raises(NotAnOfficePackageError):
        strip_external_relationships(bytes(data))


def test_copied_parts_keep_their_bytes_and_compression():
    entries = {
        "[Content_Types].xml": _CT.encode(),
        "word/media/a.png": _PNG,
        "word/document.xml": b"<x/>" * 2000,
    }
    stored = io.BytesIO()
    with zipfile.ZipFile(stored, "w") as z:
        z.writestr(
            "[Content_Types].xml", entries["[Content_Types].xml"], zipfile.ZIP_DEFLATED
        )
        z.writestr("word/media/a.png", entries["word/media/a.png"], zipfile.ZIP_STORED)
        z.writestr(
            "word/document.xml", entries["word/document.xml"], zipfile.ZIP_DEFLATED
        )
    out = strip_external_relationships(stored.getvalue())
    with zipfile.ZipFile(io.BytesIO(out)) as z:
        assert z.testzip() is None
        for name, data in entries.items():
            assert z.read(name) == data
        assert z.getinfo("word/media/a.png").compress_type == zipfile.ZIP_STORED
        assert z.getinfo("word/document.xml").compress_type == zipfile.ZIP_DEFLATED
