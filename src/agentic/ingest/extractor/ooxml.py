"""Prepare an uploaded Office Open XML file (docx, pptx) for LibreOffice.

LibreOffice fetches the targets of a document's external relationships while
it converts it (a linked image, an attached template, a linked
sub-document): it sends requests to whatever URL the document names, from
the server. ``strip_external_relationships`` removes every relationship
with ``TargetMode="External"`` from the package first, so the conversion
has nothing to fetch. A link that pointed outside the document then shows
as missing (a hyperlink keeps its text, a linked image is left out).

This covers relationships only. ``converter_env`` is a second layer: it
points LibreOffice's proxy settings at a closed local port, so a fetch that
some other part of a document asks for fails (checked with LibreOffice
24.2: no request reached the target). Where the deployment allows it, also
run the converter without network access.
"""

from __future__ import annotations

import copy
import io
import logging
import os
import zipfile
import zlib
from xml.etree import ElementTree

logger = logging.getLogger(__name__)

_RELATIONSHIPS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
# A relationships part is a short list; anything this large is not one.
_MAX_RELS_BYTES = 8 * 1024 * 1024
# The whole package, unpacked. The rewritten copy is built in memory, so a
# small zip that unpacks to gigabytes (a "zip bomb") must stop here.
_MAX_UNPACKED_BYTES = 512 * 1024 * 1024
_COPY_CHUNK = 1024 * 1024


# Port 9 (discard) on loopback: nothing listens there, so a connection is
# refused at once instead of hanging.
_DEAD_PROXY = "http://127.0.0.1:9"
_PROXY_VARS = (
    "http_proxy",
    "https_proxy",
    "ftp_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "FTP_PROXY",
    "ALL_PROXY",
)


def converter_env() -> dict[str, str]:
    """The environment for a LibreOffice conversion: the process's own, with
    every proxy variable set to a closed local port and no proxy exceptions,
    so the converter's http, https and ftp fetches fail."""
    env = dict(os.environ)
    for name in _PROXY_VARS:
        env[name] = _DEAD_PROXY
    env.pop("no_proxy", None)
    env.pop("NO_PROXY", None)
    return env


class NotAnOfficePackageError(ValueError):
    """The bytes are not an Office Open XML (zip) package."""


def _strip_rels(data: bytes, name: str) -> tuple[bytes, int]:
    if len(data) > _MAX_RELS_BYTES:
        raise NotAnOfficePackageError(f"{name} is too large for a relationships part")
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        # A relationships part never needs a DTD; refuse rather than parse one.
        raise NotAnOfficePackageError(f"{name} declares a DTD")
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as e:
        raise NotAnOfficePackageError(f"{name} is not valid XML") from e
    removed = 0
    for rel in list(root):
        if rel.get("TargetMode", "").strip().lower() == "external":
            root.remove(rel)
            removed += 1
    if not removed:
        return data, 0
    ElementTree.register_namespace("", _RELATIONSHIPS_NS)
    out = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
    return out, removed


def strip_external_relationships(data: bytes) -> bytes:
    """``data`` (a docx/pptx/xlsx package) with every external relationship
    removed. Every other part is copied unchanged.

    Raises:
        NotAnOfficePackageError: ``data`` is not a zip package, one of its
            relationships parts cannot be read, or the package unpacks to
            more than 512 MiB. LibreOffice detects a file's
            format from its content, so a file that is not a package (an
            HTML or RTF file named .docx, say) is refused instead of passed
            on: those formats can fetch URLs too.
    """
    try:
        source = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise NotAnOfficePackageError("not an Office Open XML package") from e
    try:
        out, removed = _rewrite(source)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as e:
        # A damaged or encrypted entry (RuntimeError: zipfile's
        # "password required").
        raise NotAnOfficePackageError("damaged Office Open XML package") from e
    finally:
        source.close()
    if removed:
        logger.info("Removed %d external relationship(s) before conversion", removed)
    return out


def _rewrite(source: zipfile.ZipFile) -> tuple[bytes, int]:
    removed = 0
    unpacked = 0
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as target:
        for info in source.infolist():
            if info.filename.lower().endswith(".rels"):
                # Read one byte past the cap, so a part over it is seen
                # without unpacking the rest.
                with source.open(info) as part:
                    content = part.read(_MAX_RELS_BYTES + 1)
                unpacked += len(content)
                content, n = _strip_rels(content, info.filename)
                removed += n
                target.writestr(info, content, compress_type=info.compress_type)
                continue
            # Every other part is copied in chunks, counting what it really
            # unpacks to (the size a zip declares for an entry can lie).
            # A copy of the entry's header: ZipFile.open(..., "w") resets
            # its sizes and CRC, and the source entry must keep them. No
            # zip64 is needed: the cap is far below its 2 GiB limit.
            with source.open(info) as part, target.open(copy.copy(info), "w") as dest:
                while chunk := part.read(_COPY_CHUNK):
                    unpacked += len(chunk)
                    if unpacked > _MAX_UNPACKED_BYTES:
                        raise NotAnOfficePackageError(
                            "the package is too large when unpacked"
                        )
                    dest.write(chunk)
        if unpacked > _MAX_UNPACKED_BYTES:
            raise NotAnOfficePackageError("the package is too large when unpacked")
    return out.getvalue(), removed
