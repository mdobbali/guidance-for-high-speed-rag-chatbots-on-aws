"""Load documents, chunk them by section, embed and store them."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from .audit import AuditLog
from .chunking import Page, chunk_pages
from .embeddings import Embedder
from .store import DocumentMeta, Store


def load_pages(data: bytes, filename: str) -> list[Page]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [Page(number=i + 1, text=page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix in {".md", ".txt"}:
        text = data.decode("utf-8")
        # A form feed marks a page break in plain-text exports; otherwise it is one page.
        return [Page(number=i + 1, text=part) for i, part in enumerate(text.split("\f"))]
    raise ValueError(f"Unsupported file type {suffix!r}; use .pdf, .md or .txt")


def default_doc_id(filename: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", Path(filename).stem.lower()).strip("-")


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    sha256: str
    chunks: int
    skipped: bool


def ingest_document(
    *,
    data: bytes,
    filename: str,
    tenant_id: str,
    user: str,
    store: Store,
    embedder: Embedder,
    audit: AuditLog,
    doc_id: str | None = None,
    title: str | None = None,
    version: str = "unversioned",
    source_uri: str | None = None,
) -> IngestResult:
    sha256 = hashlib.sha256(data).hexdigest()
    doc_id = doc_id or default_doc_id(filename)
    if store.has_document(tenant_id, doc_id, sha256):
        return IngestResult(doc_id=doc_id, sha256=sha256, chunks=0, skipped=True)

    chunks = chunk_pages(load_pages(data, filename), doc_key=f"{tenant_id}:{doc_id}:{sha256}")
    if not chunks:
        raise ValueError(f"No extractable text in {filename}; scanned PDFs need OCR first.")
    embeddings = embedder.embed([c.content for c in chunks])
    meta = DocumentMeta(
        doc_id=doc_id, sha256=sha256, version=version, title=title or doc_id, source_uri=source_uri
    )
    store.add_document(tenant_id, meta, chunks, embeddings, ingested_by=user)
    audit.append(
        {
            "event": "document.ingested",
            "tenant_id": tenant_id,
            "user": user,
            "document": {
                "doc_id": doc_id,
                "sha256": sha256,
                "version": version,
                "title": meta.title,
                "source_uri": source_uri,
                "filename": filename,
            },
            "chunks": len(chunks),
            "embed_model": embedder.model_id,
        }
    )
    return IngestResult(doc_id=doc_id, sha256=sha256, chunks=len(chunks), skipped=False)
