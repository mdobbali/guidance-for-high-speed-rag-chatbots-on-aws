from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ragbot.audit import AuditLog
from ragbot.llm import Generation
from ragbot.store import RetrievedChunk

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"


class FakeEmbedder:
    model_id = "fake-embed"

    def embed(self, texts):
        return [[float(len(t) % 7), 1.0, 0.0] for t in texts]


class FakeStore:
    """In-memory stand-in for PgStore: keyword overlap instead of vectors."""

    def __init__(self):
        self.docs = {}  # (tenant, doc_id, sha) -> (meta, chunks, current)

    def has_document(self, tenant_id, doc_id, sha256):
        return (tenant_id, doc_id, sha256) in self.docs

    def add_document(self, tenant_id, doc, chunks, embeddings, ingested_by):
        assert len(chunks) == len(embeddings)
        for key, (meta, ch, _) in list(self.docs.items()):
            if key[0] == tenant_id and key[1] == doc.doc_id:
                self.docs[key] = (meta, ch, False)
        self.docs[(tenant_id, doc.doc_id, doc.sha256)] = (doc, chunks, True)

    def search(self, tenant_id, query, query_embedding, k):
        words = set(re.findall(r"[a-z]{4,}", query.lower()))
        scored = []
        for (tenant, _, _), (meta, chunks, current) in self.docs.items():
            if tenant != tenant_id or not current:
                continue
            for c in chunks:
                score = len(words & set(re.findall(r"[a-z]{4,}", c.content.lower())))
                if score:
                    scored.append(
                        RetrievedChunk(
                            c.chunk_id,
                            meta.doc_id,
                            meta.sha256,
                            meta.title,
                            meta.version,
                            c.section,
                            c.page_start,
                            c.page_end,
                            c.content,
                            c.content_hash,
                            float(score),
                        )
                    )
        return sorted(scored, key=lambda r: -r.score)[:k]


class FakeGenerator:
    model_id = "fake-claude"

    def __init__(self, payload=None, stop_reason="end_turn"):
        self.payload = payload
        self.stop_reason = stop_reason
        self.calls = []

    def generate(self, system, user, schema):
        self.calls.append((system, user, schema))
        payload = self.payload(user) if callable(self.payload) else self.payload
        text = None if payload is None else json.dumps(payload)
        return Generation(
            text=text, stop_reason=self.stop_reason, model=self.model_id, input_tokens=100, output_tokens=20
        )


@pytest.fixture
def audit(tmp_path):
    return AuditLog(tmp_path / "audit")


@pytest.fixture
def corpus():
    return CORPUS
