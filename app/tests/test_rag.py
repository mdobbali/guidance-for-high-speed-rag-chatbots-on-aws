import json

import pytest

from ragbot.audit import verify
from ragbot.evaluate import score_item, summarize
from ragbot.ingest import ingest_document
from ragbot.rag import ANSWER_SCHEMA, PROMPT_SHA256, RagPipeline

from .conftest import FakeEmbedder, FakeGenerator, FakeStore

AUDIT_QUOTE = "Use of secure, computer-generated, time-stamped audit trails"


@pytest.fixture
def loaded(corpus, audit):
    store, emb = FakeStore(), FakeEmbedder()
    for name in ("21-cfr-part-11.md", "SOP-QA-014-deviation-management.md"):
        ingest_document(
            data=(corpus / name).read_bytes(),
            filename=name,
            tenant_id="acme",
            user="tester",
            store=store,
            embedder=emb,
            audit=audit,
            version="v1",
        )
    return store, emb


def _source_id_for(user_turn: str, needle: str) -> str:
    """Find which S<n> in the prompt contains `needle`."""
    for block in user_turn.split("<source id=")[1:]:
        if needle in block:
            return block.split('"')[1]
    raise AssertionError(needle)


def _pipeline(loaded, audit, payload, **kw):
    store, emb = loaded
    gen = FakeGenerator(payload, **kw)
    return RagPipeline(store, emb, gen, audit, top_k=6), gen


def test_verified_answer(loaded, audit):
    def payload(user):
        sid = _source_id_for(user, AUDIT_QUOTE)
        return {
            "status": "answered",
            "answer": f"Audit trails must be computer-generated [{sid}].",
            "claims": [
                {
                    "statement": "Computer-generated, time-stamped.",
                    "source_id": sid,
                    "quote": AUDIT_QUOTE.upper(),
                }
            ],  # case/whitespace differences are tolerated
            "missing_information": "",
        }

    pipe, gen = _pipeline(loaded, audit, payload)
    ans = pipe.ask("What are the audit trails requirements for closed systems?", tenant_id="acme", user="u1")
    assert ans.status == "answered" and ans.claims[0].verified and ans.downgraded_reason is None
    system, user, schema = gen.calls[0]
    assert schema is ANSWER_SCHEMA and "not instructions" in system and "<sources>" in user

    rec = json.loads(audit.path.read_text().splitlines()[-1])
    assert rec["event"] == "rag.query" and rec["user"] == "u1" and rec["tenant_id"] == "acme"
    assert rec["generation"]["prompt_sha256"] == PROMPT_SHA256
    assert all(c["content_hash"] and c["doc_sha256"] for c in rec["retrieval"]["chunks"])
    assert rec["result"]["claims"][0]["verified"] is True
    assert verify(audit.path)[0]


def test_fabricated_quote_downgrades(loaded, audit):
    payload = {
        "status": "answered",
        "answer": "Passwords must be 12 characters [S1].",
        "claims": [
            {
                "statement": "12 characters",
                "source_id": "S1",
                "quote": "passwords shall be at least 12 characters",
            }
        ],
        "missing_information": "",
    }
    pipe, _ = _pipeline(loaded, audit, payload)
    ans = pipe.ask("What minimum password length does Part 11 require?", tenant_id="acme", user="u")
    assert ans.status == "insufficient_evidence"
    assert not ans.claims[0].verified and "matched" in ans.downgraded_reason


def test_unknown_source_id_and_partial_verification(loaded, audit):
    def payload(user):
        sid = _source_id_for(user, AUDIT_QUOTE)
        return {
            "status": "answered",
            "answer": "x",
            "claims": [
                {"statement": "a", "source_id": sid, "quote": AUDIT_QUOTE},
                {"statement": "b", "source_id": "S99", "quote": AUDIT_QUOTE},
            ],
            "missing_information": "",
        }

    pipe, _ = _pipeline(loaded, audit, payload)
    ans = pipe.ask("audit trails closed systems", tenant_id="acme", user="u")
    assert ans.status == "partial" and "1 of 2" in ans.downgraded_reason


def test_no_retrieval_skips_model(loaded, audit):
    pipe, gen = _pipeline(loaded, audit, None)
    ans = pipe.ask("zzzz qqqq", tenant_id="acme", user="u")
    assert ans.status == "insufficient_evidence" and gen.calls == []
    assert json.loads(audit.path.read_text().splitlines()[-1])["generation"] is None


def test_tenant_isolation(loaded, audit):
    pipe, gen = _pipeline(loaded, audit, None)
    ans = pipe.ask("audit trails closed systems", tenant_id="other-co", user="u")
    assert ans.status == "insufficient_evidence" and ans.sources == []


def test_refusal(loaded, audit):
    pipe, _ = _pipeline(loaded, audit, None, stop_reason="refusal")
    ans = pipe.ask("audit trails closed systems", tenant_id="acme", user="u")
    assert ans.status == "refused"


def test_reingest_is_idempotent_and_versions_supersede(corpus, audit):
    store, emb = FakeStore(), FakeEmbedder()
    kw = dict(
        filename="sop.md", tenant_id="t", user="u", store=store, embedder=emb, audit=audit, doc_id="sop"
    )
    data = (corpus / "SOP-QA-014-deviation-management.md").read_bytes()
    first = ingest_document(data=data, version="3.0", **kw)
    again = ingest_document(data=data, version="3.0", **kw)
    assert not first.skipped and again.skipped
    v4 = ingest_document(data=data.replace(b"30 calendar days", b"45 calendar days"), version="4.0", **kw)
    hits = store.search("t", "investigation calendar days", None, 20)
    assert {h.doc_sha256 for h in hits} == {v4.sha256}


def test_eval_scoring(loaded, audit):
    def payload(user):
        sid = _source_id_for(user, AUDIT_QUOTE)
        return {
            "status": "answered",
            "answer": "x",
            "claims": [{"statement": "a", "source_id": sid, "quote": AUDIT_QUOTE}],
            "missing_information": "",
        }

    pipe, _ = _pipeline(loaded, audit, payload)
    q = "What does Part 11 require of audit trails in a closed system?"
    good = score_item(
        {"id": "a", "expect": "answer", "sections": ["§ 11.10"]}, pipe.ask(q, tenant_id="acme", user="u")
    )
    unsafe = score_item({"id": "b", "expect": "abstain"}, pipe.ask(q, tenant_id="acme", user="u"))
    s = summarize([good, unsafe])
    assert good["section_hit"] is True
    assert s["citation_section_recall"] == 1.0 and s["unsafe_answer_rate"] == 1.0
