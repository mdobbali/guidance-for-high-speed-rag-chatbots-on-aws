from ragbot.chunking import MAX_CHARS, Page, chunk_pages, is_heading
from ragbot.ingest import load_pages


def test_headings():
    assert is_heading("§ 11.10 Controls for closed systems.")
    assert is_heading("### 5.3 Investigation")
    assert is_heading("5.3 Investigation")
    assert is_heading("Subpart B—Electronic Records")
    assert not is_heading("(e) Use of secure, computer-generated, time-stamped audit trails")
    assert not is_heading("Deviation: any departure from an approved procedure.")


def test_part11_chunks_follow_sections(corpus):
    data = (corpus / "21-cfr-part-11.md").read_bytes()
    chunks = chunk_pages(load_pages(data, "part11.md"), doc_key="k")
    sections = {c.section for c in chunks}
    for s in (
        "§ 11.10 Controls for closed systems.",
        "§ 11.50 Signature manifestations.",
        "§ 11.300 Controls for identification codes/passwords.",
    ):
        assert s in sections
    audit = next(c for c in chunks if "time-stamped audit trails" in c.content)
    assert audit.section.startswith("§ 11.10")
    assert audit.content.startswith("§ 11.10")  # heading travels with the text
    assert all(len(c.content) <= MAX_CHARS + 200 for c in chunks)


def test_sop_numbered_sections(corpus):
    data = (corpus / "SOP-QA-014-deviation-management.md").read_bytes()
    chunks = chunk_pages(load_pages(data, "sop.md"), doc_key="k")
    inv = next(c for c in chunks if "30 calendar days" in c.content)
    assert inv.section == "5.3 Investigation"


def test_pages_tracked_and_ids_stable():
    pages = [
        Page(1, "§ 1.1 First.\nAlpha text on page one."),
        Page(2, "More alpha on page two.\n§ 1.2 Second.\nBeta."),
    ]
    a = chunk_pages(pages, doc_key="v1")
    b = chunk_pages(pages, doc_key="v1")
    c = chunk_pages(pages, doc_key="v2")
    first = next(x for x in a if x.section == "§ 1.1 First.")
    assert (first.page_start, first.page_end) == (1, 2)
    assert [x.chunk_id for x in a] == [x.chunk_id for x in b]
    assert {x.chunk_id for x in a}.isdisjoint({x.chunk_id for x in c})


def test_long_section_is_split():
    text = "§ 9.9 Long.\n" + " ".join(f"Sentence number {i} is here." for i in range(400))
    chunks = chunk_pages([Page(1, text)], doc_key="k")
    assert len(chunks) > 3
    assert all(c.section == "§ 9.9 Long." for c in chunks)
    assert all(len(c.content) <= MAX_CHARS + 200 for c in chunks)
