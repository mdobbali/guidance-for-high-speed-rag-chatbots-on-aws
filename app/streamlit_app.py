"""Streamlit UI: upload controlled documents, ask questions, see cited answers.

Run: streamlit run streamlit_app.py
For anything beyond local use, put this behind real authentication (Streamlit's
OIDC `st.login`, or an ALB with Cognito) so the audit trail records real users.
"""

from __future__ import annotations

import os

import streamlit as st

from ragbot.cli import build_pipeline
from ragbot.config import Settings
from ragbot.ingest import ingest_document

STATUS = {
    "answered": ("Answered from sources", st.success),
    "partial": ("Partly answered: some of it isn't covered by the sources", st.warning),
    "insufficient_evidence": ("Not answered: the sources don't support an answer", st.error),
    "refused": ("The model declined this question", st.error),
    "error": ("Something went wrong", st.error),
}


@st.cache_resource
def pipeline():
    settings = Settings.from_env()
    return settings, build_pipeline(settings)


def current_user() -> str:
    user = getattr(st, "user", None)
    if user is not None and getattr(user, "is_logged_in", False):
        return str(user.get("email") or user.get("sub"))
    return os.environ.get("RAGBOT_USER", "local-unauthenticated")


def main() -> None:
    st.set_page_config(page_title="GxP document Q&A", layout="wide")
    settings, pipe = pipeline()
    tenant = settings.tenant_id
    user = current_user()

    with st.sidebar:
        st.subheader("Workspace")
        st.caption(f"Tenant: `{tenant}`  \nUser: `{user}`  \nModel: `{settings.answer_model}`")
        st.divider()
        st.subheader("Add a controlled document")
        upload = st.file_uploader("PDF, Markdown or text", type=["pdf", "md", "txt"])
        doc_id = st.text_input("Document ID", placeholder="SOP-QA-014", help="Stays the same across versions")
        title = st.text_input("Title", placeholder="Deviation Management")
        version = st.text_input("Version / effective date", placeholder="3.0 (2026-03-01)")
        if st.button("Ingest", disabled=upload is None):
            with st.spinner("Chunking and embedding..."):
                result = ingest_document(
                    data=upload.getvalue(),
                    filename=upload.name,
                    tenant_id=tenant,
                    user=user,
                    store=pipe.store,
                    embedder=pipe.embedder,
                    audit=pipe.audit,
                    doc_id=doc_id or None,
                    title=title or None,
                    version=version or "unversioned",
                    source_uri=f"upload:{upload.name}",
                )
            if result.skipped:
                st.info(f"{result.doc_id}: this exact file is already ingested.")
            else:
                st.success(f"{result.doc_id}: {result.chunks} chunks indexed; earlier versions superseded.")

    st.title("GxP document Q&A")
    st.caption(
        "Answers come only from the documents in this workspace, cite the clause they rely on, "
        "and say so when the documents don't cover the question. Every question is recorded "
        "in a tamper-evident audit trail."
    )
    with st.form("ask"):
        question = st.text_input("Question", placeholder="What does 21 CFR Part 11 require of audit trails?")
        submitted = st.form_submit_button("Ask")
    if not (submitted and question.strip()):
        return

    with st.spinner("Retrieving and answering..."):
        ans = pipe.ask(question, tenant_id=tenant, user=user)

    label, box = STATUS.get(ans.status, STATUS["error"])
    box(label)
    if ans.downgraded_reason:
        st.warning(f"Grounding check: {ans.downgraded_reason}")
        with st.expander("Unverified draft (don't rely on this)"):
            st.text(ans.answer)
    else:
        st.markdown(ans.answer)
    if ans.missing_information:
        st.info(f"Not covered by the sources: {ans.missing_information}")

    by_id = {f"S{i}": c for i, c in enumerate(ans.sources, start=1)}
    if ans.claims:
        st.subheader("Citations")
        for claim in ans.claims:
            src = by_id.get(claim.source_id)
            mark = "✅ verified quote" if claim.verified else "⚠️ quote not found in source"
            where = f"{src.title} (v{src.version}) · {src.section} · p.{src.page_start}" if src else "?"
            with st.expander(f"[{claim.source_id}] {where}: {mark}"):
                st.markdown(f"**Claim:** {claim.statement}")
                st.markdown(f"> {claim.quote}")
                if src:
                    st.caption("Retrieved passage")
                    st.text(src.content)
    with st.expander(f"All retrieved passages ({len(ans.sources)})"):
        for sid, c in by_id.items():
            st.markdown(f"**{sid}** {c.title} (v{c.version}) · {c.section} · score {c.score:.4f}")
    st.caption(
        f"Audit record #{ans.audit_seq} · {ans.audit_hash[:16]} · "
        f"{ans.input_tokens:,} input / {ans.output_tokens:,} output tokens"
    )


main()
