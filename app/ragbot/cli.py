"""Command line: ragbot init-db | ingest | ask | eval | verify-audit | fetch-ecfr"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path

from .audit import AuditLog, verify
from .config import Settings


def build_pipeline(settings: Settings):
    import boto3

    from .embeddings import TitanEmbedder
    from .llm import ClaudeBedrockGenerator
    from .rag import RagPipeline
    from .store import PgStore, database_url_from_settings

    store = PgStore(database_url_from_settings(settings), embed_dim=settings.embed_dim)
    embedder = TitanEmbedder(
        boto3.client("bedrock-runtime", region_name=settings.aws_region),
        settings.embed_model,
        settings.embed_dim,
    )
    generator = ClaudeBedrockGenerator(
        settings.aws_region, settings.answer_model, settings.effort, settings.fallback_model or None
    )
    audit = AuditLog(settings.audit_dir, settings.audit_s3_bucket)
    return RagPipeline(store, embedder, generator, audit, top_k=settings.top_k, effort=settings.effort)


def _user() -> str:
    return os.environ.get("RAGBOT_USER") or f"cli:{getpass.getuser()}"


def cmd_init_db(args) -> int:
    from .store import PgStore, database_url_from_settings

    s = Settings.from_env()
    PgStore(database_url_from_settings(s), embed_dim=s.embed_dim).init_schema()
    print("Schema ready.")
    return 0


def cmd_ingest(args) -> int:
    from .ingest import ingest_document

    s = Settings.from_env()
    pipe = build_pipeline(s)
    tenant = args.tenant or s.tenant_id
    for path in args.paths:
        p = Path(path)
        result = ingest_document(
            data=p.read_bytes(),
            filename=p.name,
            tenant_id=tenant,
            user=_user(),
            store=pipe.store,
            embedder=pipe.embedder,
            audit=pipe.audit,
            doc_id=args.doc_id if len(args.paths) == 1 else None,
            title=args.title if len(args.paths) == 1 else None,
            version=args.version,
            source_uri=str(p.resolve()),
        )
        state = "already ingested, skipped" if result.skipped else f"{result.chunks} chunks"
        print(f"{p.name}: {result.doc_id} ({result.sha256[:12]}) {state}")
    return 0


def cmd_ask(args) -> int:
    s = Settings.from_env()
    ans = build_pipeline(s).ask(args.question, tenant_id=args.tenant or s.tenant_id, user=_user())
    print(f"[{ans.status}] {ans.answer}\n")
    if ans.downgraded_reason:
        print(f"Grounding check: {ans.downgraded_reason}\n")
    for c in ans.claims:
        src = next((x for i, x in enumerate(ans.sources, 1) if f"S{i}" == c.source_id), None)
        where = f"{src.title} / {src.section} / p.{src.page_start}" if src else "unknown source"
        print(f'  {"OK " if c.verified else "?? "} {c.source_id} {where}\n       "{c.quote}"')
    if ans.missing_information:
        print(f"\nMissing: {ans.missing_information}")
    print(f"\naudit #{ans.audit_seq} {ans.audit_hash[:16]}")
    return 0


def cmd_eval(args) -> int:
    from .evaluate import run_eval

    s = Settings.from_env()
    report = run_eval(
        build_pipeline(s),
        Path(args.dataset),
        tenant_id=args.tenant or s.tenant_id,
        user=_user(),
        out_dir=Path(args.out),
    )
    print(json.dumps(report["summary"], indent=2))
    return 0


def cmd_verify(args) -> int:
    ok, n, msg = verify(args.path)
    print(("OK: " if ok else "FAILED: ") + msg)
    return 0 if ok else 1


def cmd_fetch_ecfr(args) -> int:
    from .ecfr import fetch_part_markdown

    md, date, url = fetch_part_markdown(args.title, args.part, args.date)
    out = Path(args.out or f"{args.title}-cfr-part-{args.part}.md")
    out.write_text(md)
    print(f"Wrote {out} (eCFR as of {date})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ragbot", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="create tables, indexes and row-level security").set_defaults(
        fn=cmd_init_db
    )

    p = sub.add_parser("ingest", help="ingest .pdf/.md/.txt files")
    p.add_argument("paths", nargs="+")
    p.add_argument("--tenant")
    p.add_argument("--doc-id", help="stable id across versions (single file only)")
    p.add_argument("--title", help="display title (single file only)")
    p.add_argument("--version", default="unversioned", help="document version or effective date")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.add_argument("--tenant")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("eval", help="run an evaluation set (JSONL)")
    p.add_argument("dataset")
    p.add_argument("--tenant")
    p.add_argument("--out", default="eval-results")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("verify-audit", help="check an audit file's hash chain")
    p.add_argument("path")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("fetch-ecfr", help="download a CFR part as Markdown")
    p.add_argument("--title", type=int, default=21)
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--date", help="YYYY-MM-DD (default: latest)")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_fetch_ecfr)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
