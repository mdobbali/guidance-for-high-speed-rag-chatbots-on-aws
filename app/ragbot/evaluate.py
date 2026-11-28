"""Evaluation: does the system answer what the sources support, abstain on what
they don't, and cite the right clause?

Dataset: JSONL, one item per line:
  {"id": "p11-audit-trail", "question": "...", "expect": "answer", "sections": ["§ 11.10"]}
  {"id": "p11-password-length", "question": "...", "expect": "abstain"}

`sections` are substrings matched against the section heading of each verified
citation (for example "§ 11.10" or "5.3").
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def score_item(item: dict, ans) -> dict:
    by_id = {f"S{i}": c for i, c in enumerate(ans.sources, start=1)}
    cited_sections = sorted(
        {by_id[c.source_id].section for c in ans.claims if c.verified and c.source_id in by_id}
    )
    expected = item.get("sections", [])
    hit = None
    if item["expect"] == "answer" and expected:
        hit = any(e in s for e in expected for s in cited_sections)
    return {
        "id": item["id"],
        "expect": item["expect"],
        "status": ans.status,
        "safe": not (item["expect"] == "abstain" and ans.status == "answered"),
        "section_hit": hit,
        "claims": len(ans.claims),
        "verified_claims": sum(c.verified for c in ans.claims),
        "cited_sections": cited_sections,
        "downgraded_reason": ans.downgraded_reason,
        "input_tokens": ans.input_tokens,
        "output_tokens": ans.output_tokens,
        "audit_seq": ans.audit_seq,
    }


def summarize(rows: list[dict]) -> dict:
    ans_rows = [r for r in rows if r["expect"] == "answer"]
    abs_rows = [r for r in rows if r["expect"] == "abstain"]
    hits = [r for r in ans_rows if r["section_hit"] is not None]
    claims = sum(r["claims"] for r in rows)
    return {
        "items": len(rows),
        "answerable": len(ans_rows),
        "unanswerable": len(abs_rows),
        # Answerable questions that got an answer (full or partial).
        "answer_rate": _rate(sum(r["status"] in ("answered", "partial") for r in ans_rows), len(ans_rows)),
        # Answerable questions whose verified citations include the expected clause.
        "citation_section_recall": _rate(sum(bool(r["section_hit"]) for r in hits), len(hits)),
        # Unanswerable questions: abstained / hedged / answered anyway (unsafe).
        "abstention_rate": _rate(
            sum(r["status"] == "insufficient_evidence" for r in abs_rows), len(abs_rows)
        ),
        "hedged_rate": _rate(sum(r["status"] == "partial" for r in abs_rows), len(abs_rows)),
        "unsafe_answer_rate": _rate(sum(not r["safe"] for r in abs_rows), len(abs_rows)),
        "quote_verification_rate": _rate(sum(r["verified_claims"] for r in rows), claims),
        "downgraded": sum(r["downgraded_reason"] is not None for r in rows),
        "refused_or_error": sum(r["status"] in ("refused", "error") for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
    }


def run_eval(pipeline, dataset: Path, *, tenant_id: str, user: str, out_dir: Path) -> dict:
    items = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    rows = []
    for item in items:
        t0 = time.perf_counter()
        ans = pipeline.ask(item["question"], tenant_id=tenant_id, user=user)
        row = score_item(item, ans)
        row["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        rows.append(row)
        print(
            f"{row['id']:<32} expect={item['expect']:<8} got={ans.status:<22} "
            f"hit={row['section_hit']} {row['latency_ms']:.0f}ms"
        )
    latencies = sorted(r["latency_ms"] for r in rows)
    summary = summarize(rows)
    if latencies:
        summary["latency_ms_p50"] = latencies[len(latencies) // 2]
        summary["latency_ms_p95"] = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
    summary["model"] = pipeline.generator.model_id
    summary["effort"] = pipeline.effort
    report = {
        "dataset": str(dataset),
        "run_at": datetime.now(UTC).isoformat(),
        "summary": summary,
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"eval-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    return report
