"""Download a part of the Code of Federal Regulations from the eCFR API as
Markdown with one heading per section (public domain US government text)."""

from __future__ import annotations

import gzip
import json
import urllib.request
import xml.etree.ElementTree as ET  # noqa: S405  (trusted source: ecfr.gov)

API = "https://www.ecfr.gov/api/versioner/v1"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "ragbot"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
        data = resp.read()
        return gzip.decompress(data) if resp.headers.get("Content-Encoding") == "gzip" else data


def latest_date(title: int) -> str:
    titles = json.loads(_get(f"{API}/titles.json"))["titles"]
    return next(t["up_to_date_as_of"] for t in titles if t["number"] == title)


def fetch_part_markdown(title: int, part: int, date: str | None = None) -> tuple[str, str, str]:
    """Returns (markdown, date, source_url)."""
    date = date or latest_date(title)
    url = f"{API}/full/{date}/title-{title}.xml?part={part}"
    root = ET.fromstring(_get(url))  # noqa: S314
    lines: list[str] = []
    for el in root.iter():
        text = " ".join("".join(el.itertext()).split())
        if not text:
            continue
        if el.tag == "HEAD":
            # Section headings ("§ 11.10 ...") are what the chunker splits on.
            lines += ["", text if text.startswith("§") else f"## {text}", ""]
        elif el.tag in ("P", "FP"):
            lines.append(text)
            lines.append("")
    header = (
        f"<!-- {title} CFR Part {part}, eCFR as of {date}. Source: {url}. "
        "Public domain (17 U.S.C. 105). The eCFR is not an official legal edition of the CFR. -->"
    )
    return header + "\n" + "\n".join(lines).strip() + "\n", date, url
