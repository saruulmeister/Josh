#!/usr/bin/env python3
"""Sample CRS reports for embedding-model + chunking ablation.

Downloads a stratified random sample of CRS reports from
everycrsreport.com, converts each HTML body to Markdown, and writes
both to disk along with a manifest.

Output layout under --out-dir (default ./corpus):

    raw/<number>.html        Original HTML.
    md/<number>.md           Markdown (lxml-cleaned + markdownify,
                             with the EveryCRSReport.com wrapper line
                             stripped). Mirrors josh-substrate's
                             html_v1 normalizer so eval results
                             reflect what production produces.
    manifest.jsonl           One line per successful report:
                             number, prefix, title, pub_date,
                             html_bytes, md_bytes, html_sha256, md_sha256.
    failures.jsonl           One line per failed report, with reason.
    sampling.json            Realized stratum breakdown (seed,
                             target, population vs sampled per
                             prefix). Useful for reproducibility.

Usage
-----

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python sample_crs.py --target 1500 --seed 42 --out-dir ./corpus

Reproducibility: pin --seed. Re-running with the same seed against the
same master CSV yields the same sample. Idempotent: non-empty raw/md
files are not re-downloaded or re-converted, so the script can be
killed and resumed.

Polite by default: 8 concurrent fetches, 3-attempt exponential backoff,
identifiable User-Agent. EveryCRSReport.com is a small volunteer-run
mirror; do not crank --concurrency higher without asking them first.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import logging
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import httpx
import lxml.html
from markdownify import markdownify
from tqdm.asyncio import tqdm_asyncio


BASE = "https://www.everycrsreport.com"
CSV_URL = f"{BASE}/reports.csv"
HTML_URL_TMPL = f"{BASE}/reports/{{number}}.html"

# Tags carrying no useful prose. Mirrors josh_substrate.normalizers.html_v1.
_STRIP_TAGS = ("script", "style", "noscript", "nav", "aside", "form", "iframe")

# Alphabetic prefix of a report number — 'R', 'IF', 'LSB', etc. Reports
# without a clean prefix (legacy '98-337'-style) fall into the "other"
# bucket so they still get sampled.
_PREFIX_RE = re.compile(r"^([A-Z]+)\d")

log = logging.getLogger("sample_crs")


@dataclass
class Row:
    number: str
    pub_date: str
    title: str


def prefix_of(number: str) -> str:
    m = _PREFIX_RE.match(number)
    return m.group(1) if m else "other"


async def fetch_csv(client: httpx.AsyncClient) -> list[Row]:
    """Pull the master CSV and parse it RFC 4180-aware.

    A non-trivial number of rows (~1,800) have embedded commas/quotes
    in titles that older parsers trip on. csv.DictReader handles those
    correctly; we just defend against missing required fields.
    """
    resp = await client.get(CSV_URL)
    resp.raise_for_status()
    rows: list[Row] = []
    reader = csv.DictReader(io.StringIO(resp.text))
    for raw in reader:
        number = (raw.get("number") or "").strip()
        pub = (raw.get("latestPubDate") or "").strip()
        if not number or not pub:
            continue
        rows.append(Row(number=number, pub_date=pub, title=(raw.get("title") or "").strip()))
    return rows


def stratified_sample(
    rows: list[Row],
    target: int,
    seed: int,
    floor: int,
) -> tuple[list[Row], dict[str, dict[str, int]]]:
    """Stratified random sample by report-number prefix.

    Allocation is proportional to each stratum's share of the CSV,
    with a `floor` (default 25) so small strata still get tested.
    The largest stratum absorbs rounding so the realized total is
    exactly `target` (or as close as population allows).
    """
    by_prefix: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_prefix[prefix_of(r.number)].append(r)

    pop_total = sum(len(v) for v in by_prefix.values())
    if pop_total == 0:
        return [], {}

    quotas: dict[str, int] = {}
    for prefix, prefix_rows in by_prefix.items():
        share = len(prefix_rows) / pop_total
        quota = max(floor, round(target * share))
        quotas[prefix] = min(quota, len(prefix_rows))

    # Adjust the largest available stratum so the total matches target.
    total = sum(quotas.values())
    if total != target:
        biggest = max(quotas, key=lambda p: len(by_prefix[p]))
        adjusted = quotas[biggest] + (target - total)
        quotas[biggest] = max(0, min(adjusted, len(by_prefix[biggest])))

    rng = random.Random(seed)
    sample: list[Row] = []
    realized: dict[str, dict[str, int]] = {}
    for prefix in sorted(quotas):
        pool = by_prefix[prefix]
        n = min(quotas[prefix], len(pool))
        picked = rng.sample(pool, k=n) if n > 0 else []
        sample.extend(picked)
        realized[prefix] = {"population": len(pool), "sampled": len(picked)}

    rng.shuffle(sample)  # break prefix-clustered fetch order
    return sample, realized


def _strip_unwanted(tree: lxml.html.HtmlElement) -> None:
    """Drop script/style/nav/aside/form/iframe + HTML comments in place.

    Mirrors the production html_v1 normalizer so the eval corpus
    matches what Josh embeds.
    """
    for tag in _STRIP_TAGS:
        for elem in list(tree.iter(tag)):
            parent = elem.getparent()
            if parent is not None:
                parent.remove(elem)
    for comment in tree.xpath("//comment()"):
        parent = comment.getparent()
        if parent is not None:
            parent.remove(comment)


def _strip_wrapper_noise(md: str) -> str:
    """Drop the leading 'Title - EveryCRSReport.com' wrapper line.

    EveryCRSReport renders each page with a `<title>{Report Title} -
    EveryCRSReport.com</title>` that ends up as a plain text first
    line after conversion. The real report H1 (a real <h1>) is
    preserved.
    """
    if not md:
        return md
    lines = md.split("\n", 2)
    if lines and "EveryCRSReport.com" in lines[0]:
        md = "\n".join(lines[1:]).lstrip()
    return md


def html_to_markdown(html_bytes: bytes) -> str:
    try:
        tree = lxml.html.fromstring(html_bytes)
    except Exception:
        # Malformed HTML — fall back to passing raw text through markdownify.
        return markdownify(html_bytes.decode("utf-8", errors="replace")).strip() + "\n"
    _strip_unwanted(tree)
    cleaned_html = lxml.html.tostring(tree, encoding="unicode")
    md = markdownify(cleaned_html)
    md = _strip_wrapper_noise(md)
    return md.strip() + "\n"


async def fetch_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    row: Row,
    raw_dir: Path,
    md_dir: Path,
    max_retries: int,
) -> dict:
    """Download one report, write HTML + MD. Returns a manifest dict.

    On failure returns {'number': ..., 'error': ...}; the caller routes
    it to failures.jsonl. Idempotent: an existing non-empty raw/md file
    is reused.
    """
    raw_path = raw_dir / f"{row.number}.html"
    md_path = md_dir / f"{row.number}.md"

    async with sem:
        if not raw_path.exists() or raw_path.stat().st_size == 0:
            html_bytes: bytes | None = None
            last_err: str | None = None
            for attempt in range(max_retries):
                try:
                    resp = await client.get(HTML_URL_TMPL.format(number=row.number))
                    if resp.status_code == 200 and resp.content:
                        html_bytes = resp.content
                        break
                    last_err = f"HTTP {resp.status_code}"
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries - 1:
                    await asyncio.sleep(2**attempt)
            if html_bytes is None:
                return {"number": row.number, "error": last_err or "unknown"}
            raw_path.write_bytes(html_bytes)
        else:
            html_bytes = raw_path.read_bytes()

        if not md_path.exists() or md_path.stat().st_size == 0:
            try:
                md = html_to_markdown(html_bytes)
            except Exception as exc:
                return {"number": row.number, "error": f"convert: {type(exc).__name__}: {exc}"}
            md_path.write_text(md, encoding="utf-8")
        else:
            md = md_path.read_text(encoding="utf-8")

        return {
            "number": row.number,
            "prefix": prefix_of(row.number),
            "title": row.title,
            "pub_date": row.pub_date,
            "html_bytes": len(html_bytes),
            "md_bytes": len(md.encode("utf-8")),
            "html_sha256": hashlib.sha256(html_bytes).hexdigest(),
            "md_sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
        }


async def main_async(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    md_dir = out_dir / "md"
    raw_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)

    timeout = httpx.Timeout(args.timeout, connect=10.0)
    limits = httpx.Limits(
        max_connections=args.concurrency * 2,
        max_keepalive_connections=args.concurrency,
    )
    headers = {"User-Agent": args.user_agent}

    async with httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        headers=headers,
        follow_redirects=True,
    ) as client:
        log.info("Fetching master CSV from %s", CSV_URL)
        rows = await fetch_csv(client)
        log.info("Master CSV: %d rows", len(rows))
        if not rows:
            log.error("master CSV is empty")
            return 1

        sample, realized = stratified_sample(
            rows, target=args.target, seed=args.seed, floor=args.floor
        )
        log.info(
            "Stratified sample: %d reports across %d strata (seed=%d)",
            len(sample),
            len(realized),
            args.seed,
        )
        for prefix, info in sorted(
            realized.items(), key=lambda kv: -kv[1]["sampled"]
        ):
            log.info(
                "  %-8s population=%-6d sampled=%-5d",
                prefix,
                info["population"],
                info["sampled"],
            )

        (out_dir / "sampling.json").write_text(
            json.dumps(
                {
                    "target": args.target,
                    "seed": args.seed,
                    "floor": args.floor,
                    "csv_url": CSV_URL,
                    "strata": realized,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        sem = asyncio.Semaphore(args.concurrency)
        tasks = [
            fetch_one(client, sem, r, raw_dir, md_dir, args.max_retries)
            for r in sample
        ]
        results = await tqdm_asyncio.gather(*tasks, desc="reports")

    manifest_path = out_dir / "manifest.jsonl"
    failures_path = out_dir / "failures.jsonl"
    n_ok = n_fail = 0
    with (
        manifest_path.open("w", encoding="utf-8") as mf,
        failures_path.open("w", encoding="utf-8") as ff,
    ):
        for r in results:
            if not r:
                continue
            if "error" in r:
                ff.write(json.dumps(r) + "\n")
                n_fail += 1
            else:
                mf.write(json.dumps(r) + "\n")
                n_ok += 1

    log.info("Done. ok=%d fail=%d", n_ok, n_fail)
    log.info("Manifest: %s", manifest_path)
    log.info("Failures: %s", failures_path)
    return 0 if n_ok > 0 else 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--target",
        type=int,
        default=1500,
        help="approximate number of reports to sample (default: 1500)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for reproducible sampling (default: 42)",
    )
    p.add_argument(
        "--out-dir", default="./corpus", help="output directory (default: ./corpus)"
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="max concurrent fetches (default: 8; be polite)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="per-request timeout in seconds (default: 60)",
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="HTTP retry attempts per report (default: 3, exp backoff)",
    )
    p.add_argument(
        "--floor",
        type=int,
        default=25,
        help="minimum samples per prefix stratum (default: 25)",
    )
    p.add_argument(
        "--user-agent",
        default=(
            "josh-eval-sampler/0.1 "
            "(+contact via everycrsreport.com/about)"
        ),
        help="HTTP User-Agent header",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
