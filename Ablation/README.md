# Embedding-model + chunking ablation — CRS corpus sampler

This folder bootstraps an ablation study to answer two questions on
Josh's CRS corpus:

1. **Which embedding model gives us the best retrieval stats?**
2. **Does the chunking strategy materially change those stats?**

`sample_crs.py` is the first step: a stratified random sample of CRS
reports, downloaded from everycrsreport.com and converted to Markdown
using the same HTML→MD pipeline Josh runs in production. Everything
downstream (chunking variants, embedding, retrieval scoring) reads
from the corpus this script produces, so it can iterate without
re-fetching.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python sample_crs.py --target 1500 --seed 42 --out-dir ./corpus
```

Output lands in `./corpus/` relative to wherever you run the
command — pass `--out-dir /your/path` to put it elsewhere. Budget
~500 MB on disk for the default 1,500-report run, and ~30–60 minutes
on a residential connection (8 concurrent fetches, ~6 KB–500 KB per
report). Idempotent — kill it and rerun with the same flags to
resume.

## Output layout

```
corpus/
├── raw/<number>.html        # original HTML
├── md/<number>.md           # Markdown (lxml-cleaned + markdownify,
│                            #   EveryCRSReport.com wrapper line stripped)
├── manifest.jsonl           # one line per successful report
├── failures.jsonl           # one line per failure with reason
└── sampling.json            # realized stratum breakdown
```

`manifest.jsonl` schema, one report per line:

```json
{
  "number": "R47891",
  "prefix": "R",
  "title": "...",
  "pub_date": "2025-08-14",
  "html_bytes": 142318,
  "md_bytes": 38201,
  "html_sha256": "...",
  "md_sha256": "..."
}
```

## Sampling — what and why

- **Default target: 1,500 reports.** Bigger doesn't buy more signal.
  The statistical-power bottleneck for ranking-quality comparisons is
  the **labeled query set** (target ~50 queries × ~30 candidates),
  not corpus size. 1,500 docs gives plenty of corpus and absorbs the
  inevitable ~5% conversion failures.
- **Stratified by report-number prefix** (R, RL, RS, IF, LSB, IN,
  legacy 98-/other). Pure random under-samples the small strata, and
  the converter behaves differently per type (long Reports vs short
  In Focus vs Legal Sidebars). Allocation is proportional to each
  stratum's share of the master CSV, with a floor of 25 per stratum.
- **Reproducible.** Pin `--seed`. Same seed + same master CSV ⇒ same
  sample.

`sampling.json` records the realized population vs. sampled count per
stratum so the choice is auditable.

## Conversion fidelity

`html_to_markdown` mirrors Josh's production normalizer
(`shared/josh_substrate/src/josh_substrate/normalizers/html_v1.py`):

- `lxml` parse, then strip `script`, `style`, `noscript`, `nav`,
  `aside`, `form`, `iframe`, and HTML comments.
- `markdownify` for the conversion (ATX headings, sensible defaults
  for lists/tables/inline formatting; falls back to embedding raw
  HTML for table shapes Markdown can't express).
- Drop the leading `Title - EveryCRSReport.com` wrapper line that
  the source site wraps every page in.

This matters: if the eval is run against a corpus converted with a
different pipeline (trafilatura, html2text, or BeautifulSoup), the
results don't transfer to production. Keeping conversion identical
removes one variable.

## Politeness

Defaults: 8 concurrent fetches, 3-attempt exponential backoff, 60s
per-request timeout, identifiable User-Agent. EveryCRSReport.com is a
small volunteer-run mirror — please don't crank `--concurrency`
without checking with them first.

## What comes next

This script produces the corpus. The full ablation pipeline is:

1. **`sample_crs.py`** — download + HTML→MD. (this script)
2. **`chunk_corpus.py`** — apply each chunker variant to every
   document, write per-(chunker_id, doc) JSONL of chunks.
3. **`embed_chunks.py`** — for each (model, chunker_id) pair,
   embed all chunks and write to a temp SQLite + sqlite-vec index.
4. **`run_eval.py`** — score each (model × chunker) cell against the
   labeled query set. Produce a comparison table with NDCG@10,
   Recall@10, MRR, plus mean chunk count and p95 chunk size for
   cost awareness.

Steps 2–4 will be added to this folder once the model + chunker
shortlist is locked. The query authoring + labeling pass for step 4
is a separate, larger piece of work — that's where the actual signal
quality is determined.

## Methodology references

The eval framework conventions (metrics, decision rule, chunker
naming, eval-set authoring) live in the Josh docs:

- `docs/operations/eval-architecture.html` — overall eval framework,
  three benchmark types, results layout, public/private boundary.
- `docs/operations/chunking.html` — chunker protocol, naming
  convention (`{strategy}_{variant}_v{version}`), eval set design,
  metrics (NDCG@10 / Recall@10 / MRR), decision rule (≥0.02 NDCG@10
  over the live chunker, no Recall@10 regression worse than 0.02).

Ask Robert for access to the Josh repo if you want to read those
directly.
