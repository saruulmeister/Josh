from pathlib import Path
import re
import pandas as pd

CORPUS_DIR = Path("corpus/md")
OUT = Path("evaluation")
OUT.mkdir(exist_ok=True)

def extract_title(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for i, line in enumerate(lines[:-1]):
        if set(lines[i+1]) <= {"="} and len(lines[i+1]) >= 5:
            return line
    return lines[0].replace(" - EveryCRSReport.com", "") if lines else ""

def extract_date(text):
    m = re.search(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b", text)
    return m.group(0) if m else ""

def extract_summary(text):
    m = re.search(r"Executive Summary\s*-+\s*(.*?)(?:\n[A-Z][^\n]+\n-+\n|\nIntroduction\n-+\n)", text, re.S)
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group(1)).strip()[:2500]

rows = []

for fp in CORPUS_DIR.glob("*.md"):
    text = fp.read_text(encoding="utf-8", errors="ignore")
    rows.append({
        "doc_id": fp.stem,
        "title": extract_title(text),
        "date": extract_date(text),
        "summary": extract_summary(text),
        "path": str(fp),
    })

pd.DataFrame(rows).to_csv(OUT / "metadata.csv", index=False)
print(f"Saved {len(rows)} docs to evaluation/metadata.csv")