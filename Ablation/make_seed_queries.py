import pandas as pd
import json
from pathlib import Path

meta = pd.read_csv("evaluation/metadata.csv").dropna(subset=["title"])
sample = meta.sample(n=min(50, len(meta)), random_state=42)

queries = []

for i, row in enumerate(sample.itertuples(), start=1):
    title = row.title

    queries.append({
        "query_id": f"q{i:03d}",
        "query": f"What does CRS say about {title}?",
        "source_doc": row.doc_id,
        "relevant_docs": [row.doc_id]
    })

Path("evaluation").mkdir(exist_ok=True)
Path("evaluation/queries.json").write_text(
    json.dumps(queries, indent=2),
    encoding="utf-8"
)

print(f"Saved {len(queries)} queries to evaluation/queries.json")