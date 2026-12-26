"""Stage 3: run a StructuredQuery on the extracted data."""
import json
from pathlib import Path


def run_query(data, query):
    rows = []
    for kind in query.types:
        for item in data["items"].get(kind, []):
            if query.tool and item["source"]["tool"] != query.tool:
                continue
            if query.since and item["observed_at"][:10] < query.since:
                continue
            rows.append({"type": kind, **item})

    # Keywords narrow the list; if none match, keep the list and let the LLM judge
    words = [w.lower() for w in query.keywords]
    if words:
        matching = [r for r in rows if any(w in json.dumps(r, ensure_ascii=False).lower() for w in words)]
        rows = matching or rows

    return sorted(rows, key=lambda r: r["observed_at"], reverse=True)


def load_data(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))