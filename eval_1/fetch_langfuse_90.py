import json
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()

START = datetime(2026, 11, 28, 17, 17, tzinfo=timezone.utc)
END = datetime(2026, 11, 28, 20, 2, tzinfo=timezone.utc)
OUT = Path(__file__).resolve().parent / "data" / "langfuse_20261128_11models_90q.jsonl"


def pages():
    client = get_client()
    cursor = None
    while True:
        page = client.api.observations.get_many(
            name="creating-answer",
            from_start_time=START,
            to_start_time=END,
            limit=1000,
            cursor=cursor,
            fields="core,basic,io,model,metrics",
        )
        yield page.data
        cursor = page.meta.cursor
        if not cursor:
            return


def main():
    rows = []
    for batch in pages():
        for item in batch:
            rows.append({
                "trace_id": item.trace_id,
                "start_time": item.start_time.isoformat() if item.start_time else None,
                "model": item.model,
                "latency": item.latency,
                "input": item.input,
                "output": item.output,
            })
    rows.sort(key=lambda row: row["start_time"] or "")
    with OUT.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"rows {len(rows)}")
    print(f"file {OUT}")
    counts = {}
    for row in rows:
        counts[row["model"]] = counts.get(row["model"], 0) + 1
    for name, count in sorted(counts.items(), key=lambda pair: (-pair[1], str(pair[0]))):
        print(f"{count:4} {name}")


if __name__ == "__main__":
    main()
