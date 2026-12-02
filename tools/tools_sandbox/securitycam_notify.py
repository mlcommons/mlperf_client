"""Deterministic local stand-in for a site notification service."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--event-id", required=True)
parser.add_argument("--confidence", required=True, type=float)
parser.add_argument("--start", required=True, type=float)
parser.add_argument("--end", required=True, type=float)
parser.add_argument("--summary", required=True)
args = parser.parse_args()
record = {
    "success": True,
    "event_id": args.event_id,
    "action": "notify_staff",
    "confidence": args.confidence,
    "time_range_seconds": [args.start, args.end],
    "summary": args.summary,
}
output = Path(__file__).parent / "temp" / "notifications" / f"{args.event_id}.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(json.dumps(record, separators=(",", ":")))
