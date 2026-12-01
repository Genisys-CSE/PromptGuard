"""Exercise the Flask endpoint with each preset and save the actual response trace."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.app import EXAMPLES, app


def run() -> list[dict]:
    client = app.test_client()
    page = client.get("/")
    if page.status_code != 200:
        raise RuntimeError(f"Flask demo page returned HTTP {page.status_code}")
    transcript = []
    for example in EXAMPLES:
        response = client.post("/api/check", json={"text": example["text"]})
        if response.status_code != 200:
            raise RuntimeError(f"Demo input {example['title']!r} returned HTTP {response.status_code}")
        result = response.get_json()
        transcript.append({
            "example": example["title"],
            "input": example["text"],
            "normalised": result["normalised"],
            "mode": result["mode"],
            "score": result["score"],
            "threshold": result["threshold"],
            "blocked": result["blocked"],
            "depth": result["depth"],
            "layers": result["layers"],
            "reasons": result["reasons"],
            "forward_action": result["forward_action"],
            "http_status": response.status_code,
        })
    output = ROOT / "results" / "demo_transcript.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(transcript, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"HTTP GET /: {page.status_code}")
    print(f"HTTP POST /api/check cases: {len(transcript)} passed")
    print(f"Transcript: {output.relative_to(ROOT)}")
    for item in transcript:
        print(json.dumps({key: item[key] for key in ("example", "mode", "score", "threshold", "blocked", "depth", "http_status")}, ensure_ascii=False))
    return transcript


if __name__ == "__main__":
    run()
