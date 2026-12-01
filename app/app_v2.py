"""PromptGuard v2 demo: Unicode cleanup + fine-tuned DistilBERT. No LLM is called.

Run from the project folder:  .venv-win\\Scripts\\python app\\app_v2.py   then open http://127.0.0.1:5000
"""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_v2 import PROBES  # noqa: E402
from src.guard_v2 import INPUT_LIMIT, _get_scorer, check  # noqa: E402

app = Flask(__name__)
EXAMPLES = [{"title": name, "text": text} for name, _, text in PROBES]


@app.get("/")
def index():
    mode, _, _ = _get_scorer()
    return render_template("index_v2.html", examples=EXAMPLES, mode=mode, input_limit=INPUT_LIMIT)


@app.post("/api/check")
def api_check():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object with a text field."}), 400
    text = payload.get("text", "")
    if not isinstance(text, str):
        return jsonify({"error": "text must be a string"}), 400
    result = check(text, include_trace=payload.get("trace") is True)
    result["forward_action"] = ("Blocked: the message is not forwarded." if result["blocked"]
                                else "Would be forwarded to the LLM (simulated; no LLM is called in this demo).")
    return jsonify(result)


if __name__ == "__main__":
    _get_scorer()  # load the model once at start-up so the first request is fast
    app.run(host="127.0.0.1", port=5000, debug=False)
