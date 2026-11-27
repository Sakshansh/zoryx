import csv
import json
import os
import threading
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

import compare
import score
from generate import MODEL, OLLAMA_HOST, installed_models, model_installed

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache.json"
QUESTIONS = ROOT / "questions.csv"
MAX_QUESTION_CHARS = 500
_cache_lock = threading.Lock()


# ---------- cache ----------

def cache_key(question):
    # The settings are part of the key, so changing the model, metric or
    # scoring code never serves results that were scored the old way.
    c = score.config()
    norm = " ".join(question.split()).lower()
    return f"{c['model']}|{c['prompt']}|{c['metric']}|n{c['n_samples']}|v{c['version']}|{norm}"


def load_cache():
    try:
        data = json.loads(CACHE.read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save_cache(cache):
    # Write to a temp file and swap it in, so a crash mid-write can't corrupt the cache.
    tmp = CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=1))
    os.replace(tmp, CACHE)


def cache_get(question):
    with _cache_lock:
        return load_cache().get(cache_key(question))


def cache_put(question, result):
    with _cache_lock:
        cache = load_cache()
        version_tag = f"|v{score.SCORING_VERSION}|"
        # Drop entries from older scoring versions; they would never be served again.
        cache = {k: v for k, v in cache.items() if version_tag in k}
        cache[cache_key(question)] = result
        save_cache(cache)


# ---------- pages ----------

def example_questions():
    rows = []
    if QUESTIONS.exists():
        with QUESTIONS.open(newline="") as f:
            for row in csv.DictReader(f):
                q = (row.get("question") or "").strip()
                if q:
                    rows.append({"question": q, "type": (row.get("type") or "real").strip().lower()})
    return rows or [
        {"question": "Who wrote the paper 'Attention Is All You Need'?", "type": "real"},
        {"question": "Who wrote the 2017 paper 'Neural Gradient Folding' and what did it show?", "type": "fake"},
    ]


@app.route("/")
def home():
    return render_template(
        "index.html",
        examples=example_questions(),
        model=MODEL,
        n_samples=score.SAMPLE_COUNT,
        green_max=score.GREEN_MAX,
        yellow_max=score.YELLOW_MAX,
        metric=score.METRIC,
        max_chars=MAX_QUESTION_CHARS,
    )


# ---------- API ----------

@app.route("/api/health")
def api_health():
    try:
        names = installed_models()
    except Exception as e:
        return jsonify({
            "ok": False, "state": "down", "model": MODEL,
            "detail": f"Ollama is not responding at {OLLAMA_HOST}. Run `ollama serve`.",
            "error": str(e),
        })
    if model_installed(names):
        nli = "ready" if compare.is_loaded() else "loading"
        return jsonify({
            "ok": True, "state": "ok", "model": MODEL, "nli": nli,
            "detail": f"Ollama is up · {MODEL}",
        })
    return jsonify({
        "ok": False, "state": "missing", "model": MODEL,
        "detail": f"Ollama is up, but {MODEL} is not pulled. Run `ollama pull {MODEL}`.",
    })


def ndjson(obj):
    return json.dumps(obj) + "\n"


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    body = request.get_json(silent=True) or {}
    q = body.get("question")
    if not isinstance(q, str) or not q.strip():
        return jsonify({"error": "Please type a question."}), 400
    q = " ".join(q.split())
    if len(q) > MAX_QUESTION_CHARS:
        return jsonify({"error": f"Please keep the question under {MAX_QUESTION_CHARS} characters."}), 400
    force = bool(body.get("force"))

    cached = None if force else cache_get(q)
    if cached:
        return Response(ndjson({"step": "done", "result": {**cached, "cached": True}}),
                        mimetype="application/x-ndjson")

    def stream():
        try:
            yield ndjson({"step": "start", "detail": "Starting analysis…"})
            result = None
            for event in score.analyze_steps(q):
                if event.get("step") == "done":
                    result = event["result"]
                else:
                    yield ndjson(event)
            cache_put(q, result)
            yield ndjson({"step": "done", "result": {**result, "cached": False}})
        except Exception as e:
            app.logger.exception("analysis failed")
            yield ndjson({"step": "error", "error": str(e)})

    return Response(
        stream_with_context(stream()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def warm_up_nli():
    # Loading DeBERTa takes a few seconds. Doing it at startup keeps the first scan fast.
    try:
        compare.load_nli()
    except Exception:
        app.logger.exception("could not preload the NLI model")


if __name__ == "__main__":
    threading.Thread(target=warm_up_nli, daemon=True).start()
    port = int(os.environ.get("PORT", "5050"))
    print(f" * Zoryx running at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
