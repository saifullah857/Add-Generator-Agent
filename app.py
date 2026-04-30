import os
import uuid
import threading
import traceback
from flask import Flask, render_template, request, jsonify, send_file
from agent import AdAgent
from video_generator import VideoGenerator

app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(24)

jobs = {}   # in-memory job store

# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/generate", methods=["POST"])
def generate_ad():
    data   = request.json or {}
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued", "progress": 0,
        "message": "Initializing…", "script": None,
        "video_path": None, "error": None,
    }
    threading.Thread(target=_run, args=(job_id, data), daemon=True).start()
    return jsonify({"job_id": job_id})


def _run(job_id: str, data: dict):
    try:
        # ── 1. Script ────────────────────────────────────────────────────────
        _upd(job_id, 8, "🧠 Groq AI writing your cinematic script…")
        agent = AdAgent(
            groq_api_key=data.get("groq_api_key", ""),
            model=data.get("model", "llama-3.3-70b-versatile"),
        )
        script = agent.generate_script(
            prompt=data.get("prompt", ""),
            language=data.get("language", "english"),
            duration=int(data.get("duration", 60)),
        )
        jobs[job_id]["script"] = script
        n = len(script.get("scenes", []))
        _upd(job_id, 18, f"✅ Script ready — {n} cinematic scenes crafted!")

        # ── 2. Video ─────────────────────────────────────────────────────────
        gen = VideoGenerator(
            luma_api_key=data.get("luma_api_key", ""),
            pexels_api_key=data.get("pexels_api_key", ""),
        )

        def cb(pct, msg):
            _upd(job_id, 18 + int(pct * 75), msg)

        out = gen.create_video(script=script, job_id=job_id, progress_callback=cb)
        jobs[job_id]["video_path"] = out
        _upd(job_id, 100, "🎬 Your video ad is ready!", "completed")

    except Exception as exc:
        traceback.print_exc()
        jobs[job_id]["status"]  = "failed"
        jobs[job_id]["error"]   = str(exc)
        jobs[job_id]["message"] = f"Error: {exc}"


def _upd(job_id, pct, msg, status="running"):
    if job_id in jobs:
        jobs[job_id].update({"progress": pct, "message": msg, "status": status})


# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/status/<job_id>")
def status(job_id):
    return jsonify(jobs.get(job_id, {"error": "not found"}))

@app.route("/api/script/<job_id>")
def get_script(job_id):
    j = jobs.get(job_id)
    return jsonify({"script": j["script"] if j else None})

@app.route("/api/preview/<job_id>")
def preview(job_id):
    j = jobs.get(job_id, {})
    p = j.get("video_path")
    if not p or not os.path.exists(p):
        return jsonify({"error": "not ready"}), 404
    return send_file(p, mimetype="video/mp4")

@app.route("/api/download/<job_id>")
def download(job_id):
    j = jobs.get(job_id, {})
    p = j.get("video_path")
    if not p or not os.path.exists(p):
        return jsonify({"error": "not ready"}), 404
    return send_file(p, mimetype="video/mp4", as_attachment=True, download_name="ad.mp4")


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("temp",    exist_ok=True)
    app.run(debug=True, port=5000)