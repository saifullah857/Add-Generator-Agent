import os
import json
import uuid
import threading
from flask import Flask, render_template, request, jsonify, send_file
from agent import AdAgent
from video_generator import VideoGenerator

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)

# In-memory job store
jobs = {}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/generate', methods=['POST'])
def generate_ad():
    data   = request.json
    job_id = str(uuid.uuid4())

    jobs[job_id] = {
        'status':     'queued',
        'progress':   0,
        'message':    'Initializing agent…',
        'script':     None,
        'video_path': None,
        'error':      None,
    }

    thread = threading.Thread(target=run_generation, args=(job_id, data))
    thread.daemon = True
    thread.start()

    return jsonify({'job_id': job_id})


def run_generation(job_id, data):
    try:
        update_job(job_id, 10, 'AI agent crafting your ad script…', 'running')

        agent = AdAgent(
            groq_api_key=data.get('groq_api_key', ''),
            model=data.get('model', 'llama-3.3-70b-versatile'),
        )

        # ── FIX: agent.generate_script() takes (prompt, language, duration)
        # Build a rich prompt from whatever the frontend sends.
        raw_prompt = data.get('prompt', '').strip()
        if not raw_prompt:
            # Backwards-compat with old frontend fields
            parts = [data.get('product', ''), data.get('description', '')]
            if data.get('audience'):
                parts.append(f"Target audience: {data['audience']}")
            if data.get('style'):
                parts.append(f"Style: {data['style']}")
            if data.get('tone'):
                parts.append(f"Tone: {data['tone']}")
            raw_prompt = '. '.join(p for p in parts if p)

        script = agent.generate_script(
            prompt=raw_prompt,
            language=data.get('language', 'english'),
            duration=int(data.get('duration', 60)),
        )

        jobs[job_id]['script'] = script
        update_job(
            job_id, 35,
            f"Script ready! {len(script.get('scenes', []))} scenes crafted…",
            'running',
        )

        generator = VideoGenerator(
            pexels_api_key=data.get('pexels_api_key', ''),
        )

        def progress_callback(pct, msg):
            update_job(job_id, 35 + int(pct * 0.60), msg, 'running')

        output_path = generator.create_video(
            script=script,
            job_id=job_id,
            progress_callback=progress_callback,
        )

        jobs[job_id]['video_path'] = output_path
        update_job(job_id, 100, 'Your ad is ready! 🎬', 'completed')

    except Exception as e:
        jobs[job_id]['status']  = 'failed'
        jobs[job_id]['error']   = str(e)
        jobs[job_id]['message'] = f'Error: {e}'


def update_job(job_id, progress, message, status='running'):
    if job_id in jobs:
        jobs[job_id]['progress'] = progress
        jobs[job_id]['message']  = message
        jobs[job_id]['status']   = status


@app.route('/api/status/<job_id>')
def job_status(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(jobs[job_id])


@app.route('/api/script/<job_id>')
def get_script(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify({'script': jobs[job_id].get('script')})


@app.route('/api/download/<job_id>')
def download_video(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    video_path = jobs[job_id].get('video_path')
    if not video_path or not os.path.exists(video_path):
        return jsonify({'error': 'Video not ready'}), 404
    return send_file(video_path, mimetype='video/mp4',
                     as_attachment=True, download_name='your_ad.mp4')


@app.route('/api/preview/<job_id>')
def preview_video(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    video_path = jobs[job_id].get('video_path')
    if not video_path or not os.path.exists(video_path):
        return jsonify({'error': 'Video not ready'}), 404
    return send_file(video_path, mimetype='video/mp4')


@app.route('/api/models')
def get_models():
    return jsonify({'models': [
        {'id': 'llama-3.3-70b-versatile',       'name': 'LLaMA 3.3 70B',     'provider': 'Groq', 'badge': 'Recommended'},
        {'id': 'llama-3.1-8b-instant',           'name': 'LLaMA 3.1 8B',      'provider': 'Groq', 'badge': 'Fast'},
        {'id': 'llama-4-scout-17b-16e-instruct', 'name': 'Llama 4 Scout 17B', 'provider': 'Groq', 'badge': 'Creative'},
        {'id': 'gemma2-9b-it',                   'name': 'Gemma 2 9B',         'provider': 'Groq', 'badge': 'Balanced'},
    ]})


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('temp',    exist_ok=True)
    app.run(debug=True, port=5000)