# 🎬 AdGenius AI — Video Ad Generator

An AI-powered agent that generates professional 50+ second video advertisements using **entirely free** models and APIs.

---

## ✨ Features

| Feature | Tool | Cost |
|---|---|---|
| Script & scene writing | Groq (LLaMA 3, Mixtral) | 🆓 Free |
| AI image generation | Pollinations.ai | 🆓 Free |
| Neural voiceover (TTS) | Microsoft Edge TTS | 🆓 Free |
| Agent orchestration | Agno + Flask | 🆓 Free |
| Video assembly | MoviePy | 🆓 Free |

---

## 🚀 Quick Start

### 1. Clone / Download
```bash
git clone <repo> && cd ad-agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get your FREE Groq API key
Visit [console.groq.com](https://console.groq.com) — no credit card needed.

### 4. Run the app
```bash
python app.py
```

Open your browser at **http://localhost:5000**

---

## 🛠 Architecture

```
User Input
    │
    ▼
Flask Backend (app.py)
    │
    ├──► AdAgent (agent.py)
    │        │
    │        └──► Groq API → LLaMA 3 / Mixtral / Gemma 2
    │                 └──► Structured JSON script (6-12 scenes)
    │
    └──► VideoGenerator (video_generator.py)
             │
             ├──► Pollinations.ai → Scene images (1280×720)
             ├──► Edge TTS → Narration audio per scene
             └──► MoviePy → Final MP4 video
```

---

## 🎛 Available Models (All Free via Groq)

| Model | Speed | Quality | Best For |
|---|---|---|---|
| LLaMA 3 70B | Medium | ⭐⭐⭐⭐⭐ | Best scripts |
| LLaMA 3 8B | Fast | ⭐⭐⭐⭐ | Quick drafts |
| Mixtral 8x7B | Medium | ⭐⭐⭐⭐⭐ | Creative writing |
| Gemma 2 9B | Fast | ⭐⭐⭐⭐ | Balanced |

---

## 📁 Project Structure

```
ad-agent/
├── app.py              # Flask backend & API routes
├── agent.py            # Agno-style AI agent (Groq LLMs)
├── video_generator.py  # Image + TTS + video pipeline
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Beautiful light-theme frontend
├── outputs/            # Generated videos (auto-created)
└── temp/               # Temp files (auto-cleaned)
```

---

## 🔌 API Endpoints

| Method | Route | Description |
|---|---|---|
| `POST` | `/api/generate` | Start generation job |
| `GET` | `/api/status/<job_id>` | Poll job progress |
| `GET` | `/api/script/<job_id>` | Get generated script |
| `GET` | `/api/preview/<job_id>` | Stream video preview |
| `GET` | `/api/download/<job_id>` | Download final MP4 |

---

## 💡 Tips for Best Results

- **Be specific** in your product description — mention unique features, benefits, emotions
- **LLaMA 3 70B** produces the most cinematic scripts
- Videos are generated at 1280×720 (HD) at 24fps
- Generation takes 2–5 minutes depending on scene count
- The demo mode (no API key) uses pre-written templates

---

## 🔧 Troubleshooting

**"TTS failed"** — Run `pip install edge-tts --upgrade`  
**"Image timeout"** — Pollinations.ai can be slow; retry or check internet  
**"JSON parse error"** — Try a different model (LLaMA 3 70B is most reliable)  
**Black video** — Ensure MoviePy and imageio-ffmpeg are installed

---

## 📄 License

MIT — Use freely, modify, and build on it!