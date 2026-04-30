# 🎬 LumaForge — AI Video Ad Generator

Generates professional **50+ second video ads** using **Luma Dream Machine** (real AI video) + **Groq LLM** (free script) + **edge-tts** (free voiceover).

---

## 🚀 Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Run
python app.py

# 3. Open
http://localhost:5000
```

---

## 🔑 API Keys

| Key | Where to get | Cost |
|---|---|---|
| **Groq** (required) | [console.groq.com](https://console.groq.com) | 🆓 Free |
| **Luma AI** (for real video) | [lumaai.com](https://lumaai.com) → Settings → API | 🆓 Free credits |
| **Pexels** (image fallback) | [pexels.com/api](https://www.pexels.com/api/) | 🆓 Free |

---

## 🏗 Architecture

```
User Prompt
    │
    ▼
Groq LLM (LLaMA 3.3 70B)
    └─► Structured script: scenes, Luma prompts, narration, CTA
    │
    ▼
Per Scene:
    ├─► Luma Dream Machine API → real cinematic video clip (.mp4)
    │      └─► fallback: Pollinations.ai image + Ken-Burns zoom
    └─► edge-tts → neural voiceover audio (.mp3)
    │
    ▼
MoviePy
    └─► Stitch clips + audio + text overlays + CTA card → final MP4
```

---

## 🛠 Files

| File | Purpose |
|---|---|
| `app.py` | Flask server + job queue |
| `agent.py` | Groq LLM script generation |
| `video_generator.py` | Luma AI + TTS + MoviePy pipeline |
| `templates/index.html` | Beautiful light-theme UI |
| `requirements.txt` | Python deps |

---

## ⚠️ Notes

- Luma free tier generates ~5s clips per scene; the pipeline loops them to fill target duration
- Generation takes 2–6 minutes (Luma polling is ~5s per check, max 3 min per scene)
- Without a Luma key, Pollinations.ai AI images + Ken-Burns zoom are used automatically
- ffmpeg must be installed: `winget install ffmpeg` (Windows) or `sudo apt install ffmpeg` (Linux)