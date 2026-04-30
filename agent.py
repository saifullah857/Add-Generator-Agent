"""
agent.py
--------
Uses Groq (free LLM) to generate a structured multi-scene ad script.
Each scene includes a cinematic Luma AI video prompt + TTS narration.
"""

import json
import re

try:
    from groq import Groq
except ImportError:
    Groq = None

LANG_VOICES = {
    "english": ["en-US-AriaNeural", "en-US-GuyNeural", "en-GB-SoniaNeural", "en-AU-NatashaNeural"],
    "urdu":    ["ur-PK-UzmaNeural", "ur-PK-AsadNeural"],
    "arabic":  ["ar-SA-ZariyahNeural", "ar-SA-HamedNeural"],
    "hindi":   ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
    "french":  ["fr-FR-DeniseNeural", "fr-FR-HenriNeural"],
    "spanish": ["es-ES-ElviraNeural", "es-ES-AlvaroNeural"],
}


class AdAgent:
    def __init__(self, groq_api_key: str = "", model: str = "llama-3.3-70b-versatile", **kwargs):
        self.model  = model
        self.client = None
        if groq_api_key and Groq:
            try:
                self.client = Groq(api_key=groq_api_key.strip())
            except Exception as e:
                print(f"[AdAgent] Groq init error: {e}")

    def generate_script(
        self,
        prompt:   str = "",
        language: str = "english",
        duration: int = 60,
        **kwargs,
    ) -> dict:
        duration   = max(50, int(duration))
        num_scenes = max(5, duration // 10)
        lang_label = language.title()
        voices     = LANG_VOICES.get(language, LANG_VOICES["english"])

        system = (
            "You are a world-class advertising creative director and AI video prompt engineer. "
            "Respond with valid JSON only — no markdown, no code fences, no extra text."
        )

        user = f"""Create a {duration}-second cinematic video advertisement.

BRIEF: {prompt}
LANGUAGE FOR NARRATION & ON-SCREEN TEXT: {lang_label}
TOTAL SCENES: {num_scenes} (each 8-12 seconds)

Return ONLY this JSON (no other text):
{{
  "title": "Campaign title",
  "tagline": "Catchy one-liner in {lang_label}",
  "language": "{language}",
  "total_duration": {duration},
  "color_palette": ["#hex1", "#hex2", "#hex3"],
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": 10,
      "luma_prompt": "Highly detailed Luma AI video prompt: describe camera movement, subject, lighting, mood, style. Example: 'Slow dolly shot of a steaming espresso cup on a marble table, morning golden light streaming through windows, cinematic depth of field, photorealistic'",
      "narration": "Voiceover text in {lang_label} — 2-3 emotional sentences",
      "on_screen_text": "Bold overlay text in {lang_label} — max 6 words",
      "emotion": "curiosity|excitement|trust|desire|urgency|inspiration",
      "camera_move": "dolly in|pan left|crane up|static|handheld|zoom in|orbit"
    }}
  ],
  "call_to_action": {{
    "text": "CTA in {lang_label}",
    "subtext": "Supporting line"
  }}
}}

Rules:
- luma_prompt: always in English, cinematic, detailed (40-80 words), specify camera motion
- narration + on_screen_text: in {lang_label}
- Build an emotional arc: hook → problem → solution → proof → CTA
- Make it feel like a premium film commercial"""

        if self.client:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                    temperature=0.82,
                    max_tokens=4096,
                )
                raw = resp.choices[0].message.content.strip()
            except Exception as e:
                print(f"[AdAgent] Groq error: {e}")
                raw = self._demo(prompt, num_scenes, duration, language)
        else:
            raw = self._demo(prompt, num_scenes, duration, language)

        script = self._parse(raw)

        # Inject TTS voices per scene
        for i, scene in enumerate(script.get("scenes", [])):
            scene["tts_voice"] = voices[i % len(voices)]

        return script

    # ─────────────────────────────────────────────────────────────────────────

    def _parse(self, raw: str) -> dict:
        raw = re.sub(r"```json\s*", "", raw)
        raw = re.sub(r"```\s*",     "", raw)
        raw = raw.strip()
        s   = raw.find("{"); e = raw.rfind("}") + 1
        if s != -1 and e > s:
            raw = raw[s:e]
        try:
            return json.loads(raw)
        except Exception:
            try:
                return json.loads(" ".join(raw.split()))
            except Exception as e2:
                raise ValueError(f"JSON parse failed: {e2}\nRaw: {raw[:400]}")

    def _demo(self, prompt: str, n: int, duration: int, language: str) -> str:
        topic = " ".join(prompt.split()[:4]) or "this product"
        is_urdu = language == "urdu"

        luma_prompts = [
            "Aerial drone shot rising over a misty mountain valley at golden hour, cinematic wide angle, breathtaking scale, photorealistic",
            "Close-up macro shot of hands holding a glowing product, soft bokeh background, warm studio lighting, elegant commercial style",
            "Slow motion dolly shot through a modern sleek environment, people smiling, natural light, cinematic color grading",
            "Overhead flat lay of premium product on textured surface, rotating camera movement, dramatic side lighting, 4K commercial",
            "Crane shot revealing a city skyline at dusk, inspirational mood, golden light flares, epic cinematic feel",
            "Handheld intimate shot of satisfied customer, genuine emotion, soft natural daylight, documentary style warmth",
            "Final product logo reveal on clean white background, light rays, elegant motion, premium brand commercial",
        ]
        narrations_en = [
            f"What if everything you needed was finally within reach?",
            f"Every day, millions face the same challenge. Today that changes.",
            f"Introducing {topic} — engineered for those who demand the best.",
            f"Precision. Performance. Perfection. Built for you.",
            f"Real people. Real results. Real transformation.",
            f"Join a growing community of people who chose better.",
            f"The future is here. Don't wait — experience {topic} today.",
        ]
        narrations_ur = [
            f"کیا آپ کی زندگی میں کچھ بہتر ہو سکتا ہے؟",
            f"ہر روز لاکھوں لوگ ایک ہی مسئلے کا سامنا کرتے ہیں — آج یہ بدلتا ہے۔",
            f"{topic} — وہ جو بہترین چاہتے ہیں انکے لیے بنایا گیا۔",
            f"بہترین معیار، بہترین کارکردگی، صرف آپ کے لیے۔",
            f"حقیقی لوگ، حقیقی نتائج، حقیقی تبدیلی۔",
            f"ہزاروں لوگ پہلے سے فرق محسوس کر رہے ہیں۔",
            f"آج ہی شامل ہوں — {topic} آزمائیں۔",
        ]
        narrations = narrations_ur if is_urdu else narrations_en
        overlays_en = ["Imagine More","The Challenge","The Solution","Pure Excellence","Proven Results","Join Thousands","Start Today"]
        overlays_ur = ["تصور کریں","مسئلہ","حل","بہترین معیار","ثابت شدہ نتائج","شامل ہوں","آج شروع کریں"]
        overlays    = overlays_ur if is_urdu else overlays_en

        scenes = []
        for i in range(n):
            j = i % len(narrations)
            scenes.append({
                "scene_number":     i + 1,
                "duration_seconds": 10,
                "luma_prompt":      luma_prompts[j % len(luma_prompts)],
                "narration":        narrations[j],
                "on_screen_text":   overlays[j % len(overlays)],
                "emotion":          ["curiosity","trust","excitement","desire","urgency","inspiration","excitement"][j % 7],
                "camera_move":      ["dolly in","pan left","crane up","static","handheld","zoom in","orbit"][j % 7],
            })

        return json.dumps({
            "title":          f"{topic} — Premium Campaign",
            "tagline":        "فرق محسوس کریں" if is_urdu else f"Experience the {topic} Difference",
            "language":       language,
            "total_duration": duration,
            "color_palette":  ["#0F172A", "#F59E0B", "#F8FAFC"],
            "scenes":         scenes,
            "call_to_action": {
                "text":    "ابھی شروع کریں" if is_urdu else "Get Started Now",
                "subtext": "محدود وقت کی پیشکش" if is_urdu else "Limited time offer",
            },
        })