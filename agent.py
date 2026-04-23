import json
import re
from groq import Groq

LANG_VOICES = {
    'urdu':   [('ur-PK-UzmaNeural', 'Female'), ('ur-PK-AsadNeural', 'Male')],
    'english':[('en-US-AriaNeural', 'Female'), ('en-US-GuyNeural', 'Male'),
               ('en-GB-SoniaNeural', 'Female'), ('en-AU-NatashaNeural', 'Female')],
    'arabic': [('ar-SA-ZariyahNeural', 'Female'), ('ar-SA-HamedNeural', 'Male')],
    'hindi':  [('hi-IN-SwaraNeural', 'Female'), ('hi-IN-MadhurNeural', 'Male')],
    'auto':   [('en-US-AriaNeural', 'Female'), ('en-US-GuyNeural', 'Male')],
}


class AdAgent:
    def __init__(self, groq_api_key: str, model: str = 'llama-3.3-70b-versatile'):
        self.key   = groq_api_key
        self.model = model
        self.client = Groq(api_key=groq_api_key) if groq_api_key else None

    # ─────────────────────────────────────────
    def generate_script(self, prompt: str, language: str = 'english',
                        duration: int = 60) -> dict:
        num_scenes = max(5, duration // 10)
        lang_label = language.title() if language != 'auto' else 'English'

        system_msg = (
            "You are an expert advertising creative director. "
            "Always respond with valid JSON only — no markdown, no extra text."
        )

        user_msg = f"""Create a compelling {duration}-second video advertisement based on this brief:

"{prompt}"

Language for narration and on-screen text: {lang_label}
Generate EXACTLY {num_scenes} scenes (8-12 seconds each).

Return ONLY valid JSON:
{{
  "title": "Short campaign title",
  "tagline": "Catchy one-liner",
  "language": "{language}",
  "total_duration": {duration},
  "color_palette": ["#hex1", "#hex2", "#hex3"],
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": 10,
      "narration": "2-3 sentence voiceover in {lang_label}. Emotionally compelling.",
      "video_search_query": "3-5 plain English words for stock video search (no jargon — e.g. 'woman using laptop office')",
      "on_screen_text": "Short overlay text in {lang_label} (max 6 words)",
      "emotion": "curiosity|excitement|trust|desire|urgency|inspiration"
    }}
  ],
  "call_to_action": {{
    "text": "CTA button text in {lang_label}",
    "subtext": "Supporting info"
  }}
}}

Rules:
- narration must be in {lang_label}
- on_screen_text must be in {lang_label}  
- video_search_query must ALWAYS be plain English (for stock video API)
- Make it emotionally resonant and build toward a strong CTA"""

        if self.client:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {'role': 'system', 'content': system_msg},
                    {'role': 'user',   'content': user_msg},
                ],
                temperature=0.8,
                max_tokens=3500,
            )
            raw = resp.choices[0].message.content.strip()
        else:
            raw = self._demo(prompt, num_scenes, duration, language)

        script = self._parse(raw)
        # Inject voice config
        voices = LANG_VOICES.get(language, LANG_VOICES['english'])
        for i, scene in enumerate(script.get('scenes', [])):
            voice_name, _ = voices[i % len(voices)]
            scene['tts_voice'] = voice_name
        return script

    # ─────────────────────────────────────────
    def _parse(self, raw: str) -> dict:
        raw = re.sub(r'```json\s*', '', raw)
        raw = re.sub(r'```\s*',    '', raw)
        raw = raw.strip()
        s = raw.find('{'); e = raw.rfind('}') + 1
        if s != -1 and e > s:
            raw = raw[s:e]
        try:
            return json.loads(raw)
        except Exception:
            return json.loads(raw.replace('\n',' ').replace('\r',''))

    # ─────────────────────────────────────────
    def _demo(self, prompt: str, n: int, duration: int, language: str) -> str:
        topic = prompt.split()[:3]
        topic = ' '.join(topic) if topic else 'this product'

        if language == 'urdu':
            narrations = [
                f"کیا آپ {topic} کے بارے میں جاننا چاہتے ہیں؟",
                "ہم آپ کی زندگی کو بہتر بنانے کے لیے یہاں ہیں۔",
                "بہترین معیار، بہترین خدمت — صرف آپ کے لیے۔",
                "لاکھوں لوگوں کا اعتماد ہمارے ساتھ ہے۔",
                "آج ہی شامل ہوں اور فرق محسوس کریں۔",
            ]
            on_screen = ["تصور کریں", "مسئلہ", "حل", "اعتماد", "ابھی شامل ہوں"]
        else:
            narrations = [
                f"Imagine everything you need — with {topic}.",
                "The struggle ends here. A better way starts now.",
                f"Introducing {topic}: built for excellence.",
                "Real people. Real results. Real transformation.",
                f"Join us. Experience the {topic} difference today.",
            ]
            on_screen = ["Imagine More", "The Problem", "The Solution", "Proven Results", "Join Now"]

        queries = [
            "person smiling success morning",
            "person frustrated looking screen",
            "product on clean surface studio",
            "happy diverse people team work",
            "celebrate success achievement people",
        ]

        scenes = [
            {
                "scene_number":      i + 1,
                "duration_seconds":  10,
                "narration":         narrations[i % len(narrations)],
                "video_search_query": queries[i % len(queries)],
                "on_screen_text":    on_screen[i % len(on_screen)],
                "emotion":           ["curiosity","trust","excitement","desire","urgency"][i % 5],
                "tts_voice":         LANG_VOICES.get(language, LANG_VOICES['english'])[i % 2][0],
            }
            for i in range(n)
        ]

        return json.dumps({
            "title":          f"{topic} Campaign",
            "tagline":        f"Experience the Difference" if language != 'urdu' else "فرق محسوس کریں",
            "language":       language,
            "total_duration": duration,
            "color_palette":  ["#1E293B", "#F59E0B", "#F8FAFC"],
            "scenes":         scenes,
            "call_to_action": {
                "text":    "Get Started Now" if language != 'urdu' else "ابھی شروع کریں",
                "subtext": "Limited time offer",
            },
        })