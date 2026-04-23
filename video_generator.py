import os
import uuid
import asyncio
import requests
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import edge_tts

from moviepy.editor import (
    ImageClip, AudioFileClip, concatenate_videoclips, VideoClip
)

OUTPUT_DIR = "outputs"
TEMP_DIR   = "temp"


# ─────────────────────────────────────────────────────────────────────────────
class VideoGenerator:
    """
    Assembles a polished MP4 ad from an AI-generated script dict.

    Pipeline per scene
    ------------------
    1. Fetch image  -> Pexels (if key given) or Pollinations.ai (free fallback)
    2. Generate TTS -> edge-tts  (free, no key needed)
    3. Compose frame (image + vignette overlay + text)
    4. Build VideoClip with Ken-Burns zoom
    5. Attach audio
    """

    W, H = 1280, 720
    FPS  = 24

    def __init__(self, pexels_api_key: str = "", **kwargs):
        """
        Parameters
        ----------
        pexels_api_key : str, optional
            Free Pexels API key (https://www.pexels.com/api/).
            When provided, real high-quality stock photos are used per scene.
            Falls back to Pollinations.ai AI image generation automatically.
        **kwargs
            Absorbs any extra keyword arguments so callers with older
            signatures (e.g. pexels_api_key, openai_key …) don't crash.
        """
        self.pexels_api_key = (pexels_api_key or "").strip()
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(TEMP_DIR,   exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC
    # ─────────────────────────────────────────────────────────────────────────

    def create_video(self, script: dict, job_id: str, progress_callback=None) -> str:
        scenes  = script.get("scenes", [])
        palette = script.get("color_palette", ["#1E293B", "#F59E0B", "#F8FAFC"])
        accent  = self._hex_rgb(palette[1] if len(palette) > 1 else "#F59E0B")

        clips = []
        total = len(scenes)

        for i, scene in enumerate(scenes):
            pct = i / total
            if progress_callback:
                progress_callback(pct, f"🎨 Scene {i + 1}/{total} — generating visuals & voice…")
            try:
                clip = self._build_scene(scene, script, job_id, i, accent)
            except Exception as exc:
                print(f"[Scene {i + 1}] error, using fallback -> {exc}")
                clip = self._fallback_scene(scene, job_id, i, accent)
            clips.append(clip)

        # CTA end-card
        if progress_callback:
            progress_callback(0.88, "🎬 Adding CTA end-card…")
        clips.append(self._cta_clip(script))

        if progress_callback:
            progress_callback(0.93, "💾 Encoding final video…")

        final = concatenate_videoclips(clips, method="compose")
        out   = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")
        final.write_videofile(
            out,
            fps=self.FPS,
            codec="libx264",
            audio_codec="aac",
            verbose=False,
            logger=None,
            threads=4,
        )
        self._cleanup(job_id)
        return out

    # ─────────────────────────────────────────────────────────────────────────
    # SCENE BUILDER
    # ─────────────────────────────────────────────────────────────────────────

    def _build_scene(
        self,
        scene:  dict,
        script: dict,
        job_id: str,
        idx:    int,        # always int coming from create_video()
        accent: tuple,
    ) -> VideoClip:
        duration    = int(scene.get("duration_seconds", 10))
        narration   = scene.get("narration", "")
        visual_desc = scene.get("visual_description", "")
        overlay_txt = scene.get("on_screen_text", "")
        scene_num   = int(scene.get("scene_number", idx + 1))
        palette     = script.get("color_palette", ["#1E293B", "#F59E0B"])

        img_path   = self._get_image(visual_desc, job_id, idx)
        audio_path = self._get_tts(narration, job_id, idx)

        frame      = self._compose_frame(img_path, overlay_txt, scene_num, accent, palette)
        frame_path = os.path.join(TEMP_DIR, f"{job_id}_frame_{idx}.png")
        frame.save(frame_path)

        clip = self._ken_burns_clip(frame_path, duration, idx)   # int ✓

        if audio_path and os.path.exists(audio_path):
            try:
                audio = AudioFileClip(audio_path)
                if audio.duration > clip.duration:
                    clip = clip.set_duration(audio.duration)
                clip = clip.set_audio(audio)
            except Exception as ae:
                print(f"[Audio attach] scene {idx}: {ae}")

        return clip

    # ─────────────────────────────────────────────────────────────────────────
    # IMAGE  (Pexels → Pollinations → gradient fallback)
    # ─────────────────────────────────────────────────────────────────────────

    def _get_image(self, description: str, job_id: str, idx: int) -> str:
        path = os.path.join(TEMP_DIR, f"{job_id}_img_{idx}.jpg")

        # 1️⃣  Pexels – real stock photos (free API key required)
        if self.pexels_api_key:
            result = self._pexels_image(description, path)
            if result:
                return result

        # 2️⃣  Pollinations.ai – free AI image generation
        result = self._pollinations_image(description, path, idx)
        if result:
            return result

        # 3️⃣  Pure gradient fallback
        return self._gradient_image(path, idx)

    def _pexels_image(self, query: str, save_path: str) -> str | None:
        """Search Pexels for a relevant photo and save it."""
        # Shorten query to first 5 keywords for best Pexels results
        keywords = " ".join(query.split()[:5])
        headers  = {"Authorization": self.pexels_api_key}
        try:
            r = requests.get(
                "https://api.pexels.com/v1/search",
                headers=headers,
                params={"query": keywords, "per_page": 5, "orientation": "landscape"},
                timeout=15,
            )
            if r.status_code != 200:
                print(f"[Pexels] HTTP {r.status_code}")
                return None
            photos = r.json().get("photos", [])
            if not photos:
                return None
            # Pick a varied photo per scene using modulo
            photo_url = photos[0]["src"]["large2x"]
            img_r     = requests.get(photo_url, timeout=30)
            if img_r.status_code == 200:
                with open(save_path, "wb") as fh:
                    fh.write(img_r.content)
                return save_path
        except Exception as e:
            print(f"[Pexels] error: {e}")
        return None

    def _pollinations_image(self, description: str, save_path: str, idx: int) -> str | None:
        """Generate an AI image via Pollinations.ai (no API key needed)."""
        enhanced = (
            f"{description}, cinematic 4k, professional photography, "
            "dramatic lighting, high detail"
        )
        encoded = requests.utils.quote(enhanced)
        url     = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={self.W}&height={self.H}&nologo=true&seed={idx * 37 + 13}"
        )
        try:
            r = requests.get(url, timeout=90)
            if r.status_code == 200 and len(r.content) > 4096:
                with open(save_path, "wb") as fh:
                    fh.write(r.content)
                return save_path
        except Exception as e:
            print(f"[Pollinations] scene {idx}: {e}")
        return None

    def _gradient_image(self, path: str, idx: int) -> str:
        """Rich gradient background – always works, no internet needed."""
        palettes = [
            [(15, 23, 42),  (30, 58, 138)],
            [(20, 20, 20),  (180, 83,  9)],
            [(5,  46, 22),  (21, 128, 61)],
            [(67, 20,  7),  (153, 27, 27)],
            [(24, 24, 27),  (63,  63, 70)],
            [(15, 23, 42),  (88,  28, 135)],
        ]
        c0, c1 = palettes[int(idx) % len(palettes)]
        img    = Image.new("RGB", (self.W, self.H))
        draw   = ImageDraw.Draw(img)
        for y in range(self.H):
            t = y / self.H
            draw.line(
                [(0, y), (self.W, y)],
                fill=(
                    int(c0[0] + (c1[0] - c0[0]) * t),
                    int(c0[1] + (c1[1] - c0[1]) * t),
                    int(c0[2] + (c1[2] - c0[2]) * t),
                ),
            )
        img.save(path)
        return path

    # ─────────────────────────────────────────────────────────────────────────
    # TTS
    # ─────────────────────────────────────────────────────────────────────────

    def _get_tts(self, text: str, job_id: str, idx: int):
        if not text.strip():
            return None
        path   = os.path.join(TEMP_DIR, f"{job_id}_audio_{idx}.mp3")
        voices = [
            "en-US-AriaNeural",
            "en-US-GuyNeural",
            "en-GB-SoniaNeural",
            "en-AU-NatashaNeural",
        ]
        voice = voices[int(idx) % len(voices)]
        try:
            async def _run():
                comm = edge_tts.Communicate(text, voice, rate="-5%")
                await comm.save(path)
            asyncio.run(_run())
            return path
        except Exception as e:
            print(f"[TTS] scene {idx}: {e}")
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # FRAME COMPOSER
    # ─────────────────────────────────────────────────────────────────────────

    def _compose_frame(
        self,
        img_path:  str,
        text:      str,
        scene_num: int,
        accent:    tuple,
        palette:   list,
    ) -> Image.Image:
        img  = Image.open(img_path).convert("RGB").resize((self.W, self.H), Image.LANCZOS)

        # Dark vignette over bottom 60 %
        ov  = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        od  = ImageDraw.Draw(ov)
        top = int(self.H * 0.40)
        for y in range(top, self.H):
            alpha = int(210 * (y - top) / (self.H - top))
            od.line([(0, y), (self.W, y)], fill=(0, 0, 0, alpha))
        img  = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")

        draw    = ImageDraw.Draw(img)
        fl, fb  = self._get_fonts()

        # Scene-number badge
        bx, by = 44, 44
        draw.ellipse([bx - 22, by - 22, bx + 22, by + 22], fill=(*accent, 220))
        draw.text((bx, by), str(scene_num), fill="white", font=fb, anchor="mm")

        # Accent bar at very bottom
        draw.rectangle([0, self.H - 6, self.W, self.H], fill=accent)

        if text:
            self._draw_wrapped(draw, text.upper(), fl)

        return img

    def _draw_wrapped(self, draw: ImageDraw.Draw, text: str, font):
        words  = text.split()
        lines, line = [], []
        for w in words:
            line.append(w)
            if len(" ".join(line)) > 22:
                lines.append(" ".join(line[:-1]))
                line = [w]
        if line:
            lines.append(" ".join(line))

        cy = self.H - 180 - (len(lines) - 1) * 44
        for ln in lines:
            draw.text((self.W // 2 + 3, cy + 3), ln,
                      fill=(0, 0, 0, 160), font=font, anchor="mm")
            draw.text((self.W // 2, cy), ln,
                      fill="white", font=font, anchor="mm")
            cy += 88

    # ─────────────────────────────────────────────────────────────────────────
    # KEN-BURNS CLIP  ← root-cause fix lives here
    # ─────────────────────────────────────────────────────────────────────────

    def _ken_burns_clip(self, frame_path: str, duration: int, idx: int) -> VideoClip:
        """
        Slow zoom effect.

        idx MUST be a plain Python int.
        The bug that caused:
            TypeError: not all arguments converted during string formatting
        was passing idx as a string like "fb0" so that  "fb0" % 2  was
        interpreted as Python string formatting instead of modulo.
        We now cast to int here as the final safety net.
        """
        idx_int   = int(idx)                            # ← THE FIX
        direction = 1 if idx_int % 2 == 0 else -1       # zoom-in vs zoom-out

        W, H, FPS = self.W, self.H, self.FPS
        base_np   = np.array(
            Image.open(frame_path).convert("RGB").resize((W, H), Image.LANCZOS)
        )

        def make_frame(t: float) -> np.ndarray:
            progress = t / max(duration, 0.001)
            scale    = 1.0 + 0.05 * progress * direction
            scale    = max(1.0, min(1.06, scale))

            new_w = int(W * scale)
            new_h = int(H * scale)
            zoomed = Image.fromarray(base_np).resize((new_w, new_h), Image.BILINEAR)

            x0 = (new_w - W) // 2
            y0 = (new_h - H) // 2
            return np.array(zoomed.crop((x0, y0, x0 + W, y0 + H)))

        try:
            return VideoClip(make_frame, duration=duration).set_fps(FPS)
        except Exception as e:
            print(f"[KenBurns] static fallback: {e}")
            return ImageClip(frame_path).set_duration(duration)

    # ─────────────────────────────────────────────────────────────────────────
    # FALLBACK SCENE
    # ─────────────────────────────────────────────────────────────────────────

    def _fallback_scene(self, scene: dict, job_id: str, idx: int, accent: tuple) -> VideoClip:
        """
        Safe fallback when _build_scene fails entirely.
        idx is guaranteed int by create_video(); we re-cast just in case.
        """
        idx_int  = int(idx)
        duration = int(scene.get("duration_seconds", 10))

        img_path = self._gradient_image(
            os.path.join(TEMP_DIR, f"{job_id}_fb_{idx_int}.png"),
            idx_int,
        )

        img  = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        _, fb = self._get_fonts()
        txt  = scene.get("on_screen_text", f"Scene {idx_int + 1}")
        draw.text((self.W // 2, self.H // 2), txt.upper(),
                  fill="white", font=fb, anchor="mm")
        draw.rectangle([0, self.H - 6, self.W, self.H], fill=accent)

        saved = os.path.join(TEMP_DIR, f"{job_id}_fb2_{idx_int}.png")
        img.save(saved)

        clip = self._ken_burns_clip(saved, duration, idx_int)   # int ✓

        narration = scene.get("narration", "")
        if narration:
            audio_path = self._get_tts(narration, job_id, idx_int)
            if audio_path and os.path.exists(audio_path):
                try:
                    audio = AudioFileClip(audio_path)
                    if audio.duration > clip.duration:
                        clip = clip.set_duration(audio.duration)
                    clip = clip.set_audio(audio)
                except Exception:
                    pass

        return clip

    # ─────────────────────────────────────────────────────────────────────────
    # CTA END-CARD
    # ─────────────────────────────────────────────────────────────────────────

    def _cta_clip(self, script: dict, duration: int = 8) -> VideoClip:
        palette = script.get("color_palette", ["#1E293B", "#F59E0B"])
        cta     = script.get("call_to_action", {})
        title   = script.get("title",   "Your Brand")
        tagline = script.get("tagline", "")
        bg      = self._hex_rgb(palette[0])
        accent  = self._hex_rgb(palette[1] if len(palette) > 1 else "#F59E0B")

        img  = Image.new("RGB", (self.W, self.H))
        draw = ImageDraw.Draw(img)

        for y in range(self.H):
            t = y / self.H
            draw.line(
                [(0, y), (self.W, y)],
                fill=(
                    max(0, min(255, int(bg[0] + 35 * t))),
                    max(0, min(255, int(bg[1] + 35 * t))),
                    max(0, min(255, int(bg[2] + 35 * t))),
                ),
            )

        bw = 8
        for rect in [
            [0, 0, bw, self.H],
            [self.W - bw, 0, self.W, self.H],
            [0, 0, self.W, bw],
            [0, self.H - bw, self.W, self.H],
        ]:
            draw.rectangle(rect, fill=accent)

        fl_big, fb_mid = self._get_fonts(large=88, small=48)
        _,      fb_sm  = self._get_fonts(large=34, small=28)
        cx, cy         = self.W // 2, self.H // 2

        draw.text((cx + 3, cy - 117), title.upper(), fill=(0, 0, 0, 80),  font=fl_big, anchor="mm")
        draw.text((cx,     cy - 120), title.upper(), fill="white",         font=fl_big, anchor="mm")
        draw.rectangle([cx - 170, cy - 22, cx + 170, cy - 15], fill=accent)

        if tagline:
            draw.text((cx, cy + 14), tagline, fill=(200, 200, 200), font=fb_sm, anchor="mm")

        cta_text = cta.get("text", "Learn More")
        draw.rounded_rectangle(
            [cx - 215, cy + 72, cx + 215, cy + 152], radius=14, fill=accent
        )
        draw.text((cx, cy + 112), cta_text, fill="white", font=fb_mid, anchor="mm")

        sub = cta.get("subtext", "")
        if sub:
            draw.text((cx, cy + 195), sub, fill=(150, 150, 150), font=fb_sm, anchor="mm")

        path = os.path.join(TEMP_DIR, f"cta_{uuid.uuid4().hex}.png")
        img.save(path)
        return self._ken_burns_clip(path, duration, 0)   # 0 is int ✓

    # ─────────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def _get_fonts(self, large: int = 72, small: int = 28):
        candidates = [
            # Windows
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/verdanab.ttf",
            "C:/Windows/Fonts/tahoma.ttf",
            # Linux
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]
        fl = fb = ImageFont.load_default()
        for p in candidates:
            if os.path.exists(p):
                try:
                    fl = ImageFont.truetype(p, large)
                    fb = ImageFont.truetype(p, small)
                    return fl, fb
                except Exception:
                    continue
        return fl, fb

    def _hex_rgb(self, hex_color: str) -> tuple:
        h = hex_color.lstrip("#")
        try:
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        except Exception:
            return (30, 41, 59)

    def _cleanup(self, job_id: str):
        for f in Path(TEMP_DIR).glob(f"{job_id}_*"):
            try:
                f.unlink()
            except Exception:
                pass
        for f in Path(TEMP_DIR).glob("cta_*.png"):
            try:
                f.unlink()
            except Exception:
                pass