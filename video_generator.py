"""
video_generator.py
==================
Assembles a polished MP4 advertisement from an AI-generated script.

Pipeline per scene
------------------
1. Fetch a real VIDEO CLIP  → Pexels Videos API  (free key at pexels.com/api)
                             → Pollinations image + Ken-Burns zoom  (fallback)
2. Generate TTS voiceover   → edge-tts  (free, no key)
3. Composite overlay        → vignette gradient + title text + scene badge
4. Trim / extend clip to match audio duration
5. Attach audio track
6. Concatenate all scenes → final MP4
"""

import os
import uuid
import asyncio
import requests
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import edge_tts

from moviepy.editor import (
    VideoFileClip,
    ImageClip,
    AudioFileClip,
    concatenate_videoclips,
    VideoClip,
    CompositeVideoClip,
)
from moviepy.video.fx.all import resize as fx_resize

OUTPUT_DIR = "outputs"
TEMP_DIR   = "temp"

W, H, FPS = 1280, 720, 24   # module-level so helpers can use them


# ─────────────────────────────────────────────────────────────────────────────
class VideoGenerator:
    """
    Build a professional MP4 ad from an AI script dict.

    Priority per scene:
      1. Pexels Videos  (real stock footage — key required)
      2. Pollinations.ai image → Ken-Burns zoom  (free, no key)
      3. Gradient image → Ken-Burns zoom  (offline fallback)
    """

    W, H = W, H
    FPS  = FPS

    def __init__(self, pexels_api_key: str = "", **kwargs):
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
            if progress_callback:
                progress_callback(i / total, f"🎬 Scene {i+1}/{total} — video + voice…")
            try:
                clip = self._build_scene(scene, script, job_id, i, accent)
            except Exception as exc:
                print(f"[Scene {i+1}] error → fallback: {exc}")
                clip = self._fallback_scene(scene, job_id, i, accent)
            clips.append(clip)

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

    def _build_scene(self, scene, script, job_id, idx, accent):
        scene_num   = int(scene.get("scene_number", idx + 1))
        duration    = int(scene.get("duration_seconds", 10))
        narration   = scene.get("narration", "")
        query       = scene.get("video_search_query") or scene.get("visual_description", "")
        overlay_txt = scene.get("on_screen_text", "")
        palette     = script.get("color_palette", ["#1E293B", "#F59E0B"])

        # ── Step 1: get background clip (video or image)
        base_clip = self._get_base_clip(query, job_id, idx, duration)

        # ── Step 2: TTS audio
        audio_path = self._get_tts(narration, job_id, idx, scene.get("tts_voice"))

        # ── Step 3: extend clip to match audio if needed
        if audio_path and os.path.exists(audio_path):
            try:
                audio      = AudioFileClip(audio_path)
                target_dur = max(duration, audio.duration)
                base_clip  = self._loop_to_duration(base_clip, target_dur)
                base_clip  = base_clip.set_audio(audio)
            except Exception as ae:
                print(f"[Audio] scene {idx}: {ae}")
                base_clip = self._loop_to_duration(base_clip, duration)
        else:
            base_clip = self._loop_to_duration(base_clip, duration)

        # ── Step 4: overlay (vignette + text) as a composited image layer
        overlay_clip = self._make_overlay_clip(
            overlay_txt, scene_num, accent, palette, base_clip.duration
        )
        final_clip = CompositeVideoClip([base_clip, overlay_clip])
        return final_clip

    # ─────────────────────────────────────────────────────────────────────────
    # BASE CLIP  (real video → AI image → gradient)
    # ─────────────────────────────────────────────────────────────────────────

    def _get_base_clip(self, query: str, job_id: str, idx: int, duration: int):
        """Return a moviepy clip (video or image-based) for the scene background."""

        # 1️⃣  Pexels Videos — real stock footage
        if self.pexels_api_key:
            clip = self._pexels_video_clip(query, job_id, idx, duration)
            if clip:
                return clip

        # 2️⃣  Pollinations image + Ken-Burns zoom
        img_path = self._pollinations_image(query, job_id, idx)
        if img_path:
            return self._ken_burns_clip(img_path, duration, idx)

        # 3️⃣  Gradient fallback
        grad_path = self._gradient_image(
            os.path.join(TEMP_DIR, f"{job_id}_grad_{idx}.png"), idx
        )
        return self._ken_burns_clip(grad_path, duration, idx)

    # ── Pexels Videos API ────────────────────────────────────────────────────

    def _pexels_video_clip(self, query: str, job_id: str, idx: int, duration: int):
        """
        Search Pexels Videos for a landscape clip matching the query.
        Returns a cropped/resized VideoFileClip or None.
        """
        keywords = " ".join(query.split()[:6])
        headers  = {"Authorization": self.pexels_api_key}
        try:
            r = requests.get(
                "https://api.pexels.com/videos/search",
                headers=headers,
                params={
                    "query":       keywords,
                    "per_page":    8,
                    "orientation": "landscape",
                    "size":        "medium",
                },
                timeout=20,
            )
            if r.status_code != 200:
                print(f"[PexelsVideo] HTTP {r.status_code}")
                return None

            videos = r.json().get("videos", [])
            if not videos:
                return None

            # Pick a varied result
            video = videos[idx % len(videos)]

            # Find the best video file (HD ≥ 720p, not too large)
            files = sorted(
                [f for f in video.get("video_files", [])
                 if f.get("width", 0) >= 1280 and f.get("file_type") == "video/mp4"],
                key=lambda f: f.get("width", 0),
            )
            if not files:
                # Relax — take any mp4
                files = [f for f in video.get("video_files", [])
                         if f.get("file_type") == "video/mp4"]
            if not files:
                return None

            video_url  = files[0]["link"]
            local_path = os.path.join(TEMP_DIR, f"{job_id}_vid_{idx}.mp4")

            dl = requests.get(video_url, timeout=120, stream=True)
            if dl.status_code != 200:
                return None
            with open(local_path, "wb") as fh:
                for chunk in dl.iter_content(chunk_size=1 << 16):
                    fh.write(chunk)

            clip = VideoFileClip(local_path, audio=False)
            clip = self._fit_clip(clip, self.W, self.H)
            return clip

        except Exception as e:
            print(f"[PexelsVideo] scene {idx}: {e}")
            return None

    def _fit_clip(self, clip: VideoFileClip, w: int, h: int) -> VideoFileClip:
        """Centre-crop + resize a VideoFileClip to exactly (w × h)."""
        # Scale so the clip fills the target box (cover, not contain)
        scale = max(w / clip.w, h / clip.h)
        new_w = int(clip.w * scale)
        new_h = int(clip.h * scale)
        clip  = clip.resize((new_w, new_h))
        x1    = (new_w - w) // 2
        y1    = (new_h - h) // 2
        clip  = clip.crop(x1=x1, y1=y1, x2=x1 + w, y2=y1 + h)
        return clip

    @staticmethod
    def _loop_to_duration(clip, duration: float):
        """Trim or loop a clip to exactly `duration` seconds."""
        if clip.duration >= duration:
            return clip.subclip(0, duration)
        # Loop
        reps = int(np.ceil(duration / clip.duration))
        from moviepy.editor import concatenate_videoclips as cv
        looped = cv([clip] * reps, method="compose")
        return looped.subclip(0, duration)

    # ─────────────────────────────────────────────────────────────────────────
    # OVERLAY  (vignette + text rendered as a transparent PNG ImageClip)
    # ─────────────────────────────────────────────────────────────────────────

    def _make_overlay_clip(
        self,
        text:      str,
        scene_num: int,
        accent:    tuple,
        palette:   list,
        duration:  float,
    ) -> ImageClip:
        """
        Render a transparent RGBA overlay (vignette + scene badge + text)
        and return it as a fixed-duration ImageClip.
        """
        overlay = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        draw    = ImageDraw.Draw(overlay)

        # Dark gradient over bottom 60 %
        top = int(self.H * 0.38)
        for y in range(top, self.H):
            alpha = int(195 * (y - top) / (self.H - top))
            draw.line([(0, y), (self.W, y)], fill=(0, 0, 0, alpha))

        fl, fb = self._get_fonts()

        # Scene-number badge (top-left)
        bx, by = 44, 44
        draw.ellipse([bx - 22, by - 22, bx + 22, by + 22],
                     fill=(*accent, 220))
        draw.text((bx, by), str(scene_num), fill="white", font=fb, anchor="mm")

        # Accent bar at very bottom
        draw.rectangle([0, self.H - 6, self.W, self.H], fill=(*accent, 255))

        # On-screen text (wrapped, drop-shadowed)
        if text:
            self._draw_wrapped(draw, text.upper(), fl)

        # Save and convert to ImageClip
        ov_path = os.path.join(TEMP_DIR, f"ov_{uuid.uuid4().hex}.png")
        overlay.save(ov_path)
        return ImageClip(ov_path, ismask=False).set_duration(duration)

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
    # IMAGE SOURCES  (Pollinations + gradient — used when no Pexels video)
    # ─────────────────────────────────────────────────────────────────────────

    def _pollinations_image(self, description: str, job_id: str, idx: int):
        enhanced = (
            f"{description}, cinematic 4k, professional photography, "
            "dramatic lighting, high detail, no text"
        )
        encoded = requests.utils.quote(enhanced)
        url     = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={self.W}&height={self.H}&nologo=true&seed={idx * 37 + 13}"
        )
        path = os.path.join(TEMP_DIR, f"{job_id}_img_{idx}.jpg")
        try:
            r = requests.get(url, timeout=90)
            if r.status_code == 200 and len(r.content) > 4096:
                with open(path, "wb") as fh:
                    fh.write(r.content)
                return path
        except Exception as e:
            print(f"[Pollinations] scene {idx}: {e}")
        return None

    def _gradient_image(self, path: str, idx: int) -> str:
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
    # KEN-BURNS (image → animated clip)
    # ─────────────────────────────────────────────────────────────────────────

    def _ken_burns_clip(self, frame_path: str, duration: int, idx: int) -> VideoClip:
        idx_int   = int(idx)
        direction = 1 if idx_int % 2 == 0 else -1

        base_np = np.array(
            Image.open(frame_path).convert("RGB").resize(
                (self.W, self.H), Image.LANCZOS
            )
        )

        def make_frame(t: float) -> np.ndarray:
            progress = t / max(duration, 0.001)
            scale    = 1.0 + 0.05 * progress * direction
            scale    = max(1.0, min(1.06, scale))
            new_w = int(self.W * scale)
            new_h = int(self.H * scale)
            zoomed = Image.fromarray(base_np).resize((new_w, new_h), Image.BILINEAR)
            x0 = (new_w - self.W) // 2
            y0 = (new_h - self.H) // 2
            return np.array(zoomed.crop((x0, y0, x0 + self.W, y0 + self.H)))

        try:
            return VideoClip(make_frame, duration=duration).set_fps(self.FPS)
        except Exception as e:
            print(f"[KenBurns] static fallback: {e}")
            return ImageClip(frame_path).set_duration(duration)

    # ─────────────────────────────────────────────────────────────────────────
    # TTS
    # ─────────────────────────────────────────────────────────────────────────

    def _get_tts(self, text: str, job_id: str, idx: int, voice: str = None):
        if not text.strip():
            return None
        path           = os.path.join(TEMP_DIR, f"{job_id}_audio_{idx}.mp3")
        default_voices = [
            "en-US-AriaNeural",
            "en-US-GuyNeural",
            "en-GB-SoniaNeural",
            "en-AU-NatashaNeural",
        ]
        chosen_voice = voice or default_voices[int(idx) % len(default_voices)]
        try:
            async def _run():
                comm = edge_tts.Communicate(text, chosen_voice, rate="-5%")
                await comm.save(path)
            asyncio.run(_run())
            return path
        except Exception as e:
            print(f"[TTS] scene {idx}: {e}")
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # FALLBACK SCENE
    # ─────────────────────────────────────────────────────────────────────────

    def _fallback_scene(self, scene: dict, job_id: str, idx: int, accent: tuple):
        idx_int  = int(idx)
        duration = int(scene.get("duration_seconds", 10))

        grad_path = self._gradient_image(
            os.path.join(TEMP_DIR, f"{job_id}_fb_{idx_int}.png"), idx_int
        )

        img  = Image.open(grad_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        _, fb = self._get_fonts()
        txt  = scene.get("on_screen_text", f"Scene {idx_int + 1}")
        draw.text((self.W // 2, self.H // 2), txt.upper(),
                  fill="white", font=fb, anchor="mm")
        draw.rectangle([0, self.H - 6, self.W, self.H], fill=accent)
        saved = os.path.join(TEMP_DIR, f"{job_id}_fb2_{idx_int}.png")
        img.save(saved)

        clip = self._ken_burns_clip(saved, duration, idx_int)

        narration = scene.get("narration", "")
        if narration:
            audio_path = self._get_tts(
                narration, job_id, idx_int, scene.get("tts_voice")
            )
            if audio_path and os.path.exists(audio_path):
                try:
                    audio = AudioFileClip(audio_path)
                    clip  = self._loop_to_duration(clip, audio.duration)
                    clip  = clip.set_audio(audio)
                except Exception:
                    pass
        return clip

    # ─────────────────────────────────────────────────────────────────────────
    # CTA END-CARD
    # ─────────────────────────────────────────────────────────────────────────

    def _cta_clip(self, script: dict, duration: int = 8):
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
        return self._ken_burns_clip(path, duration, 0)

    # ─────────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def _get_fonts(self, large: int = 72, small: int = 28):
        candidates = [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/verdanab.ttf",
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
        for f in Path(TEMP_DIR).glob("ov_*.png"):
            try:
                f.unlink()
            except Exception:
                pass