"""
video_generator.py
==================
Generates each scene as a real Luma Dream Machine video clip,
adds edge-tts voiceover, then stitches everything into a final MP4.

Pipeline per scene:
  1. POST prompt → Luma AI  (polls until done, downloads .mp4 clip)
  2. Fallback     → Pollinations.ai image + Ken-Burns zoom  (if Luma fails)
  3. TTS audio    → edge-tts
  4. Merge clip + audio → trimmed/extended to match narration length
Final:
  5. Concatenate all scene clips + CTA card → write MP4 via MoviePy
"""

import os
import time
import uuid
import asyncio
import requests
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import edge_tts

from moviepy.editor import (
    VideoFileClip, ImageClip, AudioFileClip,
    concatenate_videoclips, VideoClip, CompositeVideoClip,
)

OUTPUT_DIR = "outputs"
TEMP_DIR   = "temp"

LUMA_API_BASE = "https://api.lumaai.com/dream-machine/v1"

_DEFAULT_VOICES = [
    "en-US-AriaNeural", "en-US-GuyNeural",
    "en-GB-SoniaNeural", "en-AU-NatashaNeural",
]


# ─────────────────────────────────────────────────────────────────────────────
class VideoGenerator:
    """
    Parameters
    ----------
    luma_api_key : str
        Free Luma AI key from https://lumaai.com  (Settings → API)
    pexels_api_key : str, optional
        Used as image fallback source if Luma fails.
    **kwargs
        Absorbs unknown keyword arguments safely.
    """

    W, H = 1280, 720
    FPS  = 24

    def __init__(self, luma_api_key: str = "", pexels_api_key: str = "", **kwargs):
        self.luma_key   = (luma_api_key   or "").strip()
        self.pexels_key = (pexels_api_key or "").strip()
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(TEMP_DIR,   exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC
    # ─────────────────────────────────────────────────────────────────────────

    def create_video(self, script: dict, job_id: str, progress_callback=None) -> str:
        scenes  = script.get("scenes", [])
        palette = script.get("color_palette", ["#0F172A", "#F59E0B"])
        accent  = self._hex_rgb(palette[1] if len(palette) > 1 else "#F59E0B")
        total   = len(scenes)
        clips   = []

        for i, scene in enumerate(scenes):
            if progress_callback:
                progress_callback(i / total, f"🎬 Scene {i+1}/{total} — Luma AI generating…")
            try:
                clip = self._build_scene(scene, script, job_id, i, accent)
            except Exception as exc:
                print(f"[Scene {i+1}] error → fallback: {exc}")
                clip = self._fallback_scene(scene, job_id, i, accent)
            clips.append(clip)

        if progress_callback:
            progress_callback(0.88, "✨ Adding CTA end-card…")
        clips.append(self._cta_clip(script))

        if progress_callback:
            progress_callback(0.93, "💾 Encoding final masterpiece…")

        final = concatenate_videoclips(clips, method="compose")
        out   = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")
        final.write_videofile(
            out, fps=self.FPS, codec="libx264",
            audio_codec="aac", verbose=False, logger=None, threads=4,
        )
        self._cleanup(job_id)
        return out

    # ─────────────────────────────────────────────────────────────────────────
    # SCENE BUILDER
    # ─────────────────────────────────────────────────────────────────────────

    def _build_scene(
        self, scene: dict, script: dict, job_id: str, idx: int, accent: tuple
    ) -> VideoClip:
        idx         = int(idx)
        duration    = int(scene.get("duration_seconds", 10))
        narration   = scene.get("narration", "")
        luma_prompt = scene.get("luma_prompt", scene.get("visual_description", ""))
        overlay_txt = scene.get("on_screen_text", "")
        scene_num   = int(scene.get("scene_number", idx + 1))
        tts_voice   = scene.get("tts_voice", _DEFAULT_VOICES[idx % len(_DEFAULT_VOICES)])
        palette     = script.get("color_palette", ["#0F172A", "#F59E0B"])

        # 1. Generate video via Luma AI (or fall back to image)
        video_path = None
        if self.luma_key:
            video_path = self._luma_video(luma_prompt, job_id, idx, duration)

        # 2. TTS audio
        audio_path = self._tts(narration, tts_voice, job_id, idx)

        if video_path and os.path.exists(video_path):
            # Use real Luma video clip
            clip = self._process_luma_clip(
                video_path, overlay_txt, scene_num, accent, palette,
                audio_path, duration, idx
            )
        else:
            # Image-based fallback (Pollinations or gradient)
            img_path   = self._get_image(luma_prompt, job_id, idx)
            frame      = self._compose_frame(img_path, overlay_txt, scene_num, accent, palette)
            frame_path = os.path.join(TEMP_DIR, f"{job_id}_frame_{idx}.png")
            frame.save(frame_path)
            clip       = self._ken_burns_clip(frame_path, duration, idx)
            clip       = self._attach_audio(clip, audio_path)

        return clip

    # ─────────────────────────────────────────────────────────────────────────
    # LUMA AI VIDEO GENERATION
    # ─────────────────────────────────────────────────────────────────────────

    def _luma_video(self, prompt: str, job_id: str, idx: int, duration: int) -> str | None:
        """
        Submit a generation to Luma Dream Machine, poll until done,
        download the MP4 clip.  Returns local path or None on failure.
        """
        headers = {
            "Authorization": f"Bearer {self.luma_key}",
            "Content-Type":  "application/json",
        }

        # Map duration to Luma aspect / length setting
        # Luma free tier generates ~5s clips; we loop/extend to fill duration
        payload = {
            "prompt":       prompt,
            "aspect_ratio": "16:9",
            "loop":         False,
        }

        try:
            # 1. Submit generation
            r = requests.post(
                f"{LUMA_API_BASE}/generations",
                headers=headers,
                json=payload,
                timeout=30,
            )
            if r.status_code not in (200, 201):
                print(f"[Luma] Submit failed {r.status_code}: {r.text[:200]}")
                return None

            gen_id = r.json().get("id")
            if not gen_id:
                return None

            print(f"[Luma] Scene {idx+1} submitted → id={gen_id}")

            # 2. Poll for completion (max 3 min)
            video_url = None
            for attempt in range(36):   # 36 × 5s = 3 min
                time.sleep(5)
                poll = requests.get(
                    f"{LUMA_API_BASE}/generations/{gen_id}",
                    headers=headers,
                    timeout=15,
                )
                if poll.status_code != 200:
                    continue
                data   = poll.json()
                state  = data.get("state", "")
                print(f"[Luma] Scene {idx+1} attempt {attempt+1} → {state}")

                if state == "completed":
                    video_url = (
                        data.get("assets", {}).get("video") or
                        data.get("video_url")
                    )
                    break
                elif state in ("failed", "failed_nsfw"):
                    print(f"[Luma] Generation failed: {data.get('failure_reason','')}")
                    return None

            if not video_url:
                print(f"[Luma] Scene {idx+1} timed out")
                return None

            # 3. Download clip
            clip_path = os.path.join(TEMP_DIR, f"{job_id}_luma_{idx}.mp4")
            dl = requests.get(video_url, timeout=120, stream=True)
            with open(clip_path, "wb") as fh:
                for chunk in dl.iter_content(chunk_size=8192):
                    fh.write(chunk)

            print(f"[Luma] Scene {idx+1} downloaded → {clip_path}")
            return clip_path

        except Exception as e:
            print(f"[Luma] Exception scene {idx+1}: {e}")
            return None

    def _process_luma_clip(
        self,
        video_path:  str,
        overlay_txt: str,
        scene_num:   int,
        accent:      tuple,
        palette:     list,
        audio_path:  str | None,
        duration:    int,
        idx:         int,
    ) -> VideoClip:
        """
        Takes a raw Luma MP4, overlays text + scene badge + accent bar,
        loops/trims to match target duration, attaches TTS audio.
        """
        try:
            raw_clip = VideoFileClip(video_path).without_audio()
        except Exception as e:
            raise RuntimeError(f"Cannot open Luma clip: {e}")

        # Loop to fill target duration if clip is shorter
        if raw_clip.duration < duration:
            loops  = int(duration / raw_clip.duration) + 1
            frames = [raw_clip] * loops
            raw_clip = concatenate_videoclips(frames)

        raw_clip = raw_clip.subclip(0, duration)
        raw_clip = raw_clip.resize((self.W, self.H))

        # Build overlay image (transparent PNG)
        overlay_img  = self._make_overlay(overlay_txt, scene_num, accent, palette)
        overlay_path = os.path.join(TEMP_DIR, f"ov_{job_id_safe(idx)}.png")
        overlay_img.save(overlay_path)
        overlay_clip = ImageClip(overlay_path).set_duration(duration)

        composite = CompositeVideoClip([raw_clip, overlay_clip])
        composite = self._attach_audio(composite, audio_path)
        return composite

    def _make_overlay(
        self, text: str, scene_num: int, accent: tuple, palette: list
    ) -> Image.Image:
        """RGBA overlay with vignette + text — composited over the video."""
        img  = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Bottom vignette
        top = int(self.H * 0.45)
        for y in range(top, self.H):
            alpha = int(190 * (y - top) / (self.H - top))
            draw.line([(0, y), (self.W, y)], fill=(0, 0, 0, alpha))

        fl, fb = self._fonts()

        # Scene badge
        bx, by = 44, 44
        draw.ellipse([bx-22, by-22, bx+22, by+22], fill=(*accent, 210))
        draw.text((bx, by), str(scene_num), fill="white", font=fb, anchor="mm")

        # Bottom accent bar
        draw.rectangle([0, self.H-6, self.W, self.H], fill=(*accent, 255))

        if text:
            self._draw_text(draw, text.upper(), fl)

        return img

    # ─────────────────────────────────────────────────────────────────────────
    # IMAGE FALLBACK  (Pexels → Pollinations → gradient)
    # ─────────────────────────────────────────────────────────────────────────

    def _get_image(self, query: str, job_id: str, idx: int) -> str:
        path = os.path.join(TEMP_DIR, f"{job_id}_img_{idx}.jpg")

        if self.pexels_key:
            r = self._pexels(query, path)
            if r:
                return r

        r = self._pollinations(query, path, idx)
        if r:
            return r

        return self._gradient(path, idx)

    def _pexels(self, query: str, path: str) -> str | None:
        kw = " ".join(query.split()[:6])
        try:
            r = requests.get(
                "https://api.pexels.com/v1/search",
                headers={"Authorization": self.pexels_key},
                params={"query": kw, "per_page": 3, "orientation": "landscape"},
                timeout=15,
            )
            photos = r.json().get("photos", []) if r.status_code == 200 else []
            if not photos:
                return None
            dl = requests.get(photos[0]["src"]["large2x"], timeout=30)
            if dl.status_code == 200:
                with open(path, "wb") as fh: fh.write(dl.content)
                return path
        except Exception as e:
            print(f"[Pexels] {e}")
        return None

    def _pollinations(self, desc: str, path: str, idx: int) -> str | None:
        enhanced = f"{desc}, cinematic 4k, professional photography, dramatic lighting"
        url = (
            f"https://image.pollinations.ai/prompt/{requests.utils.quote(enhanced)}"
            f"?width={self.W}&height={self.H}&nologo=true&seed={idx*37+13}"
        )
        try:
            r = requests.get(url, timeout=90)
            if r.status_code == 200 and len(r.content) > 4096:
                with open(path, "wb") as fh: fh.write(r.content)
                return path
        except Exception as e:
            print(f"[Pollinations] scene {idx}: {e}")
        return None

    def _gradient(self, path: str, idx: int) -> str:
        palettes = [
            [(15,23,42),(30,58,138)],  [(20,20,20),(180,83,9)],
            [(5,46,22),(21,128,61)],   [(67,20,7),(153,27,27)],
            [(24,24,27),(63,63,70)],   [(15,23,42),(88,28,135)],
        ]
        c0, c1 = palettes[int(idx) % len(palettes)]
        img    = Image.new("RGB", (self.W, self.H))
        draw   = ImageDraw.Draw(img)
        for y in range(self.H):
            t = y / self.H
            draw.line([(0,y),(self.W,y)], fill=(
                int(c0[0]+(c1[0]-c0[0])*t),
                int(c0[1]+(c1[1]-c0[1])*t),
                int(c0[2]+(c1[2]-c0[2])*t),
            ))
        img.save(path)
        return path

    # ─────────────────────────────────────────────────────────────────────────
    # TTS
    # ─────────────────────────────────────────────────────────────────────────

    def _tts(self, text: str, voice: str, job_id: str, idx: int) -> str | None:
        if not text.strip():
            return None
        path = os.path.join(TEMP_DIR, f"{job_id}_audio_{idx}.mp3")
        for v in [voice, "en-US-AriaNeural"]:
            try:
                async def _run(vv=v):
                    await edge_tts.Communicate(text, vv, rate="-5%").save(path)
                asyncio.run(_run())
                return path
            except Exception as e:
                print(f"[TTS] voice={v} error: {e}")
        return None

    def _attach_audio(self, clip: VideoClip, audio_path: str | None) -> VideoClip:
        if not audio_path or not os.path.exists(audio_path):
            return clip
        try:
            audio = AudioFileClip(audio_path)
            if audio.duration > clip.duration:
                clip = clip.set_duration(audio.duration)
            return clip.set_audio(audio)
        except Exception as e:
            print(f"[AudioAttach] {e}")
            return clip

    # ─────────────────────────────────────────────────────────────────────────
    # FRAME COMPOSER  (for image-based fallback)
    # ─────────────────────────────────────────────────────────────────────────

    def _compose_frame(
        self, img_path: str, text: str, scene_num: int, accent: tuple, palette: list
    ) -> Image.Image:
        img  = Image.open(img_path).convert("RGB").resize((self.W, self.H), Image.LANCZOS)
        ov   = Image.new("RGBA", (self.W, self.H), (0,0,0,0))
        od   = ImageDraw.Draw(ov)
        top  = int(self.H * 0.40)
        for y in range(top, self.H):
            alpha = int(215 * (y - top) / (self.H - top))
            od.line([(0,y),(self.W,y)], fill=(0,0,0,alpha))
        img  = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        draw = ImageDraw.Draw(img)
        fl, fb = self._fonts()

        bx, by = 44, 44
        draw.ellipse([bx-22, by-22, bx+22, by+22], fill=(*accent, 220))
        draw.text((bx, by), str(scene_num), fill="white", font=fb, anchor="mm")
        draw.rectangle([0, self.H-6, self.W, self.H], fill=accent)

        if text:
            self._draw_text(draw, text.upper(), fl)
        return img

    def _draw_text(self, draw: ImageDraw.Draw, text: str, font):
        words  = text.split()
        lines, line = [], []
        for w in words:
            line.append(w)
            if len(" ".join(line)) > 22:
                lines.append(" ".join(line[:-1]))
                line = [w]
        if line:
            lines.append(" ".join(line))
        cy = self.H - 185 - (len(lines)-1)*44
        for ln in lines:
            draw.text((self.W//2+3, cy+3), ln, fill=(0,0,0,160), font=font, anchor="mm")
            draw.text((self.W//2,   cy),   ln, fill="white",      font=font, anchor="mm")
            cy += 88

    # ─────────────────────────────────────────────────────────────────────────
    # KEN-BURNS ZOOM CLIP  (for image fallback)
    # ─────────────────────────────────────────────────────────────────────────

    def _ken_burns_clip(self, frame_path: str, duration: int, idx: int) -> VideoClip:
        idx_int   = int(idx)
        direction = 1 if idx_int % 2 == 0 else -1
        W, H, FPS = self.W, self.H, self.FPS
        base_np   = np.array(
            Image.open(frame_path).convert("RGB").resize((W,H), Image.LANCZOS)
        )
        def make_frame(t: float) -> np.ndarray:
            scale  = max(1.0, min(1.06, 1.0 + 0.05*(t/max(duration,0.001))*direction))
            nw, nh = int(W*scale), int(H*scale)
            z      = Image.fromarray(base_np).resize((nw,nh), Image.BILINEAR)
            x0, y0 = (nw-W)//2, (nh-H)//2
            return np.array(z.crop((x0,y0,x0+W,y0+H)))
        try:
            return VideoClip(make_frame, duration=duration).set_fps(FPS)
        except Exception as e:
            print(f"[KenBurns] static: {e}")
            return ImageClip(frame_path).set_duration(duration)

    # ─────────────────────────────────────────────────────────────────────────
    # FALLBACK SCENE
    # ─────────────────────────────────────────────────────────────────────────

    def _fallback_scene(self, scene: dict, job_id: str, idx: int, accent: tuple) -> VideoClip:
        idx      = int(idx)
        duration = int(scene.get("duration_seconds", 10))
        query    = scene.get("luma_prompt", scene.get("visual_description", "cinematic scene"))
        img_path = self._get_image(query, job_id, idx)

        frame    = self._compose_frame(img_path, scene.get("on_screen_text",""), int(scene.get("scene_number", idx+1)), accent, ["#0F172A","#F59E0B"])
        fp       = os.path.join(TEMP_DIR, f"{job_id}_fb_{idx}.png")
        frame.save(fp)
        clip     = self._ken_burns_clip(fp, duration, idx)

        voice    = scene.get("tts_voice", _DEFAULT_VOICES[idx % len(_DEFAULT_VOICES)])
        ap       = self._tts(scene.get("narration",""), voice, job_id, idx)
        return self._attach_audio(clip, ap)

    # ─────────────────────────────────────────────────────────────────────────
    # CTA END-CARD
    # ─────────────────────────────────────────────────────────────────────────

    def _cta_clip(self, script: dict, duration: int = 8) -> VideoClip:
        palette = script.get("color_palette", ["#0F172A","#F59E0B"])
        cta     = script.get("call_to_action", {})
        title   = script.get("title",   "Your Brand")
        tagline = script.get("tagline", "")
        bg      = self._hex_rgb(palette[0])
        accent  = self._hex_rgb(palette[1] if len(palette) > 1 else "#F59E0B")

        img  = Image.new("RGB", (self.W, self.H))
        draw = ImageDraw.Draw(img)
        for y in range(self.H):
            t = y/self.H
            draw.line([(0,y),(self.W,y)], fill=(
                max(0,min(255,int(bg[0]+40*t))),
                max(0,min(255,int(bg[1]+40*t))),
                max(0,min(255,int(bg[2]+40*t))),
            ))

        bw=8
        for rect in [[0,0,bw,self.H],[self.W-bw,0,self.W,self.H],[0,0,self.W,bw],[0,self.H-bw,self.W,self.H]]:
            draw.rectangle(rect, fill=accent)

        fl_big, fb_mid = self._fonts(large=88, small=48)
        _,      fb_sm  = self._fonts(large=34, small=28)
        cx, cy = self.W//2, self.H//2

        draw.text((cx+3, cy-117), title.upper(), fill=(0,0,0,80), font=fl_big, anchor="mm")
        draw.text((cx,   cy-120), title.upper(), fill="white",     font=fl_big, anchor="mm")
        draw.rectangle([cx-170,cy-22,cx+170,cy-15], fill=accent)
        if tagline:
            draw.text((cx, cy+14), tagline, fill=(200,200,200), font=fb_sm, anchor="mm")

        cta_text = cta.get("text","Learn More")
        draw.rounded_rectangle([cx-215,cy+72,cx+215,cy+152], radius=14, fill=accent)
        draw.text((cx, cy+112), cta_text, fill="white", font=fb_mid, anchor="mm")
        if cta.get("subtext"):
            draw.text((cx, cy+195), cta["subtext"], fill=(150,150,150), font=fb_sm, anchor="mm")

        path = os.path.join(TEMP_DIR, f"cta_{uuid.uuid4().hex}.png")
        img.save(path)
        return self._ken_burns_clip(path, duration, 0)

    # ─────────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def _fonts(self, large: int = 72, small: int = 28):
        for p in [
            "C:/Windows/Fonts/arialbd.ttf","C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/verdanab.ttf","C:/Windows/Fonts/tahoma.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]:
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, large), ImageFont.truetype(p, small)
                except Exception:
                    continue
        f = ImageFont.load_default()
        return f, f

    def _hex_rgb(self, h: str) -> tuple:
        h = h.lstrip("#")
        try:
            return tuple(int(h[i:i+2], 16) for i in (0,2,4))
        except Exception:
            return (15, 23, 42)

    def _cleanup(self, job_id: str):
        for f in Path(TEMP_DIR).glob(f"{job_id}_*"):
            try: f.unlink()
            except Exception: pass
        for f in Path(TEMP_DIR).glob("cta_*.png"):
            try: f.unlink()
            except Exception: pass
        for f in Path(TEMP_DIR).glob("ov_*.png"):
            try: f.unlink()
            except Exception: pass


def job_id_safe(idx: int) -> str:
    return f"{uuid.uuid4().hex[:8]}_{idx}"