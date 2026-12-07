#!/usr/bin/env python3
"""
filmic_finish.py — Configurable Optical & Photochemical Post-Processing CLI

Applies physically motivated linear-light optical effects (lateral CA, corner
MTF softness, veiling glare, light wrap, film halation, optical vignette),
a 2383-inspired print curve with shadow unification, subtle gate weave, and
luminance-mapped 35mm grain to single videos or entire batches.

Examples:
  # Fast 1-frame side-by-side preview to tune parameters (~1.5s):
  python3 filmic_finish.py --input shot.mp4 --preview-frame 10.0 --out preview.png

  # Process a single clip (10-bit HEVC, default 'night-35mm' preset):
  python3 filmic_finish.py --input shot.mp4 --out shot_filmic.mp4

  # Batch process a folder of clips into ProRes 422 HQ for Resolve/finishing:
  python3 filmic_finish.py --input ./shots/ --output-dir ./shots_filmic/ --codec prores422hq

  # Override individual knobs or load a custom JSON config:
  python3 filmic_finish.py --input shot.mp4 --out out.mp4 --config my_look.json --grain 0.012 --halation 0.25
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class FilmicConfig:
    """All tunable optical, colour, and photochemical parameters."""

    # --- Optical (Linear Light) ---
    ca_strength: float = 0.00075        # Lateral chromatic aberration at corners (0 = off)
    corner_softness: float = 0.28       # Vintage spherical corner MTF falloff blend (0..1)
    corner_sigma: float = 1.4           # Blur radius at corners (scaled to 1080p)
    bloom_threshold: float = 0.14       # Linear-light threshold for medium light-wrap bloom
    bloom_sigma: float = 38.0           # Medium bloom radius in px (at 1080p)
    bloom_strength: float = 0.20        # Light-wrap / medium bloom intensity
    glare_threshold: float = 0.10       # Linear-light threshold for wide veiling glare
    glare_sigma: float = 180.0          # Wide veiling glare radius in px (at 1080p)
    glare_strength: float = 0.16        # Veiling glare intensity
    halation_threshold: float = 0.28    # Linear-light threshold for film-base halation
    halation_strength: float = 0.20     # Warm red-orange halation intensity
    halation_rgb: Tuple[float, float, float] = (1.0, 0.26, 0.05)
    vignette_strength: float = 0.22     # Optical corner darkening (0 = off)
    shoulder_knee: float = 0.65         # Linear highlight roll-off knee
    shoulder_compress: float = 0.75     # Highlight roll-off compression strength

    # --- Colour & Print Tone (Display Space) ---
    shadow_desat: float = 0.46          # Deep shadow desaturation (0..1, kills muddy AI shadows)
    shadow_range_lo: float = 0.04       # Luma below which shadow mask = 1.0
    shadow_range_hi: float = 0.24       # Luma above which shadow mask = 0.0
    highlight_desat: float = 0.38       # Highlight shoulder desaturation (0..1)
    shadow_tint: Tuple[float, float, float] = (-0.005, -0.002, 0.009)  # Unified cool-night shadow bias
    midhi_tint: Tuple[float, float, float] = (0.012, 0.003, -0.010)    # Warm golden upper-mid bias
    s_curve_blend: float = 0.30         # Filmic S-curve contrast blend (0..1)
    black_toe: float = 0.011            # Lifted print black floor (0 = pure black, 0.011 = velvety)
    black_toe_rgb: Tuple[float, float, float] = (0.88, 0.97, 1.12)

    # --- Motion & Photochemical Grain ---
    gate_weave_px: float = 0.35         # Sub-pixel organic gate weave amplitude (0 = off)
    grain_strength: float = 0.017       # Overall 35mm grain amplitude (0 = off)
    grain_chroma_ratio: float = 0.35    # Dye-cloud chroma grain relative to luma grain
    grain_clump_scale: float = 0.62     # Coarse grain resolution factor (lower = chunkier clumps)


PRESETS = {
    "night-35mm": FilmicConfig(),  # Exact tuned POC recipe
    "neutral-35mm": FilmicConfig(
        bloom_strength=0.14,
        glare_strength=0.10,
        halation_strength=0.14,
        shadow_desat=0.35,
        shadow_tint=(-0.002, 0.0, 0.004),
        midhi_tint=(0.006, 0.002, -0.005),
        s_curve_blend=0.22,
        black_toe=0.008,
        grain_strength=0.014,
    ),
    "clean-alexa": FilmicConfig(
        ca_strength=0.0004,
        corner_softness=0.15,
        bloom_strength=0.12,
        glare_strength=0.08,
        halation_strength=0.07,
        vignette_strength=0.14,
        shadow_desat=0.30,
        shadow_tint=(0.0, 0.0, 0.002),
        midhi_tint=(0.004, 0.001, -0.003),
        s_curve_blend=0.16,
        black_toe=0.006,
        gate_weave_px=0.0,
        grain_strength=0.009,
    ),
    "heavy-500t": FilmicConfig(
        bloom_strength=0.24,
        glare_strength=0.20,
        halation_strength=0.28,
        shadow_desat=0.52,
        s_curve_blend=0.34,
        black_toe=0.016,
        gate_weave_px=0.45,
        grain_strength=0.025,
        grain_clump_scale=0.55,
    ),
}


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def probe_video(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-show_streams", "-show_format",
        "-of", "json", path,
    ]
    data = json.loads(subprocess.check_output(cmd).decode("utf-8"))
    vstream = next(s for s in data["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in data["streams"])
    num, den = map(int, vstream["r_frame_rate"].split("/"))
    fps = num / den if den else 24.0
    duration = float(vstream.get("duration") or data["format"].get("duration") or 0.0)
    nb_frames = int(vstream["nb_frames"]) if vstream.get("nb_frames", "").isdigit() else int(round(duration * fps))
    return {
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "fps_str": vstream["r_frame_rate"],
        "fps": fps,
        "duration": duration,
        "nb_frames": nb_frames,
        "has_audio": has_audio,
    }


class FilmicProcessor:
    def __init__(self, width: int, height: int, cfg: FilmicConfig, seed: int = 42, max_frames: int = 10000):
        self.w = width
        self.h = height
        self.cfg = cfg
        self.scale = height / 1080.0  # Resolution-independent optical radii
        self.rng = np.random.default_rng(seed)

        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
        nx = (x - cx) / max(cx, 1.0)
        ny = (y - cy) / max(cy, 1.0)
        aspect = width / max(height, 1)
        r2 = (nx * nx * aspect * aspect + ny * ny) / (aspect * aspect + 1.0)
        r = np.sqrt(r2)

        self.vignette = (1.0 - cfg.vignette_strength * r2).astype(np.float32)[..., None]
        self.corner_mask = (smoothstep(0.45, 1.0, r) * cfg.corner_softness).astype(np.float32)[..., None]

        ca = cfg.ca_strength
        self.map_rx = (cx + (x - cx) * (1.0 - ca)).astype(np.float32)
        self.map_ry = (cy + (y - cy) * (1.0 - ca)).astype(np.float32)
        self.map_bx = (cx + (x - cx) * (1.0 + ca)).astype(np.float32)
        self.map_by = (cy + (y - cy) * (1.0 + ca)).astype(np.float32)

        n_weave = max(1000, max_frames + 16)
        raw_dx = self.rng.normal(0.0, 1.0, n_weave)
        raw_dy = self.rng.normal(0.0, 1.0, n_weave)
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
        self.weave_x = np.convolve(raw_dx, kernel, mode="same") * (cfg.gate_weave_px * self.scale)
        self.weave_y = np.convolve(raw_dy, kernel, mode="same") * (cfg.gate_weave_px * self.scale)

        self.hal_rgb = np.array(cfg.halation_rgb, dtype=np.float32)
        self.sh_tint = np.array(cfg.shadow_tint, dtype=np.float32)
        self.mh_tint = np.array(cfg.midhi_tint, dtype=np.float32)
        self.toe_rgb = np.array(cfg.black_toe_rgb, dtype=np.float32)

    def _fast_blur(self, img: np.ndarray, sigma_1080: float, downscale: int = 4) -> np.ndarray:
        sigma = max(0.5, sigma_1080 * self.scale)
        if downscale > 1 and min(self.w, self.h) >= downscale * 8:
            sw, sh = max(2, self.w // downscale), max(2, self.h // downscale)
            small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
            s = max(0.5, sigma / downscale)
            blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT101)
            return cv2.resize(blurred, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT101)

    def process_frame(self, rgb_display: np.ndarray, frame_idx: int = 0) -> np.ndarray:
        cfg = self.cfg

        # 1. Decode to linear light (BT.1886 2.4)
        lin = np.power(np.clip(rgb_display, 0.0, 1.0), 2.4)

        # 2. Optical stage (linear light)
        if cfg.ca_strength > 0.0:
            r_ch = cv2.remap(lin[:, :, 0], self.map_rx, self.map_ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            b_ch = cv2.remap(lin[:, :, 2], self.map_bx, self.map_by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            lin = np.stack([r_ch, lin[:, :, 1], b_ch], axis=2)

        if cfg.corner_softness > 0.0:
            cs = max(0.5, cfg.corner_sigma * self.scale)
            soft = cv2.GaussianBlur(lin, (0, 0), sigmaX=cs, sigmaY=cs)
            lin = lin * (1.0 - self.corner_mask) + soft * self.corner_mask

        add_scatter = np.zeros_like(lin)
        if cfg.bloom_strength > 0.0:
            hl_med = np.maximum(lin - cfg.bloom_threshold, 0.0)
            add_scatter += self._fast_blur(hl_med, cfg.bloom_sigma, downscale=4) * cfg.bloom_strength

        if cfg.glare_strength > 0.0:
            hl_wide = np.maximum(lin - cfg.glare_threshold, 0.0)
            add_scatter += self._fast_blur(hl_wide, cfg.glare_sigma, downscale=8) * cfg.glare_strength

        if cfg.halation_strength > 0.0:
            hl_hal = np.maximum(lin - cfg.halation_threshold, 0.0)
            hal_tight = self._fast_blur(hl_hal, 14.0, downscale=2)
            hal_mid = self._fast_blur(hl_hal, 48.0, downscale=4)
            hal_luma = (
                (0.2126 * hal_tight[:, :, 0] + 0.7152 * hal_tight[:, :, 1] + 0.0722 * hal_tight[:, :, 2]) * 0.65
                + (0.2126 * hal_mid[:, :, 0] + 0.7152 * hal_mid[:, :, 1] + 0.0722 * hal_mid[:, :, 2]) * 0.35
            )
            add_scatter += (hal_luma[..., None] * self.hal_rgb) * cfg.halation_strength

        lin = (lin + add_scatter) * self.vignette

        # 3. Filmic highlight shoulder compression (linear)
        if cfg.shoulder_compress > 0.0:
            above = np.maximum(lin - cfg.shoulder_knee, 0.0)
            lin = np.where(lin > cfg.shoulder_knee, cfg.shoulder_knee + above / (1.0 + above * cfg.shoulder_compress), lin)

        # Back to display space
        img = np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.4)

        # 4. Shadow unification & photochemical print curve
        luma = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        sh_mask = (1.0 - smoothstep(cfg.shadow_range_lo, cfg.shadow_range_hi, luma))[..., None]

        if cfg.shadow_desat > 0.0:
            img = img * (1.0 - cfg.shadow_desat * sh_mask) + luma[..., None] * (cfg.shadow_desat * sh_mask)

        if cfg.highlight_desat > 0.0:
            hi_mask = smoothstep(0.70, 0.96, luma)[..., None]
            luma2 = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2])[..., None]
            img = img * (1.0 - cfg.highlight_desat * hi_mask) + luma2 * (cfg.highlight_desat * hi_mask)

        img = img + sh_mask * self.sh_tint

        mid_hi_mask = (smoothstep(0.30, 0.65, luma) * (1.0 - smoothstep(0.85, 1.0, luma)))[..., None]
        img = img + mid_hi_mask * self.mh_tint

        img = np.clip(img, 0.0, 1.0)
        if cfg.s_curve_blend > 0.0:
            s_curve = img * img * (3.0 - 2.0 * img)
            img = img * (1.0 - cfg.s_curve_blend) + s_curve * cfg.s_curve_blend

        if cfg.black_toe > 0.0:
            img = img * (1.0 - cfg.black_toe) + cfg.black_toe * self.toe_rgb

        # 5. Sub-pixel gate weave
        if cfg.gate_weave_px > 0.0:
            dx = float(self.weave_x[frame_idx % len(self.weave_x)])
            dy = float(self.weave_y[frame_idx % len(self.weave_y)])
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

        # 6. Luminance-mapped 35mm organic grain
        if cfg.grain_strength > 0.0:
            gw = max(2, int(self.w * cfg.grain_clump_scale))
            gh = max(2, int(self.h * cfg.grain_clump_scale))
            luma_g_med = self.rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
            luma_g_med = cv2.resize(luma_g_med, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
            luma_g_fine = self.rng.normal(0.0, 1.0, (self.h, self.w)).astype(np.float32)
            luma_g = (luma_g_med * 0.72 + luma_g_fine * 0.28)[..., None]

            cw, ch = max(2, self.w // 2), max(2, self.h // 2)
            chroma_g = self.rng.normal(0.0, 1.0, (ch, cw, 3)).astype(np.float32)
            chroma_g = cv2.resize(chroma_g, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            chroma_g -= chroma_g.mean(axis=2, keepdims=True)

            luma_final = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
            grain_weight = (0.35 + 0.65 * (1.0 - smoothstep(0.15, 0.85, luma_final))) * smoothstep(0.0, 0.03, luma_final)
            grain_weight = grain_weight[..., None]

            img = img + grain_weight * (
                luma_g * cfg.grain_strength + chroma_g * (cfg.grain_strength * cfg.grain_chroma_ratio)
            )

        return np.clip(img, 0.0, 1.0)


def build_encoder_args(codec: str, w: int, h: int, fps_str: str, input_path: str, has_audio: bool, out_path: str) -> List[str]:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", fps_str, "-i", "-",
    ]
    if has_audio:
        cmd += ["-i", input_path, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]
    else:
        cmd += ["-map", "0:v:0"]

    color_flags = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]

    if codec == "hevc10":
        cmd += ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-crf", "14", "-preset", "medium", "-tag:v", "hvc1", *color_flags, "-movflags", "+faststart"]
    elif codec == "prores422hq":
        cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", *color_flags]
    elif codec == "h264":
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", "-preset", "medium", *color_flags, "-movflags", "+faststart"]
    else:
        raise ValueError(f"Unsupported codec: {codec}")

    cmd.append(out_path)
    return cmd


def render_preview_frame(input_path: str, timestamp: float, out_png: str, cfg: FilmicConfig, seed: int):
    info = probe_video(input_path)
    w, h = info["width"], info["height"]
    cmd = [
        "ffmpeg", "-v", "error", "-ss", str(timestamp), "-i", input_path,
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
    ]
    raw = subprocess.check_output(cmd)
    src = np.frombuffer(raw, dtype=np.uint16).reshape(h, w, 3).astype(np.float32) / 65535.0
    proc = FilmicProcessor(w, h, cfg, seed=seed, max_frames=64)
    out = proc.process_frame(src, frame_idx=10)

    src_u8 = (np.clip(src, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    out_u8 = (np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)

    # Side-by-side preview PNG with subtle divider and labels
    canvas = np.zeros((h, w * 2 + 2, 3), dtype=np.uint8)
    canvas[:, :w] = src_u8
    canvas[:, w : w + 2] = 68
    canvas[:, w + 2 :] = out_u8

    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)
    font_size = max(20, int(36 * h / 1080))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except Exception:
        font = ImageFont.load_default()
    pad = max(16, int(36 * h / 1080))
    for txt, x in [("ORIGINAL", pad), ("FILMIC FINISH", w + 2 + pad)]:
        draw.text((x + 2, pad + 2), txt, fill=(0, 0, 0), font=font)
        draw.text((x, pad), txt, fill=(240, 240, 240), font=font)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    pil_img.save(out_png)
    print(f"Saved preview still: {out_png} ({w*2+2}x{h})")


def process_video(input_path: str, out_path: str, cfg: FilmicConfig, codec: str, seed: int, make_sbs: bool = False):
    info = probe_video(input_path)
    w, h = info["width"], info["height"]
    proc = FilmicProcessor(w, h, cfg, seed=seed, max_frames=info["nb_frames"] + 16)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    dec_cmd = ["ffmpeg", "-v", "error", "-i", input_path, "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
    enc_cmd = build_encoder_args(codec, w, h, info["fps_str"], input_path, info["has_audio"], out_path)

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    frame_bytes = w * h * 3 * 2
    t0 = time.time()
    n = 0
    while True:
        raw = dec.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        src = np.frombuffer(raw, dtype=np.uint16).reshape(h, w, 3).astype(np.float32) / 65535.0
        out = proc.process_frame(src, frame_idx=n)
        out_u16 = (np.clip(out, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
        enc.stdin.write(out_u16.tobytes())
        n += 1
        if n % 60 == 0 or n == info["nb_frames"]:
            elapsed = max(time.time() - t0, 1e-3)
            print(f"  [{os.path.basename(input_path)}] {n}/{info['nb_frames']} frames ({n/elapsed:.1f} fps)", flush=True)

    dec.stdout.close()
    enc.stdin.close()
    dec.wait()
    if enc.wait() != 0:
        raise RuntimeError(f"FFmpeg encode failed for {out_path}")
    print(f"Finished: {out_path} ({n} frames in {time.time() - t0:.1f}s)")

    if make_sbs:
        sbs_path = str(Path(out_path).with_name(Path(out_path).stem + "_side_by_side.mp4"))
        sbs_cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", input_path, "-i", out_path,
            "-filter_complex", "[0:v]pad=iw+2:ih:0:0:color=0x444444[l];[l][1:v]hstack=inputs=2[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15", "-preset", "fast",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", sbs_path,
        ]
        subprocess.check_call(sbs_cmd)
        print(f"Finished side-by-side: {sbs_path}")


def load_config(preset: str, config_path: Optional[str], args: argparse.Namespace) -> FilmicConfig:
    cfg = FilmicConfig(**asdict(PRESETS[preset]))
    if config_path:
        with open(config_path, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        valid_names = {fld.name for fld in fields(FilmicConfig)}
        for k, v in overrides.items():
            if k not in valid_names:
                raise ValueError(f"Unknown config key '{k}' in {config_path}")
            setattr(cfg, k, tuple(v) if isinstance(v, list) else v)

    # Direct CLI knob overrides
    cli_map = {
        "grain": "grain_strength",
        "halation": "halation_strength",
        "bloom": "bloom_strength",
        "glare": "glare_strength",
        "shadow_desat": "shadow_desat",
        "black_toe": "black_toe",
        "s_curve": "s_curve_blend",
        "vignette": "vignette_strength",
        "ca": "ca_strength",
        "weave": "gate_weave_px",
    }
    for arg_name, cfg_name in cli_map.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            setattr(cfg, cfg_name, val)
    return cfg


def collect_inputs(input_arg: str, pattern: str) -> List[str]:
    p = Path(input_arg)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        files = sorted(str(x) for x in p.glob(pattern) if x.is_file())
        return files
    # Glob expression passed directly
    return sorted(glob.glob(input_arg))


def main():
    parser = argparse.ArgumentParser(description="Optical & photochemical filmic finishing pipeline (single or batch).")
    parser.add_argument("--input", required=True, help="Input video file, directory, or glob pattern")
    parser.add_argument("--out", help="Output file path (single file or --preview-frame PNG)")
    parser.add_argument("--output-dir", help="Output directory for batch mode")
    parser.add_argument("--glob", default="*.mp4", help="Filename pattern when --input is a directory (default: *.mp4)")
    parser.add_argument("--suffix", default="_filmic", help="Filename suffix in batch mode (default: _filmic)")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="night-35mm", help="Built-in look preset")
    parser.add_argument("--config", help="Path to JSON config file overriding preset values")
    parser.add_argument("--dump-config", help="Write the active resolved config to a JSON file and exit")
    parser.add_argument("--codec", choices=["hevc10", "prores422hq", "h264"], default="hevc10", help="Output codec")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic grain/weave")
    parser.add_argument("--preview-frame", type=float, default=None, help="Render a fast 1-frame side-by-side PNG at this timestamp (seconds)")
    parser.add_argument("--side-by-side", action="store_true", help="Also emit a side-by-side comparison MP4 per clip")
    parser.add_argument("--skip-existing", action="store_true", help="Skip clips whose output file already exists")

    # Quick-tweak CLI knobs
    parser.add_argument("--grain", type=float, default=None, help="Grain strength (e.g. 0.017)")
    parser.add_argument("--halation", type=float, default=None, help="Film halation strength (e.g. 0.20)")
    parser.add_argument("--bloom", type=float, default=None, help="Light-wrap / medium bloom strength (e.g. 0.20)")
    parser.add_argument("--glare", type=float, default=None, help="Wide veiling glare strength (e.g. 0.16)")
    parser.add_argument("--shadow-desat", type=float, default=None, help="Deep shadow desaturation 0..1 (e.g. 0.46)")
    parser.add_argument("--black-toe", type=float, default=None, help="Lifted print black floor (e.g. 0.011)")
    parser.add_argument("--s-curve", type=float, default=None, help="Filmic S-curve blend 0..1 (e.g. 0.30)")
    parser.add_argument("--vignette", type=float, default=None, help="Optical vignette strength (e.g. 0.22)")
    parser.add_argument("--ca", type=float, default=None, help="Lateral chromatic aberration (e.g. 0.00075)")
    parser.add_argument("--weave", type=float, default=None, help="Gate weave amplitude in px (e.g. 0.35)")

    args = parser.parse_args()
    cfg = load_config(args.preset, args.config, args)

    if args.dump_config:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_config)), exist_ok=True)
        with open(args.dump_config, "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)
        print(f"Wrote config: {args.dump_config}")
        return

    inputs = collect_inputs(args.input, args.glob)
    if not inputs:
        print(f"No matching input files for: {args.input}", file=sys.stderr)
        sys.exit(1)

    if args.preview_frame is not None:
        out_png = args.out or str(Path(inputs[0]).with_name(Path(inputs[0]).stem + "_preview.png"))
        render_preview_frame(inputs[0], args.preview_frame, out_png, cfg, args.seed)
        return

    ext = ".mov" if args.codec == "prores422hq" else ".mp4"
    if len(inputs) == 1 and args.out and not args.output_dir:
        process_video(inputs[0], args.out, cfg, args.codec, args.seed, make_sbs=args.side_by_side)
        return

    out_dir = Path(args.output_dir) if args.output_dir else Path(inputs[0]).parent / "filmic_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Batch processing {len(inputs)} clip(s) -> {out_dir} (preset={args.preset}, codec={args.codec})")
    for idx, inp in enumerate(inputs, 1):
        out_file = str(out_dir / f"{Path(inp).stem}{args.suffix}{ext}")
        if args.skip_existing and os.path.exists(out_file):
            print(f"[{idx}/{len(inputs)}] Skipping existing: {out_file}")
            continue
        print(f"[{idx}/{len(inputs)}] Processing {inp}")
        process_video(inp, out_file, cfg, args.codec, args.seed + idx - 1, make_sbs=args.side_by_side)


if __name__ == "__main__":
    main()
