#!/usr/bin/env python3
"""
repairs.py -- QC-parity repair executors for video-finish-worker (cloud + local).

Implements the exact repair catalogue shared with cyclops-QC (`cyclops.finish.operations`):
  - repair.conform          : CFR cadence, zero start PTS, progressive deinterlace, even/target size, clean streams
  - repair.colour_tags      : stamp verified BT.709 limited tags or rescale full->limited BT.709
  - repair.luma_offset      : 10-bit legal luma shift on inclusive frame range + optional pixel ROI
  - repair.legalize_signal  : 10-bit YUV broadcast legalization (soft_knee or hard_clip -> BRNG == 0)
  - repair.audio_sync       : signed audio offset shift/trim -> 24-bit 48 kHz PCM (pcm_s24le)
  - repair.audio_loudnorm   : two-pass EBU R128 loudness & true-peak repair -> 24-bit 48 kHz PCM (pcm_s24le)

Pure stdlib + NumPy + FFmpeg (no PyTorch dependency, compatible with both GPU and CPU-slim images).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


PHASE1_REPAIR_IDS = frozenset({
    "repair.conform",
    "repair.colour_tags",
    "repair.luma_offset",
    "repair.legalize_signal",
    "repair.audio_sync",
    "repair.audio_loudnorm",
})

BT709_OUT_TAGS = [
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-colorspace", "bt709",
    "-color_range", "tv",
]


def _is_finite_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _valid_rational(value: Any) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+/[1-9][0-9]*", value):
        return False
    try:
        return Fraction(value) > 0
    except (ValueError, ZeroDivisionError):
        return False


WINDOW_REPAIRS = frozenset({"repair.deflicker", "repair.chroma_balance", "repair.pse_attenuate"})


def apply_window(y, uv, operation, index):
    """Apply a reviewed, inclusive native-frame correction in 10-bit code units."""
    import numpy as np

    p = operation["parameters"]
    if not p["start_frame"] <= index <= p["end_frame"]:
        return y, uv

    def shift(plane, amount, high):
        if not amount:
            return plane
        return np.clip(plane.astype(np.int32) + amount, 64, high).astype(plane.dtype)

    if operation["id"] == "repair.deflicker":
        delta = p["offsets"][index - p["start_frame"]]
        return shift(y, delta, 940), uv
    if operation["id"] == "repair.chroma_balance":
        return y, np.stack([shift(uv[0], p["cb"], 960), shift(uv[1], p["cr"], 960)])
    if operation["id"] != "repair.pse_attenuate":
        raise ValueError("Unknown window repair")
    # Reduce luma and colour contrast toward mid-grey. This cannot certify safety.
    amount = p["amount"]
    if p["fade_frames"]:
        edge = min(index - p["start_frame"], p["end_frame"] - index)
        amount *= min(1.0, (edge + 1) / (p["fade_frames"] + 1))
    if amount == 0:
        return y, uv

    def attenuate(plane, neutral):
        return np.rint(plane.astype(np.float64) * (1 - amount) + neutral * amount).astype(plane.dtype)

    return attenuate(y, 502), attenuate(uv, 512)


def normalize_repair_step(step: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and apply defaults for one repair operation dict."""
    if not isinstance(step, dict) or step.get("id") not in (PHASE1_REPAIR_IDS | WINDOW_REPAIRS):
        raise ValueError(f"Unsupported repair operation: {step!r}")
    ident = step["id"]
    if ident in WINDOW_REPAIRS:
        p = step.get("parameters")
        version = step.get("version", 1)
        if (type(version) is not int or version != 1 or not isinstance(p, dict)
                or set(step) - {"id", "version", "parameters"}):
            raise ValueError(f"Invalid {ident} operation")
        p = p.copy()
        keys = {"start_frame", "end_frame"}
        if any(type(p.get(k)) is not int or not 0 <= p[k] < 2**31 for k in keys):
            raise ValueError("Expected integer frame indices")
        count = p["end_frame"] - p["start_frame"] + 1
        if count <= 0:
            raise ValueError("Empty repair interval")
        if ident == "repair.deflicker":
            keys.add("offsets")
            values = p.get("offsets")
            if not isinstance(values, list) or not len(values) == count <= 65536:
                raise ValueError("Expected one offset per frame")
        elif ident == "repair.chroma_balance":
            keys.update(("cb", "cr"))
            values = [p.get("cb"), p.get("cr")]
        else:
            keys.update(("amount", "fade_frames"))
            fade = p.setdefault("fade_frames", 0)
            if (not _is_finite_number(p.get("amount")) or not 0 <= p["amount"] <= 1
                    or type(fade) is not int or not 0 <= 2 * fade < count):
                raise ValueError("Invalid attenuation or fade length")
            values = []
        if set(p) != keys or any(type(v) is not int or abs(v) > 64 for v in values):
            raise ValueError("Expected signed 10-bit code offsets between -64 and 64")
        return {"id": ident, "version": 1, "parameters": p}
    params = dict(step.get("parameters") or {})
    if ident == "repair.conform":
        out: Dict[str, Any] = {
            "deinterlace": bool(params.get("deinterlace", False)),
            "even_dimensions": bool(params.get("even_dimensions", True)),
            "reset_pts": bool(params.get("reset_pts", True)),
            "drop_extra_streams": bool(params.get("drop_extra_streams", True)),
        }
        if params.get("target_fps") is not None:
            if not _valid_rational(params["target_fps"]):
                raise ValueError("repair.conform.target_fps must be a positive rational string, e.g. '25/1'")
            out["target_fps"] = params["target_fps"]
        for dim in ("target_width", "target_height"):
            if params.get(dim) is not None:
                v = params[dim]
                if type(v) is not int or v < 2 or v % 2 != 0:
                    raise ValueError(f"repair.conform.{dim} must be an even integer >= 2")
                out[dim] = v
        return {"id": ident, "version": int(step.get("version", 1)), "parameters": out}

    if ident == "repair.colour_tags":
        mode = params.get("mode", "stamp_bt709_limited")
        if mode not in ("stamp_bt709_limited", "full_to_limited"):
            raise ValueError(f"repair.colour_tags.mode invalid: {mode!r}")
        src_matrix = params.get("source_matrix", "bt709")
        if src_matrix not in ("bt709", "smpte170m", "bt470bg"):
            raise ValueError(f"repair.colour_tags.source_matrix invalid: {src_matrix!r}")
        return {
            "id": ident,
            "version": int(step.get("version", 1)),
            "parameters": {"mode": mode, "source_matrix": src_matrix},
        }

    if ident == "repair.legalize_signal":
        mode = params.get("mode", "soft_knee")
        if mode not in ("soft_knee", "hard_clip"):
            raise ValueError(f"repair.legalize_signal.mode invalid: {mode!r}")
        knee = float(params.get("knee", 0.03))
        if not _is_finite_number(knee) or not (0.0 <= knee <= 0.15):
            raise ValueError("repair.legalize_signal.knee must be in [0.0, 0.15]")
        return {
            "id": ident,
            "version": int(step.get("version", 1)),
            "parameters": {"mode": mode, "knee": knee},
        }

    if ident == "repair.luma_offset":
        for req in ("offset", "start_frame", "end_frame"):
            if req not in params:
                raise ValueError(f"repair.luma_offset missing required parameter: {req}")
        offset = float(params["offset"])
        if not _is_finite_number(offset) or not (-1.0 <= offset <= 1.0):
            raise ValueError("repair.luma_offset.offset must be in [-1, 1]")
        sf, ef = params["start_frame"], params["end_frame"]
        if type(sf) is not int or type(ef) is not int or sf < 0 or ef < sf:
            raise ValueError("repair.luma_offset requires 0 <= start_frame <= end_frame")
        out_luma: Dict[str, Any] = {"offset": offset, "start_frame": sf, "end_frame": ef}
        if params.get("roi") is not None:
            roi = params["roi"]
            if not isinstance(roi, dict) or not all(type(roi.get(k)) is int for k in ("x", "y", "width", "height")):
                raise ValueError("repair.luma_offset.roi requires integer x, y, width, height")
            out_luma["roi"] = {k: roi[k] for k in ("x", "y", "width", "height")}
        return {"id": ident, "version": int(step.get("version", 1)), "parameters": out_luma}

    if ident == "repair.audio_sync":
        if "offset_seconds" not in params or not _is_finite_number(params["offset_seconds"]):
            raise ValueError("repair.audio_sync requires finite offset_seconds")
        off = float(params["offset_seconds"])
        if not (-60.0 <= off <= 60.0):
            raise ValueError("repair.audio_sync.offset_seconds must be in [-60, 60]")
        sr = int(params.get("sample_rate", 48000))
        if sr not in (44100, 48000, 96000):
            raise ValueError("repair.audio_sync.sample_rate must be 44100, 48000, or 96000")
        out_sync: Dict[str, Any] = {"offset_seconds": off, "sample_rate": sr}
        if params.get("stream_index") is not None:
            out_sync["stream_index"] = int(params["stream_index"])
        return {"id": ident, "version": int(step.get("version", 1)), "parameters": out_sync}

    # repair.audio_loudnorm
    target_lufs = float(params.get("target_lufs", -23.0))
    tp_max = float(params.get("true_peak_max_dbtp", -1.0))
    target_lra = float(params.get("target_lra", 7.0))
    sr = int(params.get("sample_rate", 48000))
    if not (-70.0 <= target_lufs <= -5.0):
        raise ValueError("repair.audio_loudnorm.target_lufs must be in [-70, -5]")
    if not (-9.0 <= tp_max <= 0.0):
        raise ValueError("repair.audio_loudnorm.true_peak_max_dbtp must be in [-9, 0]")
    if not (1.0 <= target_lra <= 20.0):
        raise ValueError("repair.audio_loudnorm.target_lra must be in [1, 20]")
    if sr not in (44100, 48000, 96000):
        raise ValueError("repair.audio_loudnorm.sample_rate must be 44100, 48000, or 96000")
    out_ln: Dict[str, Any] = {
        "target_lufs": target_lufs,
        "true_peak_max_dbtp": tp_max,
        "target_lra": target_lra,
        "sample_rate": sr,
    }
    if params.get("stream_index") is not None:
        out_ln["stream_index"] = int(params["stream_index"])
    return {"id": ident, "version": int(step.get("version", 1)), "parameters": out_ln}


def _probe_streams(path: Path) -> Dict[str, Any]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    return json.loads(out)


def apply_legalize_yuv10(
    y: np.ndarray, uv: np.ndarray, *, mode: str = "soft_knee", knee: float = 0.03
) -> Tuple[np.ndarray, np.ndarray]:
    """Legalize 10-bit planar Y (H, W) and UV (2, H, W//2) to strict BT.709 limited range.

    Guarantees Y in [64, 940] and U/V in [64, 960] (FFmpeg signalstats BRNG == 0.0).
    """
    if mode == "hard_clip" or knee <= 0.0:
        y_out = np.clip(y.astype(np.int32), 64, 940).astype("<u2")
        uv_out = np.clip(uv.astype(np.int32), 64, 960).astype("<u2")
        return y_out, uv_out

    k_y = float(knee) * 876.0
    yf = y.astype(np.float32)
    hi_start = 940.0 - k_y
    lo_end = 64.0 + k_y

    # Smooth monotonic shoulder roll-off into [hi_start, 940] and toe roll-off into [64, lo_end]
    hi_mask = yf > hi_start
    if np.any(hi_mask):
        t = (yf[hi_mask] - hi_start) / max(k_y, 1e-6)
        yf[hi_mask] = hi_start + k_y * (t / (1.0 + t))
    lo_mask = yf < lo_end
    if np.any(lo_mask):
        t = (lo_end - yf[lo_mask]) / max(k_y, 1e-6)
        yf[lo_mask] = lo_end - k_y * (t / (1.0 + t))
    y_out = np.clip(np.rint(yf), 64.0, 940.0).astype("<u2")

    k_uv = float(knee) * 896.0
    uvf = uv.astype(np.float32)
    uv_hi = 960.0 - k_uv
    uv_lo = 64.0 + k_uv
    uhi = uvf > uv_hi
    if np.any(uhi):
        t = (uvf[uhi] - uv_hi) / max(k_uv, 1e-6)
        uvf[uhi] = uv_hi + k_uv * (t / (1.0 + t))
    ulo = uvf < uv_lo
    if np.any(ulo):
        t = (uv_lo - uvf[ulo]) / max(k_uv, 1e-6)
        uvf[ulo] = uv_lo - k_uv * (t / (1.0 + t))
    uv_out = np.clip(np.rint(uvf), 64.0, 960.0).astype("<u2")
    return y_out, uv_out


def apply_luma_offset_y10(y: np.ndarray, params: Dict[str, Any], frame_idx: int) -> np.ndarray:
    """Exact 10-bit legal luma offset matching cyclops.finish.operations.apply_repair_y."""
    result = y.copy()
    if not (params["start_frame"] <= frame_idx <= params["end_frame"]):
        return result
    roi = params.get("roi")
    target = result
    if roi is not None:
        x, top = roi["x"], roi["y"]
        right, bottom = x + roi["width"], top + roi["height"]
        if right > y.shape[1] or bottom > y.shape[0]:
            raise ValueError("Repair ROI exceeds source frame dimensions")
        target = result[top:bottom, x:right]
    delta = round(float(params["offset"]) * 876.0)
    if delta:
        target[:] = np.clip(target.astype(np.int32) + delta, 64, 940).astype("<u2")
    return result


def _run_video_conform_and_colour(
    src: Path,
    dst: Path,
    conform_cfg: Optional[Dict[str, Any]],
    colour_cfg: Optional[Dict[str, Any]],
    threads: int,
) -> Dict[str, Any]:
    info = _probe_streams(src)
    v = next(s for s in info["streams"] if s.get("codec_type") == "video")
    src_w, src_h = int(v["width"]), int(v["height"])

    vf_parts: List[str] = []
    if conform_cfg:
        if conform_cfg.get("deinterlace"):
            vf_parts.append("yadif=mode=0:parity=-1:deint=0")
        if conform_cfg.get("target_fps"):
            vf_parts.append(f"fps={conform_cfg['target_fps']}")
        tw, th = conform_cfg.get("target_width"), conform_cfg.get("target_height")
        if tw or th:
            out_w = int(tw) if tw else (src_w + (src_w % 2))
            out_h = int(th) if th else (src_h + (src_h % 2))
            vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp")
        elif conform_cfg.get("even_dimensions", True) and (src_w % 2 != 0 or src_h % 2 != 0):
            vf_parts.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
        if conform_cfg.get("reset_pts", True):
            vf_parts.append("setpts=PTS-STARTPTS")

    if colour_cfg and colour_cfg.get("mode") == "full_to_limited":
        src_mat = colour_cfg.get("source_matrix", "bt709")
        vf_parts.append(
            f"scale=in_range=pc:out_range=tv:in_color_matrix={src_mat}:out_color_matrix=bt709"
            ":flags=accurate_rnd+full_chroma_int+full_chroma_inp"
        )
    vf_parts.append("format=yuv422p10le")
    vf_parts.append("setparams=field_mode=prog:colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")

    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-threads", str(threads), "-i", str(src),
        "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", ",".join(vf_parts),
        "-c:v", "ffv1", "-level", "3", "-slicecrc", "1",
        "-pix_fmt", "yuv422p10le", "-field_order", "progressive",
        *BT709_OUT_TAGS,
        "-fps_mode", "cfr" if (conform_cfg and conform_cfg.get("target_fps")) else "passthrough",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    out_v = next(s for s in _probe_streams(dst)["streams"] if s.get("codec_type") == "video")
    return {
        "width": int(out_v["width"]),
        "height": int(out_v["height"]),
        "fps": out_v.get("r_frame_rate"),
        "pix_fmt": out_v.get("pix_fmt"),
        "color_range": out_v.get("color_range"),
        "color_space": out_v.get("color_space"),
    }


def _run_video_pixel_repairs(
    src: Path,
    dst: Path,
    pixel_steps: List[Dict[str, Any]],
    threads: int,
) -> Dict[str, Any]:
    """Stream 10-bit yuv422p10le frames through ordered luma_offset and legalize_signal steps."""
    info = _probe_streams(src)
    v = next(s for s in info["streams"] if s.get("codec_type") == "video")
    w, h = int(v["width"]), int(v["height"])
    fps = v.get("avg_frame_rate")
    if not fps or fps == "0/0":
        fps = v["r_frame_rate"]
    y_count = w * h
    frame_bytes = w * h * 4  # yuv422p10le: 2 bytes * (W*H + W*H/2 + W*H/2)

    dec = subprocess.Popen([
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror",
        "-threads", "1", "-i", str(src),
        "-map", "0:v:0", "-an",
        "-vf", "format=yuv422p10le",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-",
    ], stdout=subprocess.PIPE)
    enc = subprocess.Popen([
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-threads", str(threads),
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-s", f"{w}x{h}", "-r", fps,
        "-i", "-",
        "-vf", "setparams=field_mode=prog:colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
        "-c:v", "ffv1", "-level", "3", "-slicecrc", "1",
        "-pix_fmt", "yuv422p10le", "-field_order", "progressive",
        *BT709_OUT_TAGS,
        str(dst),
    ], stdin=subprocess.PIPE)

    frames = 0
    clipped_before = 0
    clipped_after = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) != frame_bytes:
                raise RuntimeError("Truncated frame during 10-bit pixel repair")
            planes = np.frombuffer(buf, dtype="<u2")
            y = planes[:y_count].reshape(h, w).copy()
            uv = planes[y_count:].reshape(2, h, w // 2).copy()
            clipped_before += int(np.count_nonzero((y < 64) | (y > 940))) + int(np.count_nonzero((uv < 64) | (uv > 960)))
            for step in pixel_steps:
                if step["id"] in WINDOW_REPAIRS:
                    y, uv = apply_window(y, uv, step, frames)
                elif step["id"] == "repair.luma_offset":
                    y = apply_luma_offset_y10(y, step["parameters"], frames)
                elif step["id"] == "repair.legalize_signal":
                    p = step["parameters"]
                    y, uv = apply_legalize_yuv10(y, uv, mode=p["mode"], knee=p["knee"])
            clipped_after += int(np.count_nonzero((y < 64) | (y > 940))) + int(np.count_nonzero((uv < 64) | (uv > 960)))
            enc.stdin.write(y.astype("<u2", copy=False).tobytes() + uv.astype("<u2", copy=False).tobytes())
            frames += 1
    finally:
        dec.stdout.close()
        enc.stdin.close()
        rc_d, rc_e = dec.wait(), enc.wait()
        if rc_d != 0 or rc_e != 0:
            raise RuntimeError(f"10-bit pixel repair pipe failed (dec={rc_d}, enc={rc_e})")

    if any(s["id"] in WINDOW_REPAIRS and s["parameters"]["end_frame"] >= frames for s in pixel_steps):
        raise ValueError("Window exceeds decoded frame count")
    return {
        "frames": frames,
        "illegal_samples_before": clipped_before,
        "illegal_samples_after": clipped_after,
    }


def _measure_loudnorm_pass1(src: Path, audio_map: str, af_prefix: str, target_lufs: float, tp_max: float, lra: float) -> Optional[Dict[str, str]]:
    filt = f"loudnorm=I={target_lufs}:TP={tp_max}:LRA={lra}:print_format=json"
    if af_prefix:
        filt = f"{af_prefix},{filt}"
    proc = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "info",
        "-i", str(src), "-map", audio_map, "-vn",
        "-af", filt, "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    m = re.search(r'\{\s*"input_i".*?\}', proc.stderr, re.S)
    if not m:
        return None
    data = json.loads(m.group())
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        try:
            v = float(data.get(key, "nan"))
            if not math.isfinite(v):
                return None
        except (TypeError, ValueError):
            return None
    return data


def _run_audio_repairs(
    src: Path,
    dst_audio: Path,
    sync_cfg: Optional[Dict[str, Any]],
    loudnorm_cfg: Optional[Dict[str, Any]],
    reset_pts: bool,
) -> Dict[str, Any]:
    """Repair audio sync and/or loudness and encode to 24-bit 48 kHz uncompressed PCM (pcm_s24le)."""
    info = _probe_streams(src)
    audios = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    if not audios:
        return {"audio_repaired": False, "reason": "Source has no audio stream"}

    sample_rate = 48000
    if loudnorm_cfg:
        sample_rate = int(loudnorm_cfg.get("sample_rate", 48000))
    elif sync_cfg:
        sample_rate = int(sync_cfg.get("sample_rate", 48000))

    # Build per-stream filter graph so multi-track audio is preserved cleanly
    target_stream = None
    if loudnorm_cfg and loudnorm_cfg.get("stream_index") is not None:
        target_stream = int(loudnorm_cfg["stream_index"])
    elif sync_cfg and sync_cfg.get("stream_index") is not None:
        target_stream = int(sync_cfg["stream_index"])

    filter_chains: List[str] = []
    maps: List[str] = []
    measurements: List[Dict[str, Any]] = []

    for out_idx, stream in enumerate(audios):
        s_idx = int(stream["index"])
        apply_here = target_stream is None or target_stream == s_idx
        parts: List[str] = []
        if reset_pts:
            parts.append("asetpts=PTS-STARTPTS")
        if apply_here and sync_cfg:
            off = float(sync_cfg["offset_seconds"])
            if off > 1e-6:
                ms = int(round(off * 1000.0))
                parts.append(f"adelay={ms}:all=1")
            elif off < -1e-6:
                parts.append(f"atrim=start={abs(off):.6f},asetpts=PTS-STARTPTS")

        prefix_str = ",".join(parts)
        if apply_here and loudnorm_cfg:
            ti = float(loudnorm_cfg["target_lufs"])
            tp = float(loudnorm_cfg["true_peak_max_dbtp"])
            lra = float(loudnorm_cfg["target_lra"])
            m = _measure_loudnorm_pass1(src, f"0:{s_idx}", prefix_str, ti, tp, lra)
            if m is not None:
                parts.append(
                    f"loudnorm=I={ti}:TP={tp}:LRA={lra}"
                    f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
                    f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
                    f":offset={m['target_offset']}:linear=true"
                )
                measurements.append({"stream_index": s_idx, "mode": "two_pass_linear", "pass1": m})
            else:
                parts.append(f"loudnorm=I={ti}:TP={tp}:LRA={lra}")
                measurements.append({"stream_index": s_idx, "mode": "single_pass_dynamic", "pass1": None})

        parts.append(f"aresample={sample_rate}")
        label = f"aout{out_idx}"
        filter_chains.append(f"[0:{s_idx}]{','.join(parts)}[{label}]")
        maps.extend(["-map", f"[{label}]"])

    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-i", str(src),
        "-filter_complex", ";".join(filter_chains),
        *maps,
        "-c:a", "pcm_s24le", "-ar", str(sample_rate),
        str(dst_audio),
    ]
    subprocess.run(cmd, check=True)
    return {
        "audio_repaired": True,
        "audio_codec": "pcm_s24le",
        "audio_sample_rate": sample_rate,
        "streams_processed": len(audios),
        "loudnorm": measurements,
    }


def requires_hdr_workflow(video):
    """Reject wide-gamut signals even when the primaries or transfer tag is missing."""
    return any(str(video.get(key, "")).strip().lower() in values for key, values in (
        ("color_transfer", {"smpte2084", "arib-std-b67", "bt2020-10", "bt2020-12"}),
        ("color_primaries", {"bt2020"}),
        ("color_space", {"bt2020nc", "bt2020c"}),
    ))


def run_repairs(
    src: Path,
    dst_video: Path,
    dst_audio: Path,
    steps: List[Dict[str, Any]],
    workdir: Path,
    threads: int = 4,
) -> Dict[str, Any]:
    """Execute an ordered list of QC-parity repairs.

    Returns telemetry dict including `video_path` (src or dst_video) and
    `audio_path` (dst_audio if audio was repaired, else None meaning stream-copy original audio).
    """
    normalized = [normalize_repair_step(s) for s in steps]
    streams = _probe_streams(src)["streams"]
    if any(requires_hdr_workflow(v) for v in streams if v.get("codec_type") == "video"):
        raise ValueError("HDR/BT.2020 input requires a separate workflow before SDR repairs")
    conform_cfg: Optional[Dict[str, Any]] = None
    colour_cfg: Optional[Dict[str, Any]] = None
    pixel_steps: List[Dict[str, Any]] = []
    sync_cfg: Optional[Dict[str, Any]] = None
    loudnorm_cfg: Optional[Dict[str, Any]] = None

    for step in normalized:
        ident = step["id"]
        if ident == "repair.conform":
            conform_cfg = step["parameters"]
        elif ident == "repair.colour_tags":
            colour_cfg = step["parameters"]
        elif ident in WINDOW_REPAIRS or ident in ("repair.luma_offset", "repair.legalize_signal"):
            pixel_steps.append(step)
        elif ident == "repair.audio_sync":
            sync_cfg = step["parameters"]
        elif ident == "repair.audio_loudnorm":
            loudnorm_cfg = step["parameters"]

    telemetry: Dict[str, Any] = {
        "steps": [s["id"] for s in normalized],
        "video_modified": False,
        "audio_repaired": False,
        "video_path": str(src),
        "audio_path": None,
    }

    if any(s["id"] in WINDOW_REPAIRS for s in pixel_steps) and (conform_cfg or {}).get("target_fps"):
        raise ValueError("Conform frame rate separately before a native-frame window repair")
    if any(s["id"] == "repair.pse_attenuate" for s in pixel_steps):
        telemetry["warning"] = "Mitigation only. Re-screen and review the full result. No safety certification."
    cur_video = src
    if conform_cfg is not None or colour_cfg is not None:
        mid_video = (workdir / "repair_01_conform.mkv") if pixel_steps else dst_video
        telemetry["conform"] = _run_video_conform_and_colour(cur_video, mid_video, conform_cfg, colour_cfg, threads)
        cur_video = mid_video
        telemetry["video_modified"] = True
        telemetry["video_path"] = str(cur_video)

    if pixel_steps:
        telemetry["pixel"] = _run_video_pixel_repairs(cur_video, dst_video, pixel_steps, threads)
        cur_video = dst_video
        telemetry["video_modified"] = True
        telemetry["video_path"] = str(cur_video)

    need_audio_repair = (sync_cfg is not None) or (loudnorm_cfg is not None)
    if need_audio_repair:
        audio_info = _run_audio_repairs(
            src,
            dst_audio,
            sync_cfg,
            loudnorm_cfg,
            reset_pts=bool(conform_cfg.get("reset_pts", True)) if conform_cfg else True,
        )
        telemetry["audio"] = audio_info
        if audio_info.get("audio_repaired"):
            telemetry["audio_repaired"] = True
            telemetry["audio_path"] = str(dst_audio)

    return telemetry
