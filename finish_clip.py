#!/usr/bin/env python3
"""
finish_clip.py — Unified One-Clip-In -> One-Clip-Out Video Finishing Runner

Stages (each optional and toggleable via --recipe JSON):
  1. repair    : RAFT-Large optical flow + 16-bit period-4 comb-null + deband (batch_repair.py)
  2. firelight : Optional flicker plug-in sub-process
  3. grade     : Pure-Python float32 / OpenColorIO grade ('y_curve', 'cdl_soft_toe', 'cube', 'ocio', or 'none')
  4. filmic    : Pure-Python float32 optical/35mm finish ('filmic', 'roughen', or 'none')
  5. deliver   : ProRes 422 HQ or DNxHR HQX 10-bit BT.709 master + optional review MP4 + verification

Every FFmpeg call explicitly tags input and output as BT.709 / TV range.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BT709_IN_TAGS = [
    "-color_range", "tv",
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
]
BT709_OUT_TAGS = [
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-colorspace", "bt709",
    "-color_range", "tv",
]
SETPARAMS_10BIT = (
    "format=yuv422p10le,"
    "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
)
YUV_TO_RGB48_BT709 = (
    "scale=in_color_matrix=bt709:in_range=tv:out_range=full"
    ":flags=accurate_rnd+full_chroma_int+full_chroma_inp,"
    "format=rgb48le"
)
RGB48_TO_YUV10_BT709 = (
    "scale=in_range=full:out_color_matrix=bt709:out_range=tv"
    ":flags=accurate_rnd+full_chroma_int+full_chroma_inp,"
    "format=yuv422p10le,"
    "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
)


def log(msg: str) -> None:
    print(f"[finish_clip] {msg}", flush=True)


def ensure_homebrew_ffmpeg_symlink() -> None:
    if sys.platform == "darwin":
        return
    hb = Path("/opt/homebrew/bin")
    hb.mkdir(parents=True, exist_ok=True)
    for tool in ("ffmpeg", "ffprobe"):
        dst = hb / tool
        if not dst.exists():
            src = shutil.which(tool)
            if src:
                dst.symlink_to(src)


def probe_video(path: Path) -> Dict[str, Any]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_frames,duration,"
        "color_range,color_space,color_transfer,color_primaries",
        "-of", "json", str(path),
    ])
    return json.loads(out)["streams"][0]


def probe_audio_and_timecode(path: Path) -> Dict[str, Any]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries",
        "format_tags=timecode:stream=codec_type,codec_name,sample_rate,channels:stream_tags=timecode",
        "-of", "json", str(path),
    ])
    data = json.loads(out)
    audio_streams = []
    def timecode_tag(stream):
        # Matroska reports tag names in uppercase.
        return next((value for key, value in (stream.get("tags") or {}).items()
                     if key.lower() == "timecode"), None)

    timecode = timecode_tag(data.get("format", {}))
    for s in data.get("streams", []):
        if s.get("codec_type") == "audio":
            audio_streams.append({
                "codec_name": s.get("codec_name"),
                "sample_rate": s.get("sample_rate"),
                "channels": s.get("channels"),
            })
        if not timecode:
            tc = timecode_tag(s)
            if tc:
                timecode = tc
    return {
        "has_audio": len(audio_streams) > 0,
        "audio_streams": audio_streams,
        "timecode": timecode,
    }


def decode_check(path: Path) -> bool:
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if r.returncode != 0 or r.stderr.strip():
        log(f"DECODE CHECK FAILED on {path}: {r.stderr.strip()}")
        return False
    return True


def frame_telemetry(path: Path, frame_indices=(0, 24, 49)) -> Dict[str, Any]:
    info = probe_video(path)
    w, h = int(info["width"]), int(info["height"])
    nb = int(info.get("nb_frames") or 0)
    idxs = sorted({min(i, max(0, nb - 1)) for i in frame_indices}) if nb > 0 else [0]
    sel = "+".join(f"eq(n,{i})" for i in idxs)
    cmd = [
        "ffmpeg", "-v", "error", *BT709_IN_TAGS, "-i", str(path),
        "-vf", f"select='{sel}'", "-fps_mode", "vfr",
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-",
    ]
    raw = subprocess.check_output(cmd)
    y_sz = w * h
    uv_sz = (w // 2) * h
    fsz = y_sz + 2 * uv_sz
    arr = np.frombuffer(raw, dtype=np.uint16)
    n = len(arr) // fsz
    stats = {}
    for k in range(n):
        f = arr[k * fsz:(k + 1) * fsz]
        y = f[:y_sz].astype(np.float64)
        u = f[y_sz:y_sz + uv_sz].astype(np.float64)
        v = f[y_sz + uv_sz:].astype(np.float64)
        stats[f"f{idxs[k]}"] = {
            "y_min": float(y.min()),
            "y_max": float(y.max()),
            "y_mean": round(float(y.mean()), 3),
            "y_p": [round(float(x), 2) for x in np.percentile(y, [1, 5, 50, 95, 99])],
            "u_mean": round(float(u.mean()), 3),
            "v_mean": round(float(v.mean()), 3),
        }
    return stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def route_temporal_pulse(recipe):
    """Extract an explicit final QC pulse step into the existing RAFT stage."""
    steps = recipe.get("repairs") or []
    pulse = [s for s in steps if isinstance(s, dict) and s.get("id") == "repair.temporal_pulse"]
    if not pulse:
        return recipe
    if len(pulse) != 1 or steps[-1] is not pulse[0] or recipe.get("repair") is not None:
        raise ValueError("Use one repair.temporal_pulse last and omit legacy repair")
    step = pulse[0]
    params = step.get("parameters", {})
    if (set(step) - {"id", "version", "parameters"} or type(step.get("version", 1)) is not int
            or step.get("version", 1) != 1 or not isinstance(params, dict)
            or set(params) - {"coherent_pulse"} or type(params.get("coherent_pulse", False)) is not bool):
        raise ValueError("Invalid repair.temporal_pulse parameters or version")
    return {**recipe, "repairs": steps[:-1], "repair": {"coherent_pulse": params.get("coherent_pulse", False)}}


def run_repair(src: Path, dst: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    import batch_repair
    log("Stage 1 [REPAIR]: running RAFT-Large + 16-bit temporal comb-null + deband")
    device = batch_repair.get_device()
    log(f"  device={device}")
    w, h, fps_str, fps_val, _ = batch_repair.probe_video(str(src))
    # Container duration may include a longer audio track. Only enforce an exact count.
    expected = int(probe_video(src).get("nb_frames") or 0)
    model = batch_repair.raft_large(
        weights=batch_repair.Raft_Large_Weights.DEFAULT, progress=False
    ).eval()
    n, fwd, bwd, is_cut, sub_before = batch_repair.pass1_stream_flows(
        model, str(src), w, h, None, device
    )
    if not n or (expected and n != expected):
        raise RuntimeError(f"Temporal repair decoded {n} frames, expected {expected}")
    pulse_before = batch_repair.compute_pulse_from_sub(sub_before, fps_val)
    offsets = batch_repair.coherent_offsets(sub_before, is_cut) if cfg.get("coherent_pulse") is True else None
    sub_after = batch_repair.pass2_stream_fuse_and_encode(
        str(src), str(dst), w, h, fps_str, n, fwd, bwd, is_cut, device,
        max_frames=None,
        offsets=offsets,
        deband_luma=float(cfg.get("deband_luma", 0.006)),
        deband_chroma=float(cfg.get("deband_chroma", 0.016)),
        deband_range=int(cfg.get("deband_range", 20)),
    )
    pulse_after = batch_repair.compute_pulse_from_sub(sub_after, fps_val)
    reduction = f"{(1 - pulse_after / pulse_before) * 100:+.1f}%" if pulse_before else "n/a"
    log(f"  REPAIR done: pulse {pulse_before:.2f} -> {pulse_after:.2f} ({reduction})")
    return {"id": "repair.temporal_pulse", "frames": n, "coherent_correction": offsets is not None,
            "input_amplitude": pulse_before, "decoded_stage_amplitude": pulse_after,
            "units": "full range gray 8-bit codes", "sufficient_samples": n >= 9}


def _is_optics_firelight(cfg: Dict[str, Any]) -> bool:
    if cfg.get("engine") == "optics":
        return True
    return bool(cfg.get("preset") and not cfg.get("settings") and not cfg.get("settings_path"))


def run_firelight(src: Path, dst: Path, cfg: Dict[str, Any], workdir: Path, threads: int) -> Optional[Path]:
    if _is_optics_firelight(cfg):
        _ensure_optics_importable(cfg.get("repo"))
        from optics.firelight import process_video_firelight, resolve_firelight_config

        paths = _resolve_clip_cache_paths(cfg)
        clean_cfg = {k: v for k, v in _strip_stage_meta(cfg).items() if k != "engine"}
        flcfg = resolve_firelight_config(clean_cfg)
        flicker_npz = workdir / f"firelight_flicker_{uuid.uuid4().hex[:8]}.npz"
        log(
            f"Stage 2 [FIRELIGHT/optics]: preset={cfg.get('preset', 'custom')}, "
            f"amplitude={flcfg.amplitude}, rate={flcfg.rate}"
        )
        rep = process_video_firelight(
            src,
            dst,
            flcfg,
            codec="prores422hq",
            depth_npz=paths["depth_npz"],
            camera_npz=paths["camera_npz"],
            firelight_npz=paths["firelight_npz"],
            flicker_out_npz=flicker_npz,
            max_frames=cfg.get("max_frames"),
            threads=threads,
            device=cfg.get("device"),
        )
        if not rep.get("decode_ok"):
            raise RuntimeError(f"firelight/optics output failed decode check: {dst}")
        return flicker_npz

    ensure_homebrew_ffmpeg_symlink()
    fl_repo = Path(cfg.get("repo") or HERE / "firelight")
    fl_script = fl_repo / "firelight.py"
    if not fl_script.exists():
        raise FileNotFoundError(f"firelight.py not found at {fl_script}")

    uid = uuid.uuid4().hex[:8]
    settings_path = workdir / f"firelight_settings_{uid}.json"
    if isinstance(cfg.get("settings"), dict):
        settings_path.write_text(json.dumps(cfg["settings"], indent=2))
    elif cfg.get("settings_path"):
        shutil.copyfile(cfg["settings_path"], settings_path)
    else:
        raise ValueError("firelight stage requires 'settings' dict, 'settings_path', or optics 'preset'/'engine':'optics'")

    out_dir = fl_repo / "renders" / f"fc_{os.getpid()}_{uid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Stage 2 [FIRELIGHT]: running {fl_script.name}")
    cmd = [
        sys.executable, "-I", str(fl_script), str(src),
        "--settings", str(settings_path),
        "--output", str(out_dir),
        "--no-review-artifacts",
    ]
    # Speed-only flags of newer firelight revisions (output is identical with or without them).
    # Older checkouts do not know them, so only pass what this firelight.py declares.
    fl_source = fl_script.read_text(errors="replace")
    if "--workers" in fl_source:
        cmd += ["--workers", str(max(1, int(cfg.get("workers") or min(threads, 4))))]
    if "--analysis-cache" in fl_source and cfg.get("analysis_cache", True):
        # Shared by every job on this machine: alternates of one input analyse it once.
        cmd += ["--analysis-cache", str(fl_repo / "renders" / "analysis_cache")]
    try:
        res = subprocess.run(cmd, cwd=str(fl_repo), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"firelight.py failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
        raw_master = None
        for line in reversed(res.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    j = json.loads(line)
                    raw_master = j.get("outputs", {}).get("master")
                    if raw_master:
                        break
                except json.JSONDecodeError:
                    pass
        if not raw_master:
            movs = sorted(out_dir.glob("*.mov"))
            if not movs:
                raise RuntimeError(f"firelight produced no master .mov.\n{res.stdout}\n{res.stderr}")
            raw_master = str(movs[0])

        log("Stage 2 [FIRELIGHT]: converting master with explicit BT.709/tv tags")
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-threads", str(threads),
            *BT709_IN_TAGS, "-i", raw_master,
            "-map", "0:v:0",
            "-vf", SETPARAMS_10BIT,
            "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
            "-pix_fmt", "yuv422p10le", *BT709_OUT_TAGS,
            "-movflags", "+write_colr", "-an", str(dst),
        ], check=True)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
    return None


def sample_rgb_frames(path: Path, max_samples: int = 4) -> np.ndarray:
    """Sample up to max_samples evenly-spaced frames from path as float32 RGB in [0, 1]."""
    info = probe_video(path)
    w, h = int(info["width"]), int(info["height"])
    nb = int(info.get("nb_frames") or 1)
    if nb <= 1:
        idxs = [0]
    else:
        idxs = sorted({int(round(i * (nb - 1) / max(max_samples - 1, 1))) for i in range(max_samples)})
    sel = "+".join(f"eq(n,{i})" for i in idxs)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", *BT709_IN_TAGS, "-i", str(path),
        "-vf", f"select='{sel}',{YUV_TO_RGB48_BT709}",
        "-fps_mode", "vfr", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
    ])
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(-1, 3).astype(np.float32) / 65535.0
    return arr


def build_pre_deband_filter(cfg: Dict[str, Any], pix_fmt: str = "") -> Optional[str]:
    """Optional 16-bit pre-grade deband filter to smooth 8-bit H.264 sky/gradient blocks before LUT/OCIO.
    Accepts False (off), True (on), 'auto' (on only for 8-bit inputs, untouched for 10-bit+), or a dict.
    """
    pd = cfg.get("pre_deband", False)
    if not pd:
        return None
    if isinstance(pd, str) and pd.lower() == "auto":
        # 10-bit/12-bit/16-bit pixel formats carry '10', '12', or '16' (e.g. yuv422p10le)
        if any(b in pix_fmt for b in ("10", "12", "16")):
            return None
        t1 = t2 = t3 = 0.02
        rng = 20
        blur = 1
    elif isinstance(pd, dict):
        thr = float(pd.get("thr", 0.02))
        t1 = float(pd.get("1thr", thr))
        t2 = float(pd.get("2thr", thr))
        t3 = float(pd.get("3thr", thr))
        rng = int(pd.get("range", 20))
        blur = 1 if pd.get("blur", True) else 0
    else:
        t1 = t2 = t3 = 0.02
        rng = 20
        blur = 1
    return f"format=yuv422p16le,deband=1thr={t1}:2thr={t2}:3thr={t3}:range={rng}:blur={blur}"


def run_grade(src: Path, dst: Path, cfg: Dict[str, Any], threads: int, workdir: Optional[Path] = None) -> None:
    gtype = cfg.get("type", "none")
    if gtype == "none":
        shutil.copyfile(src, dst)
        return

    info = probe_video(src)
    w, h = int(info["width"]), int(info["height"])
    fps = info["r_frame_rate"]

    if gtype == "y_curve":
        y_min = float(cfg.get("y_min", 64.0))
        y_max = float(cfg.get("y_max", 940.0))
        y_pivot = float(cfg.get("y_pivot", 64.0))
        y_slope = float(cfg.get("y_slope", 1.0))
        log(f"Stage 3 [GRADE]: applying 10-bit y_curve (pivot={y_pivot}, slope={y_slope}) in float32")
        y_sz = w * h
        uv_sz = (w // 2) * h
        frame_bytes = (y_sz + 2 * uv_sz) * 2
        dec = subprocess.Popen([
            "ffmpeg", "-v", "error", *BT709_IN_TAGS, "-i", str(src),
            "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-",
        ], stdout=subprocess.PIPE)
        enc = subprocess.Popen([
            "ffmpeg", "-v", "error", "-y", "-threads", str(threads),
            "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-s", f"{w}x{h}", "-r", fps,
            *BT709_IN_TAGS, "-i", "-",
            "-vf", SETPARAMS_10BIT,
            "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
            "-pix_fmt", "yuv422p10le", *BT709_OUT_TAGS,
            "-movflags", "+write_colr", "-an", str(dst),
        ], stdin=subprocess.PIPE)
        try:
            while True:
                buf = dec.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                arr = np.frombuffer(buf, dtype=np.uint16).copy()
                y = arr[:y_sz].astype(np.float32)
                y = np.clip(y_min + (y - y_pivot) * y_slope, y_min, y_max)
                arr[:y_sz] = np.rint(y).astype(np.uint16)
                enc.stdin.write(arr.tobytes())
        finally:
            dec.stdout.close()
            enc.stdin.close()
            if dec.wait() != 0 or enc.wait() != 0:
                raise RuntimeError("Python y_curve grade pipe failed")
    elif gtype in ("cdl_soft_toe", "cube", "ocio"):
        import grade_py
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        dither_lsb = float(cfg.get("dither_lsb", 0.75))
        undo_stops = float(cfg.get("undo_exposure_stops", 0.0))
        lut = None
        ocio_proc = None
        if gtype == "cube":
            lut_path = Path(cfg["lut_path"])
            if not lut_path.exists():
                raise FileNotFoundError(f".cube LUT not found: {lut_path}")
            lut = grade_py.load_cube(lut_path)
            log(f"Stage 3 [GRADE]: applying .cube LUT {lut_path.name} (undo_stops={undo_stops})")
        elif gtype == "ocio":
            needs_ref = bool(cfg.get("ref_image")) or any(
                (s.get("op") or "").lower() == "match_ref" for s in (cfg.get("steps") or [])
            )
            src_samples = sample_rgb_frames(src) if needs_ref else None
            ocio_proc = grade_py.OCIOGradeProcessor(cfg, src_sample_rgb=src_samples, workdir=workdir)
            log(
                f"Stage 3 [GRADE]: applying OCIO ({' -> '.join(ocio_proc.step_summary)}; "
                f"config={ocio_proc.config_name}, OCIO {ocio_proc.ocio_version})"
            )
        else:
            log("Stage 3 [GRADE]: applying cdl_soft_toe in float32")

        pre_deband_vf = build_pre_deband_filter(cfg, pix_fmt=info.get("pix_fmt", ""))
        dec_vf = f"{pre_deband_vf},{YUV_TO_RGB48_BT709}" if pre_deband_vf else YUV_TO_RGB48_BT709
        if pre_deband_vf:
            log(f"Stage 3 [GRADE]: 16-bit pre-deband enabled ({pre_deband_vf})")

        frame_bytes = w * h * 3 * 2
        dec = subprocess.Popen([
            "ffmpeg", "-v", "error", *BT709_IN_TAGS, "-i", str(src),
            "-vf", dec_vf,
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
        ], stdout=subprocess.PIPE)
        enc = subprocess.Popen([
            "ffmpeg", "-v", "error", "-y", "-threads", str(threads),
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", fps,
            "-i", "-",
            "-vf", RGB48_TO_YUV10_BT709,
            "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
            "-pix_fmt", "yuv422p10le", *BT709_OUT_TAGS,
            "-movflags", "+write_colr", "-an", str(dst),
        ], stdin=subprocess.PIPE)
        try:
            while True:
                buf = dec.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                rgb = np.frombuffer(buf, dtype=np.uint16).reshape(h, w, 3).astype(np.float32) / 65535.0
                if gtype == "cdl_soft_toe":
                    out = grade_py.apply_cdl_soft_toe(rgb, cfg)
                elif gtype == "ocio":
                    out = ocio_proc.apply(rgb)
                else:
                    out = grade_py.apply_cube(lut, rgb, undo_exposure_stops=undo_stops)
                if dither_lsb > 0:
                    out = grade_py.tpdf_dither_10bit(out, rng, strength_lsb=dither_lsb)
                out_u16 = np.rint(np.clip(out, 0.0, 1.0) * 65535.0).astype(np.uint16)
                enc.stdin.write(out_u16.tobytes())
        finally:
            dec.stdout.close()
            enc.stdin.close()
            if dec.wait() != 0 or enc.wait() != 0:
                raise RuntimeError(f"Python grade ({gtype}) pipe failed")
    else:
        raise ValueError(f"Unsupported grade type: {gtype}")


def _ensure_optics_importable(repo_hint: Optional[str] = None) -> None:
    """Make the private cyclops-optics `optics` package importable from stage config, env, or sibling folder."""
    candidates = []
    if repo_hint:
        candidates.append(Path(repo_hint))
    env_repo = os.environ.get("CYCLOPS_OPTICS_REPO")
    if env_repo:
        candidates.append(Path(env_repo))
    candidates.extend([HERE / "cyclops_optics", Path("/work/job/cyclops_optics")])
    for cand in candidates:
        if (cand / "optics" / "__init__.py").is_file():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return
    try:
        __import__("optics")
    except ImportError as exc:
        raise ImportError(
            "cyclops-optics package not found; supply 'repo' in stage config, set CYCLOPS_OPTICS_REPO, "
            "or provide cyclops_optics_tgz in pod_worker jobs.json"
        ) from exc


def _resolve_clip_cache_paths(cfg: Dict[str, Any]) -> Dict[str, Optional[Path]]:
    """Resolve optional depth/matte/camera/firelight .npz paths directly or from a clip_cache directory.

    When resolving from `clip_cache`, Tier 2 caches (`depth_vda_f16.npz`, `fg_matte_ma2_u8.npz`)
    are preferred automatically over Tier 1 (`depth_da2_f16.npz`).
    """
    cache_dir = Path(cfg["clip_cache"]) if cfg.get("clip_cache") else None

    def _pick(key: str, default_names: Tuple[str, ...]) -> Optional[Path]:
        if cfg.get(key):
            return Path(cfg[key])
        if cache_dir is not None:
            for name in default_names:
                cand = cache_dir / name
                if cand.is_file():
                    return cand
        return None

    return {
        "depth_npz": _pick("depth_npz", ("depth_vda_f16.npz", "depth_da2_f16.npz")),
        "fg_matte_npz": _pick("fg_matte_npz", ("fg_matte_ma2_u8.npz", "fg_matte.npz")),
        "camera_npz": _pick("camera_npz", ("camera.npz",)),
        "firelight_npz": _pick("firelight_npz", ("firelight_field.npz",)),
    }


def _strip_stage_meta(cfg: Dict[str, Any]) -> Dict[str, Any]:
    meta_keys = {
        "repo",
        "clip_cache",
        "depth_npz",
        "fg_matte_npz",
        "camera_npz",
        "firelight_npz",
        "device",
        "max_frames",
        "tier2",
        "seed_mask",
        "vda_encoder",
        "vda_max_res",
        "temporal_matte_stabilize",
    }
    return {k: v for k, v in cfg.items() if k not in meta_keys}


def run_haze(src: Path, dst: Path, cfg: Dict[str, Any], threads: int) -> None:
    _ensure_optics_importable(cfg.get("repo"))
    from optics.haze import process_video_haze, resolve_haze_config

    paths = _resolve_clip_cache_paths(cfg)
    hcfg = resolve_haze_config(_strip_stage_meta(cfg))
    log(f"Stage 2a [HAZE]: preset={cfg.get('preset', 'custom')}, density={hcfg.density}, start_distance={hcfg.start_distance}")
    rep = process_video_haze(
        src,
        dst,
        hcfg,
        codec="prores422hq",
        depth_npz=paths["depth_npz"],
        max_frames=cfg.get("max_frames"),
        threads=threads,
        device=cfg.get("device"),
    )
    if not rep.get("decode_ok"):
        raise RuntimeError(f"haze output failed decode check: {dst}")


def run_rack_focus(
    src: Path,
    dst: Path,
    cfg: Dict[str, Any],
    threads: int,
    workdir: Optional[Path] = None,
) -> Dict[str, Any]:
    import inspect

    _ensure_optics_importable(cfg.get("repo"))
    from optics.rack_focus import process_video_rack_focus, resolve_rack_focus_config

    rcfg = resolve_rack_focus_config(_strip_stage_meta(cfg))
    paths = _resolve_clip_cache_paths(cfg)

    tier2_cfg = cfg.get("tier2")
    if tier2_cfg:
        t2 = tier2_cfg if isinstance(tier2_cfg, dict) else {}
        want_depth = bool(t2.get("vda", True)) and paths["depth_npz"] is None
        want_matte = bool(t2.get("matanyone2", True)) and paths["fg_matte_npz"] is None
        if want_depth or want_matte:
            import tier2_prep

            out_cache = Path(cfg["clip_cache"]) if cfg.get("clip_cache") else (
                (workdir / "tier2_cache") if workdir is not None else dst.parent / "tier2_cache"
            )
            log(f"Stage 2b [RACK_FOCUS TIER2]: generating caches in {out_cache} (vda={want_depth}, ma2={want_matte})")
            t2_res = tier2_prep.ensure_tier2_caches(
                src,
                out_cache,
                want_depth=want_depth,
                want_fg_matte=want_matte,
                seed_mask=t2.get("seed_mask") or cfg.get("seed_mask"),
                vda_encoder=t2.get("vda_encoder") or cfg.get("vda_encoder"),
                vda_max_res=t2.get("vda_max_res") or cfg.get("vda_max_res"),
                ridge_split=t2.get("ridge_split", cfg.get("ridge_split", "auto")),
                seed_depth_npz=paths["depth_npz"],
                models_root=t2.get("models_root"),
                optics_repo=cfg.get("repo"),
                auto_install=bool(t2.get("auto_install", True)),
            )
            if paths["depth_npz"] is None and t2_res.get("depth_npz"):
                paths["depth_npz"] = Path(t2_res["depth_npz"])
            if paths["fg_matte_npz"] is None and t2_res.get("fg_matte_npz"):
                paths["fg_matte_npz"] = Path(t2_res["fg_matte_npz"])

    if paths["depth_npz"] is None:
        raise ValueError(
            "rack_focus stage requires 'depth_npz', a 'clip_cache' containing depth_vda_f16.npz / "
            "depth_da2_f16.npz, or 'tier2': true"
        )
    log(
        f"Stage 2b [RACK_FOCUS]: preset={cfg.get('preset', 'custom')}, mode={rcfg.matte_mode}, "
        f"bg_max_radius_px={rcfg.bg_max_radius_px}, depth={paths['depth_npz'].name}, "
        f"fg_matte={paths['fg_matte_npz'].name if paths['fg_matte_npz'] else None}"
    )
    kwargs: Dict[str, Any] = {
        "depth_npz": paths["depth_npz"],
        "codec": "prores422hq",
        "max_frames": cfg.get("max_frames"),
        "threads": threads,
        "device": cfg.get("device"),
    }
    sig_params = inspect.signature(process_video_rack_focus).parameters
    if "fg_matte_npz" in sig_params and paths["fg_matte_npz"] is not None:
        kwargs["fg_matte_npz"] = paths["fg_matte_npz"]
    if "temporal_matte_stabilize" in sig_params and "temporal_matte_stabilize" in cfg:
        kwargs["temporal_matte_stabilize"] = bool(cfg["temporal_matte_stabilize"])

    rep = process_video_rack_focus(src, dst, rcfg, **kwargs)
    if not rep.get("decode_ok"):
        raise RuntimeError(f"rack_focus output failed decode check: {dst}")
    return {
        "matte_mode": rcfg.matte_mode,
        "depth_npz": str(paths["depth_npz"]),
        "fg_matte_npz": str(paths["fg_matte_npz"]) if paths["fg_matte_npz"] is not None else None,
        "effective_grain_sigma": rep.get("effective_grain_sigma"),
    }


def run_dust(src: Path, dst: Path, cfg: Dict[str, Any], threads: int) -> None:
    _ensure_optics_importable(cfg.get("repo"))
    from optics.dust import process_video_dust, resolve_dust_config

    paths = _resolve_clip_cache_paths(cfg)
    dcfg = resolve_dust_config(_strip_stage_meta(cfg))
    log(f"Stage 2c [DUST]: preset={cfg.get('preset', 'custom')}, motes={dcfg.mote_count}")
    rep = process_video_dust(
        src,
        dst,
        dcfg,
        codec="prores422hq",
        depth_npz=paths["depth_npz"],
        camera_npz=paths["camera_npz"],
        firelight_npz=paths["firelight_npz"],
        max_frames=cfg.get("max_frames"),
        threads=threads,
        device=cfg.get("device"),
    )
    if not rep.get("decode_ok"):
        raise RuntimeError(f"dust output failed decode check: {dst}")


def run_anamorphic(src: Path, dst: Path, cfg: Dict[str, Any], threads: int) -> Dict[str, float]:
    _ensure_optics_importable(cfg.get("repo"))
    from optics.anamorphic import (
        filmic_suppression_overrides,
        process_video_anamorphic,
        resolve_anamorphic_config,
    )

    paths = _resolve_clip_cache_paths(cfg)
    acfg = resolve_anamorphic_config(_strip_stage_meta(cfg))
    log(f"Stage 2d [ANAMORPHIC]: preset={cfg.get('preset', 'custom')}, squeeze={acfg.squeeze}, strength={acfg.strength}")
    rep = process_video_anamorphic(
        src,
        dst,
        acfg,
        codec="prores422hq",
        depth_npz=paths["depth_npz"],
        max_frames=cfg.get("max_frames"),
        threads=threads,
        device=cfg.get("device"),
    )
    if not rep.get("decode_ok"):
        raise RuntimeError(f"anamorphic output failed decode check: {dst}")
    return filmic_suppression_overrides(acfg)


def run_filmic(
    src: Path,
    dst: Path,
    cfg: Dict[str, Any],
    threads: int,
    auto_suppress: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    mode = cfg.get("mode", "filmic")
    if mode == "none":
        shutil.copyfile(src, dst)
        return {}

    info = probe_video(src)
    w, h = int(info["width"]), int(info["height"])
    fps = info["r_frame_rate"]
    nb = int(info.get("nb_frames") or 0)
    seed = int(cfg.get("seed", 42))
    applied_suppression: Dict[str, float] = {}

    if mode == "filmic":
        from dataclasses import replace as dc_replace
        import filmic_finish as ff_mod
        preset = cfg.get("preset", "night-35mm")
        fcfg = dc_replace(ff_mod.PRESETS[preset])
        user_overrides = dict(cfg.get("overrides") or {})
        if auto_suppress:
            for k, v in auto_suppress.items():
                if k not in user_overrides and hasattr(fcfg, k):
                    setattr(fcfg, k, v)
                    applied_suppression[k] = v
        for k, v in user_overrides.items():
            if hasattr(fcfg, k):
                setattr(fcfg, k, v)
        if applied_suppression:
            log(f"Stage 4 [FILMIC]: auto-suppressed duplicate optical knobs for anamorphic: {applied_suppression}")
        log(f"Stage 4 [FILMIC]: mode=filmic, preset={preset}, {w}x{h} @ {fps}, seed={seed}")
        engine = ff_mod.FilmicProcessor(w, h, fcfg, seed=seed)
    elif mode == "roughen":
        import roughen_py
        level = cfg.get("level", "B")
        log(f"Stage 4 [FILMIC]: mode=roughen, level={level}, {w}x{h} @ {fps}, seed={seed}")
        engine = roughen_py.RoughenProcessor(w, h, level=level, seed=seed, overrides=cfg.get("overrides"))
    else:
        raise ValueError(f"Unsupported filmic mode: {mode} (use 'filmic', 'roughen', or 'none')")

    frame_bytes = w * h * 3 * 2
    dec = subprocess.Popen([
        "ffmpeg", "-v", "error", *BT709_IN_TAGS, "-i", str(src),
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
    ], stdout=subprocess.PIPE)
    enc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-threads", str(threads),
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", fps,
        "-i", "-",
        "-vf", SETPARAMS_10BIT,
        "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
        "-pix_fmt", "yuv422p10le", *BT709_OUT_TAGS,
        "-movflags", "+write_colr", "-an", str(dst),
    ], stdin=subprocess.PIPE)

    idx = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            rgb = np.frombuffer(buf, dtype=np.uint16).reshape(h, w, 3).astype(np.float32) / 65535.0
            out = engine.process_frame(rgb, idx)
            out_u16 = np.rint(np.clip(out, 0.0, 1.0) * 65535.0).astype(np.uint16)
            enc.stdin.write(out_u16.tobytes())
            idx += 1
            if idx % 25 == 0 or (nb and idx == nb):
                log(f"  filmic frame {idx}/{nb or '?'}")
    finally:
        dec.stdout.close()
        enc.stdin.close()
        if dec.wait() != 0 or enc.wait() != 0:
            raise RuntimeError("Filmic pipe failed")
    return applied_suppression


def make_review_mp4(src: Path, dst: Path, threads: int, audio_src: Optional[Path] = None, *, tune_grain: bool = True) -> None:
    log(f"Stage 5 [REVIEW MP4]: encoding clean H.264 review -> {dst.name}")
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-threads", str(threads),
        *BT709_IN_TAGS, "-i", str(src),
    ]
    if audio_src is not None:
        cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    cmd += [
        "-vf",
        (
            "scale=in_color_matrix=bt709:in_range=tv:out_color_matrix=bt709:out_range=tv"
            ":flags=accurate_rnd+full_chroma_int+full_chroma_inp,"
            "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
        ),
        "-c:v", "libx264", *(["-tune", "grain"] if tune_grain else []), "-bf", "0", "-crf", "16", "-preset", "fast",
        *BT709_OUT_TAGS, "-movflags", "+faststart", str(dst),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="One-clip-in -> one-clip-out video finishing runner")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--recipe", required=True, type=Path, help="JSON stage recipe")
    ap.add_argument("--review-mp4", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    recipe = json.loads(args.recipe.read_text())
    if not isinstance(recipe, dict):
        raise ValueError("Expected a worker recipe object. Check the proposal for blockers.")
    if (recipe.get("deliver") or {}).get("codec", "prores422hq") not in ("prores422hq", "dnxhr_hqx", "ffv1"):
        raise ValueError("Unsupported delivery codec")
    recipe = route_temporal_pulse(recipe)
    tune_grain = (recipe.get("deliver") or {}).get("review_tune_grain", True)
    if not isinstance(tune_grain, bool):
        raise ValueError("deliver.review_tune_grain must be a boolean")
    paths = [args.input, args.recipe, args.output, args.review_mp4, args.report]
    paths = [p.resolve() for p in paths if p is not None]
    if any(p == other or (p.exists() and other.exists() and p.samefile(other))
           for i, p in enumerate(paths) for other in paths[:i]):
        raise ValueError("Source, recipe, master, review and report must have distinct paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    stage_telemetry: Dict[str, Any] = {}
    stage_timings: Dict[str, float] = {}
    anamorphic_suppression: Dict[str, float] = {}
    filmic_suppressed: Dict[str, float] = {}
    repairs_telemetry: Optional[Dict[str, Any]] = None

    with (tempfile.TemporaryDirectory(prefix="finish_clip_") as td,
          tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".deliver_") as delivery):
        wd = Path(td)
        cur = args.input
        repaired_audio: Optional[Path] = None
        from repairs import requires_hdr_workflow
        source_video = probe_video(cur)
        if requires_hdr_workflow(source_video):
            raise ValueError("HDR/BT.2020 input requires a separate workflow before SDR delivery")
        if source_video.get("color_range") == "pc" and not any(
            step.get("id") == "repair.colour_tags" and step.get("parameters", {}).get("mode") == "full_to_limited"
            for step in (recipe.get("repairs") or [])
        ):
            raise ValueError("Full-range input requires explicit full_to_limited conversion")
        stage_telemetry["input"] = frame_telemetry(cur)

        if recipe.get("repairs"):
            import repairs as repairs_mod
            ts = time.time()
            nxt_v = wd / "00_qc_repaired.mkv"
            nxt_a = wd / "00_qc_repaired_audio.mkv"
            log(f"Stage 1a [QC REPAIRS]: {[s.get('id') for s in recipe['repairs']]}")
            repairs_telemetry = repairs_mod.run_repairs(
                cur, nxt_v, nxt_a, recipe["repairs"], wd, threads=args.threads
            )
            stage_timings["repairs_s"] = round(time.time() - ts, 2)
            if repairs_telemetry.get("video_modified"):
                cur = Path(repairs_telemetry["video_path"])
                stage_telemetry["repairs"] = frame_telemetry(cur)
            if repairs_telemetry.get("audio_path"):
                repaired_audio = Path(repairs_telemetry["audio_path"])

        if recipe.get("repair"):
            ts = time.time()
            nxt = wd / "01_repaired.mov"
            pulse_metrics = run_repair(cur, nxt, recipe["repair"])
            stage_timings["repair_s"] = round(time.time() - ts, 2)
            stage_telemetry["repair"] = {**frame_telemetry(nxt), "pulse": pulse_metrics}
            cur = nxt

        firelight_flicker_npz: Optional[Path] = None
        if recipe.get("firelight"):
            ts = time.time()
            nxt = wd / "02_firelight.mov"
            firelight_flicker_npz = run_firelight(cur, nxt, recipe["firelight"], wd, args.threads)
            stage_timings["firelight_s"] = round(time.time() - ts, 2)
            stage_telemetry["firelight"] = frame_telemetry(nxt)
            cur = nxt

        if recipe.get("haze"):
            ts = time.time()
            nxt = wd / "02a_haze.mov"
            run_haze(cur, nxt, recipe["haze"], args.threads)
            stage_timings["haze_s"] = round(time.time() - ts, 2)
            stage_telemetry["haze"] = frame_telemetry(nxt)
            cur = nxt

        rack_focus_meta: Optional[Dict[str, Any]] = None
        if recipe.get("rack_focus"):
            ts = time.time()
            nxt = wd / "02b_rack_focus.mov"
            rack_focus_meta = run_rack_focus(cur, nxt, recipe["rack_focus"], args.threads, workdir=wd)
            stage_timings["rack_focus_s"] = round(time.time() - ts, 2)
            stage_telemetry["rack_focus"] = frame_telemetry(nxt)
            cur = nxt

        if recipe.get("dust"):
            ts = time.time()
            nxt = wd / "02c_dust.mov"
            dust_cfg = dict(recipe["dust"])
            if firelight_flicker_npz is not None and not dust_cfg.get("firelight_npz"):
                dust_cfg["firelight_npz"] = str(firelight_flicker_npz)
            run_dust(cur, nxt, dust_cfg, args.threads)
            stage_timings["dust_s"] = round(time.time() - ts, 2)
            stage_telemetry["dust"] = frame_telemetry(nxt)
            cur = nxt

        if recipe.get("anamorphic"):
            ts = time.time()
            nxt = wd / "02d_anamorphic.mov"
            anamorphic_suppression = run_anamorphic(cur, nxt, recipe["anamorphic"], args.threads)
            stage_timings["anamorphic_s"] = round(time.time() - ts, 2)
            stage_telemetry["anamorphic"] = frame_telemetry(nxt)
            cur = nxt

        if recipe.get("grade") and recipe["grade"].get("type", "none") != "none":
            ts = time.time()
            nxt = wd / "03_graded.mov"
            run_grade(cur, nxt, recipe["grade"], args.threads, workdir=wd)
            stage_timings["grade_s"] = round(time.time() - ts, 2)
            stage_telemetry["grade"] = frame_telemetry(nxt)
            cur = nxt

        if recipe.get("filmic") and recipe["filmic"].get("mode", "none") != "none":
            ts = time.time()
            nxt = wd / "04_filmic.mov"
            filmic_suppressed = run_filmic(
                cur, nxt, recipe["filmic"], args.threads, auto_suppress=anamorphic_suppression
            )
            stage_timings["filmic_s"] = round(time.time() - ts, 2)
            stage_telemetry["filmic"] = frame_telemetry(nxt)
            cur = nxt

        deliver_cfg = recipe.get("deliver") or {}
        deliver_codec = deliver_cfg.get("codec", "prores422hq")
        preserve_audio = bool(deliver_cfg.get("preserve_audio", True))
        preserve_timecode = bool(deliver_cfg.get("preserve_timecode", True))
        src_meta = probe_audio_and_timecode(args.input)
        audio_src = repaired_audio if repaired_audio is not None else args.input
        want_audio = preserve_audio and src_meta["has_audio"]
        want_tc = src_meta["timecode"] if (preserve_timecode and src_meta["timecode"]) else None

        cur_probe = probe_video(cur)
        cur_is_prores_hq = (cur_probe.get("codec_name") == "prores" and cur_probe.get("pix_fmt") == "yuv422p10le"
                            and cur_probe.get("profile") == "HQ")

        out_ext = args.output.suffix or (".mkv" if deliver_codec == "ffv1" else ".mov")
        tmp_out = Path(delivery) / ("master" + out_ext)
        if deliver_codec == "dnxhr_hqx":
            log("Stage 5 [DELIVER]: encoding DNxHR HQX 10-bit 4:2:2 BT.709 master")
            cmd = [
                "ffmpeg", "-v", "error", "-y", "-threads", str(args.threads),
                *BT709_IN_TAGS, "-i", str(cur),
            ]
            if want_audio:
                cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a", "-c:a", "copy"]
            else:
                cmd += ["-map", "0:v:0", "-an"]
            cmd += [
                "-vf", SETPARAMS_10BIT,
                "-c:v", "dnxhd", "-profile:v", "dnxhr_hqx",
                "-pix_fmt", "yuv422p10le", *BT709_OUT_TAGS,
            ]
            if want_tc:
                cmd += ["-timecode", want_tc]
            cmd += ["-movflags", "+write_colr", str(tmp_out)]
            subprocess.run(cmd, check=True)
        elif deliver_codec == "ffv1":
            log("Stage 5 [DELIVER]: encoding FFV1 lossless 10-bit 4:2:2 BT.709 master")
            cmd = [
                "ffmpeg", "-v", "error", "-y", "-threads", str(args.threads),
                *BT709_IN_TAGS, "-i", str(cur),
            ]
            if want_audio:
                cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a", "-c:a", "copy"]
            else:
                cmd += ["-map", "0:v:0", "-an"]
            cmd += [
                "-vf", SETPARAMS_10BIT,
                "-c:v", "ffv1", "-level", "3", "-slicecrc", "1",
                "-pix_fmt", "yuv422p10le", "-field_order", "progressive", *BT709_OUT_TAGS,
                "-metadata", f"timecode={want_tc or ''}", str(tmp_out),
            ]
            subprocess.run(cmd, check=True)
        elif not cur_is_prores_hq:
            log(f"Stage 5 [DELIVER]: encoding ProRes 422 HQ 10-bit BT.709 master (audio={want_audio}, tc={want_tc})")
            cmd = [
                "ffmpeg", "-v", "error", "-y", "-threads", str(args.threads),
                *BT709_IN_TAGS, "-i", str(cur),
            ]
            if want_audio:
                cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a", "-c:a", "copy"]
            else:
                cmd += ["-map", "0:v:0", "-an"]
            cmd += [
                "-vf", SETPARAMS_10BIT,
                "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
                "-pix_fmt", "yuv422p10le", "-field_order", "progressive", *BT709_OUT_TAGS,
            ]
            if want_tc:
                cmd += ["-timecode", want_tc]
            cmd += ["-movflags", "+write_colr", str(tmp_out)]
            subprocess.run(cmd, check=True)
        else:
            # Always stage a video-first MOV with trailing metadata, even for silent inputs.
            if cur_probe.get("color_range") == "pc":
                raise ValueError("Full-range ProRes needs explicit range conversion before delivery")
            log(f"Stage 5 [DELIVER]: remuxing ProRes 422 HQ master (audio={want_audio}, tc={want_tc})")
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(cur)]
            if want_audio:
                cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a", "-c:v", "copy", "-c:a", "copy"]
            else:
                cmd += ["-map", "0:v:0", "-c:v", "copy", "-an"]
            if want_tc:
                cmd += ["-timecode", want_tc]
            else:
                cmd += ["-write_tmcd", "0", "-metadata", "timecode=", "-metadata:s:v:0", "timecode="]
            cmd += ["-movflags", "+write_colr", str(tmp_out)]
            subprocess.run(cmd, check=True)
        if deliver_codec == "prores422hq":
            from mov_range import mark_limited
            mark_limited(tmp_out)
            checked = probe_video(tmp_out)
            if checked.get("color_range") != "tv" or any(
                checked.get(k) != "bt709" for k in ("color_space", "color_transfer", "color_primaries")
            ):
                raise RuntimeError("Staged ProRes master failed limited-range BT.709 verification")
        if not decode_check(tmp_out):
            raise RuntimeError("Master did not decode. Delivery withheld.")
        tmp_out.replace(args.output)

        if args.review_mp4:
            ts = time.time()
            args.review_mp4.parent.mkdir(parents=True, exist_ok=True)
            make_review_mp4(args.output, args.review_mp4, args.threads,
                            audio_src=audio_src if want_audio else None, tune_grain=tune_grain)
            stage_timings["review_mp4_s"] = round(time.time() - ts, 2)

    ok_review = decode_check(args.review_mp4) if args.review_mp4 else True
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "elapsed_s": round(time.time() - t0, 2),
        "timings": stage_timings,
        "decode_ok": ok_review,
        "ffprobe": probe_video(args.output),
        "media_meta": probe_audio_and_timecode(args.output),
        "sha256": sha256_file(args.output),
        "telemetry": stage_telemetry,
    }
    if repairs_telemetry is not None:
        report["repairs"] = repairs_telemetry
    if rack_focus_meta is not None:
        report["rack_focus"] = rack_focus_meta
    if filmic_suppressed:
        report["filmic_suppressed"] = filmic_suppressed
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
    log(f"DONE in {report['elapsed_s']}s | decode_ok={report['decode_ok']} | out={args.output.name}")
    if not report["decode_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
