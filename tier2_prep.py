#!/usr/bin/env python3
"""
tier2_prep.py — Tier 2 GPU depth (Video-Depth-Anything) and video matting (MatAnyone 2) cache generator.

Designed for one-click cloud GPU jobs in video-finish-worker (`finish_clip.py` and `pod_worker.py`)
and standalone CLI use:
  - Generates `depth_vda_f16.npz` (key `depth_stab`, float16, clean-plate + DIS stabilized)
  - Generates `fg_matte_ma2_u8.npz` (key `alphas_u8`, uint8, native resolution)
  - Automatically derives a frame-0 seed mask using `cyclops-optics` `RackFocusEngine.build_fg_matte`
    when no explicit `seed_mask` PNG is supplied.
  - Idempotent: reuses existing cached `.npz` files in `out_dir` without requiring CUDA when present.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

DEPTH_VDA_FILENAME = "depth_vda_f16.npz"
FG_MATTE_MA2_FILENAME = "fg_matte_ma2_u8.npz"
AUTO_SEED_FILENAME = "seed_mask_f0_auto.png"

_VDA_REPO_URL = "https://github.com/DepthAnything/Video-Depth-Anything.git"
_MA2_REPO_URL = "https://github.com/pq-yang/MatAnyone2.git"
_MA2_WEIGHTS_URL = "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth"

_VDA_HF_REPOS: Dict[str, Tuple[str, str]] = {
    "vitl": ("depth-anything/Video-Depth-Anything-Large", "video_depth_anything_vitl.pth"),
    "vitb": ("depth-anything/Video-Depth-Anything-Base", "video_depth_anything_vitb.pth"),
    "vits": ("depth-anything/Video-Depth-Anything-Small", "video_depth_anything_vits.pth"),
}

_VDA_MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def log(*args: Any) -> None:
    print("[tier2_prep]", *args, flush=True)


def select_vda_config(
    vram_gb: float,
    encoder: Optional[str] = None,
    max_res: Optional[int] = None,
) -> Tuple[str, int]:
    """Select Video-Depth-Anything encoder and processing width from available GPU VRAM."""
    if vram_gb >= 35.0:
        default_enc, default_res = "vitl", 1280
    elif vram_gb >= 20.0:
        default_enc, default_res = "vitl", 960
    else:
        default_enc, default_res = "vitb", 960
    enc = str(encoder).lower() if encoder else default_enc
    if enc not in _VDA_MODEL_CONFIGS:
        raise ValueError(f"Unsupported VDA encoder {enc!r}; choose from {sorted(_VDA_MODEL_CONFIGS)}")
    res = int(max_res) if max_res else default_res
    if res < 256 or res > 2048:
        raise ValueError(f"vda_max_res must be in [256, 2048], got {res}")
    return enc, res


def _ensure_optics_path(optics_repo: Optional[str | Path] = None) -> None:
    candidates = []
    if optics_repo:
        candidates.append(Path(optics_repo))
    env_repo = os.environ.get("CYCLOPS_OPTICS_REPO")
    if env_repo:
        candidates.append(Path(env_repo))
    here = Path(__file__).resolve().parent
    candidates.extend([here / "cyclops_optics", Path("/work/job/cyclops_optics")])
    for cand in candidates:
        if (cand / "optics" / "__init__.py").is_file():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return


def estimate_auto_ridge_split(depth0: np.ndarray, *, lo: float = 0.12, hi: float = 0.72) -> float:
    """Estimate the foreground/background depth boundary on frame 0 via Otsu valley midpoint."""
    d = np.clip(np.asarray(depth0, dtype=np.float32), 0.0, 1.0)
    d_u8 = np.clip(np.rint(d * 255.0), 0, 255).astype(np.uint8)
    hist = np.bincount(d_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return float(lo)
    probs = hist / total
    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(probs)
    w1 = 1.0 - w0
    mu0 = np.cumsum(probs * bins)
    mu_tot = mu0[-1]
    valid = (w0 > 1e-12) & (w1 > 1e-12)
    if not np.any(valid):
        return float(np.clip(float(d.mean()), float(lo), float(hi)))
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = ((mu_tot * w0[valid] - mu0[valid]) ** 2) / (w0[valid] * w1[valid])
    max_v = float(sigma_b2.max())
    # Take the midpoint of all tied-optimal bins so empty depth gaps center cleanly
    best_bins = np.flatnonzero(sigma_b2 >= max_v * (1.0 - 1e-9))
    t_mid = float(0.5 * (best_bins[0] + best_bins[-1]) + 0.5)
    return float(np.clip(t_mid / 255.0, float(lo), float(hi)))


def _patch_vda_sdpa_attention(vda_dir: Path) -> bool:
    """Patch Video-Depth-Anything DINOv2 Attention.forward to use PyTorch fused SDPA when xFormers is absent.

    Without xFormers, DINOv2 falls back to naive O(N^2) softmax attention across 32 frames at once,
    allocating ~8.5 GiB and OOMing 15 GB T4 / 24 GB L4 GPUs. Built-in PyTorch SDPA cuts that to ~0.2 GiB.
    """
    attn_file = vda_dir / "video_depth_anything" / "dinov2_layers" / "attention.py"
    if not attn_file.is_file():
        return False
    src = attn_file.read_text(encoding="utf-8", errors="replace")
    if "_cyclops_sdpa_forward" in src:
        return False
    patch_lines = [
        "",
        "# --- Cyclops SDPA memory-efficient attention patch (avoids ~8.5 GB OOM without xFormers) ---",
        "import torch.nn.functional as _F_sdpa",
        "if not XFORMERS_AVAILABLE:",
        "    def _cyclops_sdpa_forward(self, x):",
        "        B, N, C = x.shape",
        "        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)",
        "        q, k, v = qkv.unbind(0)",
        "        x = _F_sdpa.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)",
        "        x = x.transpose(1, 2).reshape(B, N, C)",
        "        x = self.proj(x)",
        "        x = self.proj_drop(x)",
        "        return x",
        "    Attention.forward = _cyclops_sdpa_forward",
        "",
    ]
    attn_file.write_text(src + "\n".join(patch_lines), encoding="utf-8")
    log("Patched Video-Depth-Anything attention.py -> PyTorch SDPA (memory-efficient fallback)")
    return True


def build_auto_seed_mask(
    frame0_rgb01: np.ndarray,
    depth0: np.ndarray,
    *,
    ridge_split: float | str = "auto",
    optics_repo: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """Build a crisp uint8 (0..255) frame-0 foreground seed mask for MatAnyone 2.

    Uses `cyclops-optics` `RackFocusEngine.build_fg_matte` when importable for native-resolution
    RGB-guided edge accuracy, falling back to a clean smooth depth threshold if optics is absent.
    """
    rgb = np.asarray(frame0_rgb01, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB frame, got {rgb.shape}")
    h, w = rgb.shape[:2]
    d = np.asarray(depth0, dtype=np.float32)
    if d.shape != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    d = np.clip(d, 0.0, 1.0)
    if isinstance(ridge_split, str) and ridge_split.strip().lower() == "auto":
        split_val = estimate_auto_ridge_split(d)
    else:
        split_val = float(ridge_split)

    _ensure_optics_path(optics_repo)
    try:
        import torch
        from optics.rack_focus.engine import RackFocusEngine
        from optics.rack_focus.presets import resolve_rack_focus_config
        from optics.torch_core import luma709

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = resolve_rack_focus_config({"preset": "sh058_v003", "ridge_split": split_val})
        eng = RackFocusEngine(cfg, device=dev)
        rgb_t = torch.from_numpy(np.clip(rgb, 0.0, 1.0)).permute(2, 0, 1).to(eng.device)
        disp_t = torch.from_numpy(d).to(eng.device)
        with torch.no_grad():
            alpha_t = eng.build_fg_matte(disp_t, luma709(rgb_t), rgb_chw=rgb_t)
        alpha = alpha_t.detach().cpu().numpy().astype(np.float32)
        return np.clip(np.rint(alpha * 255.0), 0.0, 255.0).astype(np.uint8)
    except Exception:
        # Clean dependency-free fallback
        lo = max(0.0, split_val - 0.015)
        hi = min(1.0, split_val + 0.035)
        u = np.clip((d - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
        alpha = u * u * (3.0 - 2.0 * u)
        return np.clip(np.rint(alpha * 255.0), 0.0, 255.0).astype(np.uint8)


def _install_tier2_deps(auto_install: bool) -> None:
    if not auto_install:
        return
    missing = []
    for mod, pkg in [
        ("einops", "einops"),
        ("easydict", "easydict"),
        ("hydra", "hydra-core"),
        ("omegaconf", "omegaconf"),
        ("kornia", "kornia"),
        ("huggingface_hub", "huggingface_hub"),
        ("scipy", "scipy"),
        ("PIL", "pillow"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        log(f"Installing Tier 2 Python deps: {', '.join(missing)}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def _ensure_git_clone(url: str, dst: Path, auto_install: bool) -> Path:
    if dst.is_dir():
        return dst
    if not auto_install:
        raise FileNotFoundError(f"Tier 2 repo not found at {dst} (auto_install=False)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    log(f"Cloning {url} -> {dst}")
    subprocess.run(["git", "clone", "--depth", "1", url, str(dst)], check=True)
    return dst


def run_video_depth_anything(
    video_path: Path,
    out_npz: Path,
    *,
    models_root: Path,
    optics_repo: Optional[str | Path] = None,
    vda_encoder: Optional[str] = None,
    vda_max_res: Optional[int] = None,
    auto_install: bool = True,
) -> Path:
    """Run Video-Depth-Anything on CUDA and write clean-plate + DIS stabilized `depth_vda_f16.npz`."""
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Tier 2 Video-Depth-Anything requires a CUDA GPU")

    _install_tier2_deps(auto_install)
    _ensure_optics_path(optics_repo)
    from huggingface_hub import hf_hub_download
    from optics.clip_cache import stabilize_depth_track

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    enc, max_res = select_vda_config(vram_gb, encoder=vda_encoder, max_res=vda_max_res)
    log(f"Running Video-Depth-Anything ({enc} @ {max_res}px) on {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB)")

    vda_dir = _ensure_git_clone(_VDA_REPO_URL, models_root / "Video-Depth-Anything", auto_install)
    _patch_vda_sdpa_attention(vda_dir)
    repo_id, ckpt_name = _VDA_HF_REPOS[enc]
    ckpt_dir = vda_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = hf_hub_download(repo_id=repo_id, filename=ckpt_name, local_dir=str(ckpt_dir))

    if str(vda_dir) not in sys.path:
        sys.path.insert(0, str(vda_dir))
    from video_depth_anything.video_depth import VideoDepthAnything

    t0 = time.time()
    vda_model = VideoDepthAnything(**_VDA_MODEL_CONFIGS[enc], metric=False)
    vda_model.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
    vda_model = vda_model.to("cuda").eval()

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale_d = min(1.0, float(max_res) / float(max(orig_w, orig_h)))
    dw = int(round(orig_w * scale_d))
    dh = int(round(orig_h * scale_d))
    dw += dw % 2
    dh += dh % 2
    frames_u8 = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (dh, dw):
            rgb = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        frames_u8.append(rgb)
    cap.release()
    if not frames_u8:
        raise RuntimeError(f"Could not decode frames from {video_path}")

    frames_np = np.stack(frames_u8, axis=0)
    with torch.inference_mode():
        vda_raw, _ = vda_model.infer_video_depth(frames_np, fps, input_size=518, device="cuda", fp32=False)
    vda_raw = np.asarray(vda_raw, dtype=np.float32)

    del vda_model
    gc.collect()
    torch.cuda.empty_cache()

    # Orientation check: higher disparity = closer foreground
    sky_med = float(np.median(vda_raw[0, : max(1, dh // 4), :]))
    fg_med = float(np.median(vda_raw[0, (3 * dh) // 4 :, :]))
    if sky_med > fg_med:
        log("Inverting VDA depth orientation so higher values represent closer foreground.")
        vda_raw = vda_raw.max() - vda_raw

    # Normalize depth resolution to 540p aspect-matched for clean-plate + DIS stabilization
    stab_h = min(540, orig_h)
    stab_w = max(16, int(round(orig_w * (stab_h / float(orig_h)))))
    stab_w += stab_w % 2
    stab_h += stab_h % 2
    if vda_raw.shape[1:] != (stab_h, stab_w):
        vda_540 = np.stack([cv2.resize(d_f, (stab_w, stab_h), interpolation=cv2.INTER_AREA) for d_f in vda_raw], axis=0)
        frames_540 = [
            cv2.resize(fr, (stab_w, stab_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            for fr in frames_u8
        ]
    else:
        vda_540 = vda_raw
        frames_540 = [fr.astype(np.float32) / 255.0 for fr in frames_u8]

    vda_stab_f16, p995_raw, p995_smooth = stabilize_depth_track(
        vda_540,
        p995_sigma=14.0,
        range_sigma=0.06,
        frames_rgb=frames_540,
        bg_clean_plate=True,
    )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        depth_stab=vda_stab_f16,
        raw_depths=vda_540.astype(np.float16),
        p995_raw=p995_raw,
        p995_smooth=p995_smooth,
        encoder=enc,
        max_res=max_res,
    )
    tmp_npz.replace(out_npz)
    log(f"Saved {out_npz} ({len(vda_stab_f16)} frames @ {stab_w}x{stab_h}) in {time.time() - t0:.1f}s")
    return out_npz


def run_matanyone2(
    video_path: Path,
    out_npz: Path,
    seed_mask_u8: np.ndarray,
    *,
    models_root: Path,
    auto_install: bool = True,
    n_warmup: int = 10,
) -> Path:
    """Run MatAnyone 2 on CUDA at native video resolution and write `fg_matte_ma2_u8.npz`."""
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Tier 2 MatAnyone 2 requires a CUDA GPU")

    _install_tier2_deps(auto_install)
    ma2_dir = _ensure_git_clone(_MA2_REPO_URL, models_root / "MatAnyone2", auto_install)
    if str(ma2_dir) not in sys.path:
        sys.path.insert(0, str(ma2_dir))

    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    from matanyone2.inference.inference_core import InferenceCore
    from matanyone2.utils.device import safe_autocast_decorator
    from matanyone2.utils.download_util import load_file_from_url
    from matanyone2.utils.get_default_model import get_matanyone2_model

    t0 = time.time()
    ckpt_dir = ma2_dir / "pretrained_models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = load_file_from_url(_MA2_WEIGHTS_URL, str(ckpt_dir))

    device = torch.device("cuda")
    model = get_matanyone2_model(ckpt_path, device)
    processor = InferenceCore(model, cfg=model.cfg)

    cap = cv2.VideoCapture(str(video_path))
    ok, bgr0 = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"Could not read frame 0 from {video_path}")
    h_vid, w_vid = bgr0.shape[:2]
    mask_u8 = np.asarray(seed_mask_u8, dtype=np.uint8)
    if mask_u8.shape != (h_vid, w_vid):
        mask_u8 = cv2.resize(mask_u8, (w_vid, h_vid), interpolation=cv2.INTER_NEAREST)

    mask_t = torch.from_numpy(mask_u8).float().to(device)
    rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
    img0_t = torch.from_numpy(rgb0).permute(2, 0, 1).float().to(device) / 255.0

    alphas_list = []

    @torch.inference_mode()
    @safe_autocast_decorator()
    def _run_stream() -> None:
        processor.step(img0_t, mask_t, objects=[1])
        out_prob = processor.step(img0_t, first_frame_pred=True)
        for _ in range(max(1, int(n_warmup))):
            out_prob = processor.step(img0_t, first_frame_pred=True)
        pha0 = processor.output_prob_to_mask(out_prob).clamp(0.0, 1.0).cpu().numpy()
        alphas_list.append(np.round(pha0 * 255.0).astype(np.uint8))

        while True:
            ok_f, bgr = cap.read()
            if not ok_f:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
            out_p = processor.step(img_t)
            pha = processor.output_prob_to_mask(out_p).clamp(0.0, 1.0).cpu().numpy()
            alphas_list.append(np.round(pha * 255.0).astype(np.uint8))

    try:
        _run_stream()
    finally:
        cap.release()
        del processor, model
        gc.collect()
        torch.cuda.empty_cache()

    alphas_u8 = np.stack(alphas_list, axis=0)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, alphas_u8=alphas_u8)
    tmp_npz.replace(out_npz)
    log(f"Saved {out_npz} ({alphas_u8.shape[0]} frames @ {w_vid}x{h_vid}) in {time.time() - t0:.1f}s")
    return out_npz


def ensure_tier2_caches(
    video_path: Path | str,
    out_dir: Path | str,
    *,
    want_depth: bool = True,
    want_fg_matte: bool = True,
    seed_depth_npz: Optional[Path | str] = None,
    seed_mask: Optional[Path | str] = None,
    vda_encoder: Optional[str] = None,
    vda_max_res: Optional[int] = None,
    ridge_split: float | str = "auto",
    models_root: Optional[Path | str] = None,
    optics_repo: Optional[Path | str] = None,
    auto_install: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Ensure Tier 2 depth (`depth_vda_f16.npz`) and/or matte (`fg_matte_ma2_u8.npz`) exist in `out_dir`.

    Idempotent: existing cache files are reused without running GPU inference unless `force=True`.
    """
    src = Path(video_path).resolve(strict=True)
    cache_dir = Path(out_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    mroot = Path(models_root or os.environ.get("CYCLOPS_TIER2_MODELS", "/work/tier2_models"))
    depth_path = cache_dir / DEPTH_VDA_FILENAME
    matte_path = cache_dir / FG_MATTE_MA2_FILENAME
    seed_png_used: Optional[Path] = Path(seed_mask).resolve() if seed_mask else None

    if seed_png_used is not None and not seed_png_used.is_file() and want_fg_matte and (force or not matte_path.is_file()):
        raise FileNotFoundError(f"Missing requested seed mask: {seed_png_used}")
    generated = []
    timings: Dict[str, float] = {}

    if want_depth and (force or not depth_path.is_file()):
        t_d = time.time()
        run_video_depth_anything(
            src,
            depth_path,
            models_root=mroot,
            optics_repo=optics_repo,
            vda_encoder=vda_encoder,
            vda_max_res=vda_max_res,
            auto_install=auto_install,
        )
        timings["vda_s"] = round(time.time() - t_d, 2)
        generated.append("depth_vda")

    if want_fg_matte and (force or not matte_path.is_file()):
        t_m = time.time()
        if seed_png_used is not None and seed_png_used.is_file():
            seed_u8 = cv2.imread(str(seed_png_used), cv2.IMREAD_GRAYSCALE)
            if seed_u8 is None:
                raise RuntimeError(f"Could not read seed mask image: {seed_png_used}")
        else:
            # Auto-derive a crisp frame-0 seed mask from frame 0 RGB + depth0
            seed_depth = Path(seed_depth_npz).resolve(strict=True) if seed_depth_npz else depth_path
            if not seed_depth.is_file():
                # Need depth0 to auto-seed MatAnyone 2
                run_video_depth_anything(
                    src,
                    depth_path,
                    models_root=mroot,
                    optics_repo=optics_repo,
                    vda_encoder=vda_encoder,
                    vda_max_res=vda_max_res,
                    auto_install=auto_install,
                )
                generated.append("depth_vda")
            cap0 = cv2.VideoCapture(str(src))
            ok0, bgr0 = cap0.read()
            cap0.release()
            if not ok0:
                raise RuntimeError(f"Could not decode frame 0 from {src}")
            rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            with np.load(seed_depth) as z:
                d0 = z["depth_stab"][0].astype(np.float32)
            seed_u8 = build_auto_seed_mask(rgb0, d0, ridge_split=ridge_split, optics_repo=optics_repo)
            seed_png_used = cache_dir / AUTO_SEED_FILENAME
            cv2.imwrite(str(seed_png_used), seed_u8)
            log(f"Auto-generated frame-0 seed mask -> {seed_png_used.name}")

        run_matanyone2(src, matte_path, seed_u8, models_root=mroot, auto_install=auto_install)
        timings["matanyone2_s"] = round(time.time() - t_m, 2)
        generated.append("fg_matte_ma2")

    return {
        "clip_cache": str(cache_dir),
        "depth_npz": str(depth_path) if depth_path.is_file() else None,
        "fg_matte_npz": str(matte_path) if matte_path.is_file() else None,
        "seed_mask_png": str(seed_png_used) if seed_png_used is not None else None,
        "generated": generated,
        "timings": timings,
    }


def _parse_ridge_split(val: str) -> float | str:
    if str(val).strip().lower() == "auto":
        return "auto"
    return float(val)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Tier 2 VDA depth + MatAnyone 2 foreground matte caches")
    ap.add_argument("--input", required=True, type=Path, help="Input video file")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output clip_cache directory")
    ap.add_argument("--seed-mask", type=Path, default=None, help="Optional frame-0 foreground seed mask PNG")
    ap.add_argument("--vda-encoder", choices=("vits", "vitb", "vitl"), default=None)
    ap.add_argument("--vda-max-res", type=int, default=None)
    ap.add_argument("--ridge-split", type=_parse_ridge_split, default="auto", help="Float depth split or 'auto' (Otsu)")
    ap.add_argument("--models-root", type=Path, default=None)
    ap.add_argument("--optics-repo", type=Path, default=None)
    ap.add_argument("--no-depth", action="store_true", help="Skip Video-Depth-Anything")
    ap.add_argument("--no-matte", action="store_true", help="Skip MatAnyone 2")
    ap.add_argument("--no-auto-install", action="store_true", help="Do not pip install or git clone missing models")
    ap.add_argument("--force", action="store_true", help="Regenerate caches even if files already exist")
    args = ap.parse_args()

    res = ensure_tier2_caches(
        args.input,
        args.out_dir,
        want_depth=not args.no_depth,
        want_fg_matte=not args.no_matte,
        seed_mask=args.seed_mask,
        vda_encoder=args.vda_encoder,
        vda_max_res=args.vda_max_res,
        ridge_split=args.ridge_split,
        models_root=args.models_root,
        optics_repo=args.optics_repo,
        auto_install=not args.no_auto_install,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
