#!/usr/bin/env python3
"""
grade_py.py — Generic pure-Python float32 + OpenColorIO grading helpers
(10-bit Y-curve, CDL + soft-toe curve, 3D .cube LUTs, OCIO .cube/.clf/CDL/ACES,
and 1-LSB 10-bit TPDF dither).
Immune to FFmpeg version / x86 SIMD differences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np


def _ss(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_cdl_soft_toe(rgb: np.ndarray, params: dict) -> np.ndarray:
    """Generic CDL (slope/offset/power) + luma-masked saturation + soft-toe black roll-off."""
    sl = np.array(params.get("slope", [1.0, 1.0, 1.0]), np.float32)
    of = np.array(params.get("offset", [0.0, 0.0, 0.0]), np.float32)
    pw = np.array(params.get("power", [1.0, 1.0, 1.0]), np.float32)
    blk = np.array(params.get("blk", [0.0, 0.0, 0.0]), np.float32)
    floor = np.array(params.get("floor", [0.0, 0.0, 0.0]), np.float32)
    knee = float(params.get("knee", 0.06))
    sat_boost = float(params.get("sat_boost", 0.0))
    sat_lo = float(params.get("sat_lo", 0.02))
    sat_hi = float(params.get("sat_hi", 0.10))
    undo_stops = float(params.get("undo_exposure_stops", 0.0))

    x = rgb
    if undo_stops != 0.0:
        k = np.float32(2.0 ** (-undo_stops / 2.4))
        x = x * k
    x = np.maximum(x * sl + of, 0.0) ** pw
    if sat_boost != 0.0:
        luma = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
        s = 1.0 + sat_boost * _ss(sat_lo, sat_hi, luma)
        x = np.clip(luma + (x - luma) * s, 0.0, 1.0)
    y = blk + x * (1.0 - blk)
    if knee > 0.0 and np.any(blk > floor):
        b0 = blk + np.maximum(of, 0.0) ** pw * (1.0 - blk)
        d = (b0 - floor) / np.maximum(1.0 - _ss(0.0, knee, b0), 1e-6)
        y = y - d * (1.0 - _ss(0.0, knee, y))
    return np.clip(y, 0.0, 1.0)


def load_cube(path: str | Path) -> np.ndarray:
    n = None
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("LUT_3D_SIZE"):
                n = int(line.split()[1])
                continue
            if line[0].isalpha():
                continue
            rows.append([float(v) for v in line.split()[:3]])
    if n is None:
        raise ValueError(f"No LUT_3D_SIZE found in {path}")
    arr = np.array(rows, dtype=np.float32).reshape(n, n, n, 3)  # [b][g][r]
    return arr.transpose(2, 1, 0, 3).copy()                     # -> [r][g][b]


def apply_cube(lut: np.ndarray, rgb: np.ndarray, undo_exposure_stops: float = 0.0) -> np.ndarray:
    x = rgb
    if undo_exposure_stops != 0.0:
        k = np.float32(2.0 ** (-undo_exposure_stops / 2.4))
        x = x * k
    n = lut.shape[0]
    s = np.clip(x, 0.0, 1.0) * (n - 1)
    i = np.minimum(np.floor(s).astype(np.int32), n - 2)
    f = s - i
    r, g, b = i[..., 0], i[..., 1], i[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]

    def at(dr, dg, db):
        return lut[r + dr, g + dg, b + db]

    c00 = at(0, 0, 0) * (1.0 - fr) + at(1, 0, 0) * fr
    c10 = at(0, 1, 0) * (1.0 - fr) + at(1, 1, 0) * fr
    c01 = at(0, 0, 1) * (1.0 - fr) + at(1, 0, 1) * fr
    c11 = at(0, 1, 1) * (1.0 - fr) + at(1, 1, 1) * fr
    c0 = c00 * (1.0 - fg) + c10 * fg
    c1 = c01 * (1.0 - fg) + c11 * fg
    return np.clip(c0 * (1.0 - fb) + c1 * fb, 0.0, 1.0)


def tpdf_dither_10bit(rgb: np.ndarray, rng: np.random.Generator, strength_lsb: float = 0.75) -> np.ndarray:
    """Invisible sub-1-LSB 10-bit triangular dither to prevent banding when encoding to yuv422p10le."""
    step = strength_lsb / 1023.0
    u1 = rng.random(rgb.shape, dtype=np.float32)
    u2 = rng.random(rgb.shape, dtype=np.float32)
    return np.clip(rgb + (u1 - u2) * step, 0.0, 1.0)


def _ocio_load_config(ocio: Any, config_spec: str | None, needs_config: bool) -> Any:
    if not config_spec:
        if needs_config:
            return ocio.Config.CreateFromBuiltinConfig("studio-config-latest")
        return ocio.Config.CreateRaw()
    if config_spec == "raw":
        return ocio.Config.CreateRaw()
    if config_spec.startswith("ocio://"):
        return ocio.Config.CreateFromFile(config_spec)
    p = Path(config_spec)
    if p.exists():
        return ocio.Config.CreateFromFile(str(p))
    return ocio.Config.CreateFromBuiltinConfig(config_spec)


def _ocio_direction(ocio: Any, name: str | None) -> Any:
    if (name or "forward").lower() == "inverse":
        return ocio.TRANSFORM_DIR_INVERSE
    return ocio.TRANSFORM_DIR_FORWARD


def _ocio_interpolation(ocio: Any, name: str | None) -> Any:
    key = (name or "tetrahedral").lower()
    table = {
        "tetrahedral": ocio.INTERP_TETRAHEDRAL,
        "linear": ocio.INTERP_LINEAR,
        "best": ocio.INTERP_BEST,
        "nearest": ocio.INTERP_NEAREST,
        "cubic": ocio.INTERP_CUBIC,
        "default": ocio.INTERP_DEFAULT,
    }
    if key not in table:
        raise ValueError(f"Unsupported OCIO interpolation '{name}' (choose from {sorted(table)})")
    return table[key]


def _normalize_ocio_steps(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand shorthand single-op OCIO grade configs into a normalized steps list."""
    if cfg.get("steps"):
        return list(cfg["steps"])
    steps: list[dict[str, Any]] = []
    if cfg.get("src") and cfg.get("dst"):
        steps.append({
            "op": "colorspace",
            "src": cfg["src"],
            "dst": cfg["dst"],
            "direction": cfg.get("direction", "forward"),
        })
    if cfg.get("cdl"):
        step = dict(cfg["cdl"])
        step["op"] = "cdl"
        steps.append(step)
    file_path = cfg.get("file") or cfg.get("lut_path") or cfg.get("clf_path")
    if file_path:
        steps.append({
            "op": "file",
            "path": str(file_path),
            "interpolation": cfg.get("interpolation", "tetrahedral"),
            "direction": cfg.get("direction", "forward"),
            "cccid": cfg.get("cccid", ""),
        })
    if cfg.get("display") and cfg.get("view"):
        steps.append({
            "op": "display",
            "src": cfg.get("display_src") or cfg.get("src", "ACEScg"),
            "display": cfg["display"],
            "view": cfg["view"],
            "look": cfg.get("look", ""),
            "direction": cfg.get("direction", "forward"),
        })
    if cfg.get("stops") is not None:
        steps.append({"op": "exposure", "stops": float(cfg["stops"])})
    if cfg.get("ref_image"):
        steps.append({
            "op": "match_ref",
            "ref_image": str(cfg["ref_image"]),
            "strength": float(cfg.get("strength", 0.85)),
            "highlight_rolloff": float(cfg.get("highlight_rolloff", 0.68)),
            "shadow_rolloff": float(cfg.get("shadow_rolloff", 0.10)),
            "max_slope": float(cfg.get("max_slope", 1.45)),
            "neutral_damp": float(cfg.get("neutral_damp", 0.50)),
            "skin_protect": float(cfg.get("skin_protect", 0.65)),
            "lut_size": int(cfg.get("lut_size", 33)),
        })
    if not steps:
        raise ValueError("OCIO grade requires 'steps' or at least one of: 'file'/'lut_path'/'clf_path', 'cdl', 'src'+'dst', 'display'+'view', 'stops', 'ref_image'")
    return steps


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def _rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lin = _srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    bv = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return np.stack([L, a, bv], axis=-1)


def _oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L, a, bv = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * bv
    m_ = L - 0.1055613458 * a - 0.0638541728 * bv
    s_ = L - 0.0894841775 * a - 1.2914855480 * bv
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return _linear_to_srgb(np.stack([r, g, b], axis=-1))


def _smooth_1d(y: np.ndarray, passes: int = 3) -> np.ndarray:
    out = y.copy()
    k = np.array([0.25, 0.5, 0.25])
    for _ in range(passes):
        out = np.convolve(np.pad(out, 1, mode="edge"), k, mode="valid")
    return out


def _cap_curve_slope(x: np.ndarray, y: np.ndarray, max_slope: float = 1.45, min_slope: float = 0.25) -> np.ndarray:
    """Enforce monotonic, bounded slope dY/dX in [min_slope, max_slope] to prevent sky/gradient tearing."""
    out = y.copy()
    for i in range(1, len(out)):
        dx = max(float(x[i] - x[i - 1]), 1e-6)
        dy = float(out[i] - out[i - 1])
        dy = min(max(dy, min_slope * dx), max_slope * dx)
        out[i] = out[i - 1] + dy
    # Softly re-center mean luminance so slope clamping doesn't drift overall exposure
    shift = float(y.mean() - out.mean())
    return np.clip(out + shift, 0.0, 1.0)


def solve_reference_cube(
    src_rgb: np.ndarray,
    ref_image_path: str | Path,
    out_cube_path: str | Path,
    *,
    strength: float = 0.85,
    highlight_rolloff: float = 0.68,
    shadow_rolloff: float = 0.10,
    max_slope: float = 1.45,
    neutral_damp: float = 0.50,
    skin_protect: float = 0.65,
    lut_size: int = 33,
) -> Path:
    """
    Solve a broadcast-safe 33^3 .cube 3D LUT matching a source clip's sampled RGB pixels
    to a target reference still in Oklab space, with built-in guardrails:
      - Highlight & shadow desaturation roll-off (protects bright skies & pure blacks)
      - Bounded luminance curve slope (prevents stretching 8-bit gradients/blocks)
      - Low-saturation neutral damping in highlights
      - Soft skin-tone hue vector protection
      - Iterative Oklab chroma gamut compression (no harsh clipping/solarization)
    """
    from PIL import Image

    ref_p = Path(ref_image_path)
    if not ref_p.exists():
        raise FileNotFoundError(f"Reference image not found: {ref_p}")

    ref_im = Image.open(ref_p).convert("RGB").resize((512, 288), Image.Resampling.BILINEAR)
    ref_rgb = np.asarray(ref_im, dtype=np.float64).reshape(-1, 3) / 255.0
    src_flat = np.asarray(src_rgb, dtype=np.float64).reshape(-1, 3)

    src_lab = _rgb_to_oklab(src_flat)
    ref_lab = _rgb_to_oklab(ref_rgb)
    src_mu, ref_mu = src_lab.mean(axis=0), ref_lab.mean(axis=0)

    # 1. Bounded-slope luminance quantile mapping
    qs = np.linspace(0.0, 1.0, 129)
    src_Lq = np.quantile(src_lab[:, 0], qs)
    ref_Lq = np.quantile(ref_lab[:, 0], qs)
    # Blend toward ref luminance scaled by strength, then smooth and cap slope
    l_blend = 0.55 * strength
    raw_Lq = _smooth_1d(l_blend * ref_Lq + (1.0 - l_blend) * src_Lq, passes=6)
    target_Lq = _cap_curve_slope(src_Lq, raw_Lq, max_slope=max_slope, min_slope=0.35)

    # 2. Measure 16-zone tonal chroma profiles for reference & source
    bins = np.linspace(0.0, 1.0, 17)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    ref_a_by_L = np.empty(len(bin_centers))
    ref_b_by_L = np.empty(len(bin_centers))
    src_a_by_L = np.empty(len(bin_centers))
    src_b_by_L = np.empty(len(bin_centers))
    for i in range(len(bin_centers)):
        mr = (ref_lab[:, 0] >= bins[i]) & (ref_lab[:, 0] < bins[i + 1])
        ref_a_by_L[i] = ref_lab[mr, 1].mean() if mr.sum() > 20 else ref_mu[1]
        ref_b_by_L[i] = ref_lab[mr, 2].mean() if mr.sum() > 20 else ref_mu[2]
        ms = (src_lab[:, 0] >= bins[i]) & (src_lab[:, 0] < bins[i + 1])
        src_a_by_L[i] = src_lab[ms, 1].mean() if ms.sum() > 20 else src_mu[1]
        src_b_by_L[i] = src_lab[ms, 2].mean() if ms.sum() > 20 else src_mu[2]

    ref_a_by_L = _smooth_1d(ref_a_by_L, passes=3)
    ref_b_by_L = _smooth_1d(ref_b_by_L, passes=3)
    src_a_by_L = _smooth_1d(src_a_by_L, passes=3)
    src_b_by_L = _smooth_1d(src_b_by_L, passes=3)

    # 3. Evaluate on 3D LUT grid (.cube order: B outer, G middle, R inner)
    n = int(lut_size)
    xs = np.linspace(0.0, 1.0, n, dtype=np.float64)
    B, G, R = np.meshgrid(xs, xs, xs, indexing="ij")
    grid_rgb = np.stack([R, G, B], axis=-1).reshape(-1, 3)
    grid_lab = _rgb_to_oklab(grid_rgb)

    L_in = grid_lab[:, 0]
    a_in = grid_lab[:, 1]
    b_in = grid_lab[:, 2]
    C_in = np.hypot(a_in, b_in)
    H_in = np.degrees(np.arctan2(b_in, a_in)) % 360.0

    # Smooth luminance remap
    L_out = np.clip(np.interp(L_in, src_Lq, target_Lq), 0.0, 1.0)

    # Guardrail A: Highlight & shadow desaturation roll-off (keeps bright skies & white fabric clean)
    hi_t = np.clip((L_in - highlight_rolloff) / max(1.0 - highlight_rolloff, 1e-4), 0.0, 1.0)
    hi_keep = 0.5 * (1.0 + np.cos(np.pi * hi_t))  # 1.0 below highlight_rolloff -> 0.0 at pure white
    lo_t = np.clip(L_in / max(shadow_rolloff, 1e-4), 0.0, 1.0)
    lo_keep = 0.5 * (1.0 - np.cos(np.pi * lo_t))  # 0.0 at pure black -> 1.0 above shadow_rolloff
    zone_keep = lo_keep * (0.18 + 0.82 * hi_keep)  # gentle 18% residual ambience in bright highlights, never neon-blocked

    # Guardrail B: Neutral-highlight damping (near-neutral greys in bright areas resist heavy tinting)
    is_neutral = np.exp(-((C_in / 0.035) ** 2))
    is_bright = np.clip((L_in - 0.55) / 0.35, 0.0, 1.0)
    neutral_scale = 1.0 - neutral_damp * is_neutral * is_bright

    # Guardrail C: Soft skin-tone protection (Oklab skin hue ~35°–65°, moderate chroma, mid-L)
    dh = np.abs(((H_in - 48.0 + 180.0) % 360.0) - 180.0)
    skin_h = np.exp(-((dh / 22.0) ** 2))
    skin_c = np.exp(-(((C_in - 0.075) / 0.055) ** 2)) * np.clip(C_in / 0.025, 0.0, 1.0)
    skin_l = np.exp(-(((L_in - 0.58) / 0.25) ** 2))
    skin_mask = skin_protect * skin_h * skin_c * skin_l

    ref_a = np.interp(L_out, bin_centers, ref_a_by_L)
    ref_b = np.interp(L_out, bin_centers, ref_b_by_L)
    src_a = np.interp(L_in, bin_centers, src_a_by_L)
    src_b = np.interp(L_in, bin_centers, src_b_by_L)

    # Preserve source hue separation without amplifying noise (0.85x), add guardrailed reference mood
    mood_weight = strength * zone_keep * neutral_scale * (1.0 - skin_mask)
    a_graded = (a_in - src_a) * 0.85 + mood_weight * ref_a + skin_mask * a_in
    b_graded = (b_in - src_b) * 0.85 + mood_weight * ref_b + skin_mask * b_in

    # Guardrail D: Iterative Oklab chroma gamut compression (preserves L & hue, zero solarization)
    L, a, bv = L_out.copy(), a_graded.copy(), b_graded.copy()
    for _ in range(8):
        l_ = L + 0.3963377774 * a + 0.2158037573 * bv
        m_ = L - 0.1055613458 * a - 0.0638541728 * bv
        s_ = L - 0.0894841775 * a - 1.2914855480 * bv
        l3, m3, s3 = l_ ** 3, m_ ** 3, s_ ** 3
        rr = +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
        gg = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
        bb = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
        oog = (rr < 0.0) | (gg < 0.0) | (bb < 0.0) | (rr > 1.0) | (gg > 1.0) | (bb > 1.0)
        if not np.any(oog):
            break
        a = np.where(oog, a * 0.88, a)
        bv = np.where(oog, bv * 0.88, bv)

    out_rgb = np.clip(_oklab_to_rgb(np.stack([L, a, bv], axis=-1)), 0.0, 1.0)
    out_p = Path(out_cube_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'TITLE "RefMatch {ref_p.stem}"',
        f"LUT_3D_SIZE {n}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in out_rgb)
    out_p.write_text("\n".join(lines) + "\n")
    return out_p


class OCIOGradeProcessor:
    """
    Float32 OpenColorIO grading processor compiled into a single C++ CPUProcessor.
    Supports .cube, .clf, .ctf, .3dl, .cc/.ccc, ASC CDL, colorspace transforms
    (ACEScg/Rec.709/LogC/etc. via built-in ACES studio/cg configs or custom .ocio),
    display/view transforms, and linear exposure stops.
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        src_sample_rgb: np.ndarray | None = None,
        workdir: str | Path | None = None,
    ) -> None:
        import tempfile
        import PyOpenColorIO as ocio

        self.ocio_version = ocio.__version__
        self.undo_exposure_stops = float(cfg.get("undo_exposure_stops", 0.0))
        self.clamp_output = bool(cfg.get("clamp_output", True))
        steps = _normalize_ocio_steps(cfg)
        needs_config = any(s.get("op") in ("colorspace", "display") for s in steps)
        self.config = _ocio_load_config(ocio, cfg.get("config"), needs_config)
        self.config_name = self.config.getName() or "raw"
        self._tmp_files: list[Path] = []

        group = ocio.GroupTransform()
        self.step_summary: list[str] = []

        for step in steps:
            op = (step.get("op") or "").lower()
            direction = _ocio_direction(ocio, step.get("direction"))

            if op == "file":
                path = Path(step["path"])
                if not path.exists():
                    raise FileNotFoundError(f"OCIO transform file not found: {path}")
                interp = _ocio_interpolation(ocio, step.get("interpolation"))
                ft = ocio.FileTransform(
                    src=str(path),
                    cccId=str(step.get("cccid") or ""),
                    interpolation=interp,
                    direction=direction,
                )
                group.appendTransform(ft)
                self.step_summary.append(f"file:{path.name}")

            elif op == "cdl":
                style = (
                    ocio.CDL_NO_CLAMP
                    if (step.get("style") or "asc").lower() == "no_clamp"
                    else ocio.CDL_ASC
                )
                cdl = ocio.CDLTransform(
                    slope=[float(v) for v in step.get("slope", [1.0, 1.0, 1.0])],
                    offset=[float(v) for v in step.get("offset", [0.0, 0.0, 0.0])],
                    power=[float(v) for v in step.get("power", [1.0, 1.0, 1.0])],
                    sat=float(step.get("sat", 1.0)),
                    direction=direction,
                )
                cdl.setStyle(style)
                group.appendTransform(cdl)
                self.step_summary.append("cdl")

            elif op == "colorspace":
                src_cs = step["src"]
                dst_cs = step["dst"]
                cst = ocio.ColorSpaceTransform(src=src_cs, dst=dst_cs, direction=direction)
                group.appendTransform(cst)
                self.step_summary.append(f"cs:{src_cs}->{dst_cs}")

            elif op == "display":
                dvt = ocio.DisplayViewTransform(
                    src=step["src"],
                    display=step["display"],
                    view=step["view"],
                    direction=direction,
                )
                if step.get("look"):
                    lt = ocio.LookTransform(
                        src=step["src"],
                        dst=step["src"],
                        looks=str(step["look"]),
                        direction=direction,
                    )
                    group.appendTransform(lt)
                group.appendTransform(dvt)
                self.step_summary.append(f"display:{step['display']}/{step['view']}")

            elif op == "exposure":
                ec = ocio.ExposureContrastTransform(
                    style=ocio.EXPOSURE_CONTRAST_LINEAR,
                    exposure=float(step.get("stops", 0.0)),
                    contrast=float(step.get("contrast", 1.0)),
                    gamma=float(step.get("gamma", 1.0)),
                    pivot=float(step.get("pivot", 0.18)),
                    direction=direction,
                )
                group.appendTransform(ec)
                self.step_summary.append(f"exposure:{float(step.get('stops', 0.0)):+.2f}ev")

            elif op == "match_ref":
                if src_sample_rgb is None:
                    raise ValueError("OCIO 'match_ref' step requires source clip frame samples")
                ref_p = Path(step["ref_image"])
                wd = Path(workdir) if workdir else Path(tempfile.gettempdir())
                cube_out = wd / f"ocio_ref_match_{len(self._tmp_files)}.cube"
                solve_reference_cube(
                    src_sample_rgb,
                    ref_p,
                    cube_out,
                    strength=float(step.get("strength", 0.85)),
                    highlight_rolloff=float(step.get("highlight_rolloff", 0.68)),
                    shadow_rolloff=float(step.get("shadow_rolloff", 0.10)),
                    max_slope=float(step.get("max_slope", 1.45)),
                    neutral_damp=float(step.get("neutral_damp", 0.50)),
                    skin_protect=float(step.get("skin_protect", 0.65)),
                    lut_size=int(step.get("lut_size", 33)),
                )
                self._tmp_files.append(cube_out)
                ft = ocio.FileTransform(
                    src=str(cube_out),
                    interpolation=ocio.INTERP_TETRAHEDRAL,
                    direction=direction,
                )
                group.appendTransform(ft)
                self.step_summary.append(f"match_ref:{ref_p.name}")

            else:
                raise ValueError(f"Unsupported OCIO step op: '{op}'")

        opt = (
            ocio.OPTIMIZATION_LOSSLESS
            if cfg.get("lossless", False)
            else ocio.OPTIMIZATION_DEFAULT
        )
        proc = self.config.getProcessor(group)
        self.cpu = proc.getOptimizedCPUProcessor(
            ocio.BIT_DEPTH_F32, ocio.BIT_DEPTH_F32, opt
        )

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(rgb, dtype=np.float32)
        if not arr.flags.writeable:
            arr = arr.copy()
        if self.undo_exposure_stops != 0.0:
            k = np.float32(2.0 ** (-self.undo_exposure_stops / 2.4))
            arr = arr * k
        self.cpu.applyRGB(arr)
        if self.clamp_output:
            np.clip(arr, 0.0, 1.0, out=arr)
        return arr
