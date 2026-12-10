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
    if not steps:
        raise ValueError("OCIO grade requires 'steps' or at least one of: 'file'/'lut_path'/'clf_path', 'cdl', 'src'+'dst', 'display'+'view', 'stops'")
    return steps


class OCIOGradeProcessor:
    """
    Float32 OpenColorIO grading processor compiled into a single C++ CPUProcessor.
    Supports .cube, .clf, .ctf, .3dl, .cc/.ccc, ASC CDL, colorspace transforms
    (ACEScg/Rec.709/LogC/etc. via built-in ACES studio/cg configs or custom .ocio),
    display/view transforms, and linear exposure stops.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        import PyOpenColorIO as ocio

        self.ocio_version = ocio.__version__
        self.undo_exposure_stops = float(cfg.get("undo_exposure_stops", 0.0))
        self.clamp_output = bool(cfg.get("clamp_output", True))
        steps = _normalize_ocio_steps(cfg)
        needs_config = any(s.get("op") in ("colorspace", "display") for s in steps)
        self.config = _ocio_load_config(ocio, cfg.get("config"), needs_config)
        self.config_name = self.config.getName() or "raw"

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
