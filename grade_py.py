#!/usr/bin/env python3
"""
grade_py.py — Generic pure-Python float32 grading helpers
(10-bit Y-curve, CDL + soft-toe curve, 3D .cube LUTs, 1-LSB 10-bit TPDF dither).
Immune to FFmpeg version / x86 SIMD differences.
"""

from __future__ import annotations

from pathlib import Path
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
