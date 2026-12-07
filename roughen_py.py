#!/usr/bin/env python3
"""
roughen_py.py — Pure-Python float32 film roughening pass (levels A / B / C).

Applies highlight halation screen blend, optical soften, black floor lift,
optional Rec.709 saturation, and clumped temporal grain in float32 NumPy + OpenCV
so results are bit-consistent across ARM and x86_64 at any resolution/fps.
"""

from __future__ import annotations

import cv2
import numpy as np

LEVELS = {
    "A": dict(grain=6,  soften=0.4, halation=0.10, lift=0.00, sat=1.00),
    "B": dict(grain=10, soften=0.6, halation=0.15, lift=0.02, sat=1.00),
    "C": dict(grain=16, soften=0.9, halation=0.25, lift=0.03, sat=0.85),
}


def _build_halation_lut() -> np.ndarray:
    """Natural cubic spline through (0,0), (0.55,0), (0.80,0.5), (1,1), clamped [0,1]."""
    xs = np.array([0.0, 0.55, 0.80, 1.0], dtype=np.float64)
    ys = np.array([0.0, 0.00, 0.50, 1.0], dtype=np.float64)
    n = len(xs) - 1
    h = np.diff(xs)
    a = ys.copy()
    mat = np.zeros((n + 1, n + 1), dtype=np.float64)
    rhs = np.zeros(n + 1, dtype=np.float64)
    mat[0, 0] = 1.0
    mat[n, n] = 1.0
    for i in range(1, n):
        mat[i, i - 1] = h[i - 1]
        mat[i, i] = 2.0 * (h[i - 1] + h[i])
        mat[i, i + 1] = h[i]
        rhs[i] = 3.0 * ((a[i + 1] - a[i]) / h[i] - (a[i] - a[i - 1]) / h[i - 1])
    c = np.linalg.solve(mat, rhs)
    b = np.zeros(n, dtype=np.float64)
    d = np.zeros(n, dtype=np.float64)
    for i in range(n):
        b[i] = (a[i + 1] - a[i]) / h[i] - h[i] * (2.0 * c[i] + c[i + 1]) / 3.0
        d[i] = (c[i + 1] - c[i]) / (3.0 * h[i])

    t = np.linspace(0.0, 1.0, 4096, dtype=np.float64)
    out = np.zeros_like(t)
    for i in range(n):
        m = (t >= xs[i]) & (t <= xs[i + 1] if i == n - 1 else t < xs[i + 1])
        dx = t[m] - xs[i]
        out[m] = a[i] + b[i] * dx + c[i] * dx * dx + d[i] * dx * dx * dx
    return np.clip(out, 0.0, 1.0).astype(np.float32)


class RoughenProcessor:
    def __init__(self, width: int, height: int, level: str = "B", seed: int = 42, overrides: dict | None = None):
        if level not in LEVELS:
            raise ValueError(f"Unknown roughen level '{level}'. Choose from {list(LEVELS)}")
        self.w = width
        self.h = height
        self.p = dict(LEVELS[level])
        if overrides:
            self.p.update(overrides)
        self.rng = np.random.default_rng(seed)
        self.hal_lut = _build_halation_lut()
        self.hal_tint = np.array([1.0, 0.6, 0.4], dtype=np.float32)

    def _apply_hal_curve(self, rgb: np.ndarray) -> np.ndarray:
        idx = np.clip(rgb * 4095.0, 0.0, 4095.0).astype(np.int32)
        return self.hal_lut[idx]

    def process_frame(self, rgb: np.ndarray, frame_idx: int = 0) -> np.ndarray:
        """Process a float32 RGB frame in [0, 1] -> float32 RGB in [0, 1]."""
        p = self.p

        hk = self._apply_hal_curve(rgb)
        hal = cv2.GaussianBlur(hk, (0, 0), sigmaX=18.0, sigmaY=18.0, borderType=cv2.BORDER_REPLICATE)
        hal = hal * self.hal_tint

        screen = 1.0 - (1.0 - rgb) * (1.0 - hal)
        img = rgb * (1.0 - p["halation"]) + screen * p["halation"]

        if p["soften"] > 0:
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=p["soften"], sigmaY=p["soften"], borderType=cv2.BORDER_REPLICATE)

        lift = float(p["lift"])
        if lift > 0:
            img = lift + img * (1.0 - lift)

        sat = float(p["sat"])
        if sat != 1.0:
            luma = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2])[..., None]
            img = luma + (img - luma) * sat

        g = float(p["grain"])
        if g > 0:
            gc = max(1.0, round(g / 3.0))
            ly_half = (g / 255.0) * 1.7320508
            lc_half = (gc / 255.0) * 1.7320508
            dy = self.rng.uniform(-ly_half, ly_half, (self.h, self.w)).astype(np.float32)
            du = self.rng.uniform(-lc_half, lc_half, (self.h, self.w)).astype(np.float32)
            dv = self.rng.uniform(-lc_half, lc_half, (self.h, self.w)).astype(np.float32)
            dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=0.45, sigmaY=0.45) - 0.0122
            du = cv2.GaussianBlur(du, (0, 0), sigmaX=0.45, sigmaY=0.45)
            dv = cv2.GaussianBlur(dv, (0, 0), sigmaX=0.45, sigmaY=0.45)
            dr = dy + 1.5748 * dv
            dg = dy - 0.1873 * du - 0.4681 * dv
            db = dy + 1.8556 * du
            img = img + np.stack([dr, dg, db], axis=-1)

        return np.clip(img, 0.0, 1.0)
