# video-finish-worker

Modular, zero-key, one-clip-in → one-clip-out video finishing worker for cloud CPU/GPU pods.

## Recipe Schema (`finish_clip.py --recipe recipe.json`)

Every stage is independently toggleable (`null` = skipped):

```json
{
  "repair":     { "deband_luma": 0.006, "deband_chroma": 0.016, "deband_range": 20 },
  "firelight":  { "settings": { "...": "..." } },
  "haze":       { "preset": "arid_dust_haze", "depth_npz": "/path/to/depth_da2_f16.npz" },
  "rack_focus": { "preset": "sh058_v003", "depth_npz": "/path/to/depth_da2_f16.npz" },
  "dust":       { "preset": "candlelit_interior", "clip_cache": "/path/to/clip_cache/<hash>" },
  "anamorphic": { "preset": "panavision-c", "strength": 1.0 },
  "grade":      { "type": "y_curve" | "cdl_soft_toe" | "cube" | "ocio" | "none" },
  "filmic":     { "mode": "filmic" | "roughen" | "none", "preset": "night-35mm", "level": "B", "seed": 42 },
  "deliver":    { "codec": "prores422hq" | "dnxhr_hqx", "preserve_audio": true, "preserve_timecode": true }
}
```

### Optical stages (`firelight`, `haze`, `rack_focus`, `dust`, `anamorphic`)
Optional float32 linear BT.709 stages powered by `cyclops-optics` (loaded from stage `repo`, `CYCLOPS_OPTICS_REPO`, `cyclops_optics_tgz` in `pod_worker.py`, or an installed `optics` package). They run after `repair` and before `grade`/`filmic` in physical order (`firelight` -> `haze` -> `rack_focus` -> `dust` -> `anamorphic`).

- When `firelight` specifies `"engine": "optics"` (or a `preset` such as `"candle"`, `"hearth"`, `"torch"`, `"ember_glow"` without legacy `settings`/`settings_path`), `finish_clip.py` runs `optics.firelight` and automatically forwards its generated flicker curve to downstream `dust` unless `dust` already provides `firelight_npz`.
- When `anamorphic` is active (`strength > 0`), `finish_clip.py` automatically suppresses duplicate spherical `ca_strength`, `glare_strength`, and `vignette_strength` in `filmic_finish.py` unless explicitly overridden in `filmic.overrides`, and logs `filmic_suppressed` in the report JSON.
- `firelight`, `haze`, `rack_focus`, `dust`, and `anamorphic` accept either explicit `.npz` paths (`depth_npz`, `camera_npz`, `firelight_npz`) or a `clip_cache` folder containing `depth_da2_f16.npz`, `camera.npz`, and `firelight_field.npz`.

### OpenColorIO (`grade.type = "ocio"`)
Runs in 32-bit float via `PyOpenColorIO` with built-in ACES configs (`studio-config-latest` / `cg-config-latest`) or a custom `.ocio` file, preserving 10-bit ProRes 422 HQ, BT.709 tags, audio, and timecode:

- **Single `.cube` or `.clf` file:** `{"type": "ocio", "file": "/path/to/look.cube"}` (tetrahedral interpolation by default)
- **ASC CDL:** `{"type": "ocio", "cdl": {"slope": [1.05, 1.0, 0.95], "offset": [0, 0, 0], "power": [1, 1, 1], "sat": 1.05}}`
- **Reference-image match (broadcast-safe):** `{"type": "ocio", "ref_image": "/path/to/still.jpg", "pre_deband": "auto", "strength": 0.85, "highlight_rolloff": 0.68, "max_slope": 1.45, "neutral_damp": 0.50, "skin_protect": 0.65}` — solves a smooth 33³ `.cube` LUT in Oklab with highlight/shadow desaturation roll-off, capped tonal slope, neutral-highlight damping, skin-tone protection, and optional 16-bit pre-grade `deband` (`true`, `false`, or `"auto"` which deband-smooths 8-bit H.264/AI inputs while leaving 10-bit ProRes masters untouched).
- **Chained pipeline (`steps`):**
  ```json
  {
    "type": "ocio",
    "config": "studio-config-latest",
    "steps": [
      {"op": "colorspace", "src": "Gamma 2.4 Encoded Rec.709", "dst": "ACEScg"},
      {"op": "exposure", "stops": 0.25},
      {"op": "cdl", "slope": [1.05, 1.0, 0.95], "offset": [0, 0, 0], "power": [1, 1, 1], "sat": 1.05},
      {"op": "file", "path": "/path/to/look.clf"},
      {"op": "colorspace", "src": "ACEScg", "dst": "Gamma 2.4 Encoded Rec.709"}
    ]
  }
  ```

### Firelight stage options
- **Cyclops Optics mode:** `"engine": "optics"` with `"preset": "candle" | "hearth" | "torch" | "ember_glow"` (plus optional parameter overrides, `depth_npz`, `camera_npz`, `clip_cache`).
- **Legacy `firelight-video` mode:** `settings` (dict) or `settings_path` passed to `firelight.py --settings`, plus optional `workers` (default `min(--threads, 4)`) and `analysis_cache` (default `true`). Both flags are passed only when the supplied `firelight.py` supports them.

## Public GHCR Images
- `ghcr.io/laserdog80/video-finish-worker:cpu` — slim Python 3.13 + FFmpeg 7.1 + OpenCV/NumPy/Pillow
- `ghcr.io/laserdog80/video-finish-worker:gpu` — PyTorch 2.7.1 CUDA 12.8 + FFmpeg 9.1 + pre-cached RAFT-Large weights
