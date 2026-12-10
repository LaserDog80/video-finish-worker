# video-finish-worker

Modular, zero-key, one-clip-in → one-clip-out video finishing worker for cloud CPU/GPU pods.

## Recipe Schema (`finish_clip.py --recipe recipe.json`)

Every stage is independently toggleable (`null` = skipped):

```json
{
  "repair":    { "deband_luma": 0.006, "deband_chroma": 0.016, "deband_range": 20 },
  "firelight": { "settings": { "...": "..." } },
  "grade":     { "type": "y_curve" | "cdl_soft_toe" | "cube" | "ocio" | "none" },
  "filmic":    { "mode": "filmic" | "roughen" | "none", "preset": "night-35mm", "level": "B", "seed": 42 },
  "deliver":   { "codec": "prores422hq" | "dnxhr_hqx", "preserve_audio": true, "preserve_timecode": true }
}
```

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
- `settings` (dict) or `settings_path`: passed to `firelight.py --settings`.
- `workers` (int, optional): frame threads for firelight. Default `min(--threads, 4)`. Budget about 250 MB RAM per worker at 1080p.
- `analysis_cache` (bool, default `true`): reuse per-input analysis across jobs on the same machine.

Both are speed-only and are passed only when the supplied `firelight.py` supports them, so older firelight archives still run.

## Public GHCR Images
- `ghcr.io/laserdog80/video-finish-worker:cpu` — slim Python 3.13 + FFmpeg 7.1 + OpenCV/NumPy/Pillow
- `ghcr.io/laserdog80/video-finish-worker:gpu` — PyTorch 2.7.1 CUDA 12.8 + FFmpeg 9.1 + pre-cached RAFT-Large weights
