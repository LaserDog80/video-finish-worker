# video-finish-worker

Modular, zero-key, one-clip-in → one-clip-out video finishing worker for cloud CPU/GPU pods.

## Recipe Schema (`finish_clip.py --recipe recipe.json`)

Every stage is independently toggleable (`null` = skipped):

```json
{
  "repair":    { "deband_luma": 0.006, "deband_chroma": 0.016, "deband_range": 20 },
  "firelight": { "settings": { "...": "..." } },
  "grade":     { "type": "y_curve" | "cdl_soft_toe" | "cube" | "none" },
  "filmic":    { "mode": "filmic" | "roughen" | "none", "preset": "night-35mm", "level": "B", "seed": 42 },
  "deliver":   { "codec": "prores422hq" | "dnxhr_hqx" }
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
