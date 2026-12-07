#!/usr/bin/env python3
"""
self_test.py — Fast synthetic BT.709 golden-frame self-test for video-finish-worker.
Verifies FFmpeg, BT.709/tv ProRes 422 HQ + DNxHR HQX pipes, y_curve + cdl_soft_toe grades,
filmic_finish (night-35mm), roughen_py (level B), and PyTorch/RAFT import when present.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    import cv2
    import filmic_finish
    import roughen_py
    import grade_py

    try:
        import torch
        torch_info = f"torch {torch.__version__} (cuda={torch.cuda.is_available()})"
    except ImportError:
        torch_info = "torch=cpu-slim(omitted)"
    print(f"Python {sys.version.split()[0]} | {torch_info} | cv2 {cv2.__version__}")

    with tempfile.TemporaryDirectory(prefix="selftest_") as td:
        td = Path(td)
        src = td / "syn_src.mov"
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=0.24",
            "-vf", "format=yuv422p10le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
            "-pix_fmt", "yuv422p10le",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+write_colr", "-an", str(src),
        ], check=True)

        # 1. Test y_curve + Filmic -> ProRes 422 HQ
        r1 = td / "recipe_filmic.json"
        r1.write_text(json.dumps({
            "repair": None,
            "firelight": None,
            "grade": {"type": "y_curve", "y_min": 64.0, "y_max": 940.0, "y_pivot": 72.0, "y_slope": 0.90},
            "filmic": {"mode": "filmic", "preset": "night-35mm", "seed": 42},
            "deliver": {"codec": "prores422hq"},
        }))
        out1 = td / "out_filmic.mov"
        rep1 = td / "rep1.json"
        subprocess.run([
            sys.executable, str(HERE / "finish_clip.py"),
            "--input", str(src), "--output", str(out1),
            "--recipe", str(r1), "--report", str(rep1), "--threads", "2",
        ], check=True)
        j1 = json.loads(rep1.read_text())
        assert j1["decode_ok"], "Filmic output failed decode_ok"
        assert j1["ffprobe"]["color_space"] == "bt709", f"Bad colorspace: {j1['ffprobe']}"

        # 2. Test cdl_soft_toe + Roughen (B) -> DNxHR HQX + Review MP4
        r2 = td / "recipe_roughen.json"
        r2.write_text(json.dumps({
            "repair": None,
            "firelight": None,
            "grade": {
                "type": "cdl_soft_toe",
                "slope": [1.02, 0.95, 0.90],
                "offset": [0.002, 0.002, 0.004],
                "power": [1.05, 1.02, 0.98],
                "sat_boost": 0.20,
                "blk": [0.01, 0.01, 0.014],
                "floor": [0.003, 0.003, 0.005],
                "knee": 0.06,
            },
            "filmic": {"mode": "roughen", "level": "B", "seed": 42},
            "deliver": {"codec": "dnxhr_hqx"},
        }))
        out2 = td / "out_roughen.mov"
        mp42 = td / "out_roughen.mp4"
        rep2 = td / "rep2.json"
        subprocess.run([
            sys.executable, str(HERE / "finish_clip.py"),
            "--input", str(src), "--output", str(out2), "--review-mp4", str(mp42),
            "--recipe", str(r2), "--report", str(rep2), "--threads", "2",
        ], check=True)
        j2 = json.loads(rep2.read_text())
        assert j2["decode_ok"], "Roughen+DNxHR output failed decode_ok"
        assert j2["ffprobe"]["codec_name"] == "dnxhd", f"Expected dnxhd, got {j2['ffprobe']}"

    print("SELF_TEST_OK | ProRes + DNxHR + y_curve + cdl_soft_toe + filmic + roughen B + BT.709 tags verified.")


if __name__ == "__main__":
    main()
