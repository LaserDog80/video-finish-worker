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
    import PyOpenColorIO as ocio
    import filmic_finish
    import roughen_py
    import grade_py

    try:
        import torch
        torch_info = f"torch {torch.__version__} (cuda={torch.cuda.is_available()})"
    except ImportError:
        torch_info = "torch=cpu-slim(omitted)"
    print(f"Python {sys.version.split()[0]} | {torch_info} | cv2 {cv2.__version__} | OCIO {ocio.__version__}")

    with tempfile.TemporaryDirectory(prefix="selftest_") as td:
        td = Path(td)
        src = td / "syn_src.mov"
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=0.24",
            "-f", "lavfi", "-i", "sine=f=1000:r=48000:d=0.24",
            "-vf", "format=yuv422p10le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
            "-pix_fmt", "yuv422p10le",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-c:a", "pcm_s24le", "-timecode", "01:00:00:00",
            "-movflags", "+write_colr", str(src),
        ], check=True)

        # 1. Test y_curve + Filmic -> ProRes 422 HQ (with audio + timecode preserved)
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
        assert j1["media_meta"]["has_audio"], f"Audio dropped: {j1['media_meta']}"
        assert j1["media_meta"]["timecode"] == "01:00:00:00", f"Timecode dropped: {j1['media_meta']}"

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
        assert j2["media_meta"]["has_audio"], f"DNxHR audio dropped: {j2['media_meta']}"

        # 3. Test OCIO chained pipeline: Rec.709 -> ACEScg -> CDL -> Rec.709 -> ProRes 422 HQ
        r3 = td / "recipe_ocio.json"
        r3.write_text(json.dumps({
            "repair": None,
            "firelight": None,
            "grade": {
                "type": "ocio",
                "config": "studio-config-latest",
                "steps": [
                    {"op": "colorspace", "src": "Gamma 2.4 Encoded Rec.709", "dst": "ACEScg"},
                    {"op": "cdl", "slope": [1.05, 1.0, 0.95], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "sat": 1.05},
                    {"op": "colorspace", "src": "ACEScg", "dst": "Gamma 2.4 Encoded Rec.709"},
                ],
            },
            "filmic": None,
            "deliver": {"codec": "prores422hq"},
        }))
        out3 = td / "out_ocio.mov"
        rep3 = td / "rep3.json"
        subprocess.run([
            sys.executable, str(HERE / "finish_clip.py"),
            "--input", str(src), "--output", str(out3),
            "--recipe", str(r3), "--report", str(rep3), "--threads", "2",
        ], check=True)
        j3 = json.loads(rep3.read_text())
        assert j3["decode_ok"], "OCIO output failed decode_ok"
        assert j3["ffprobe"]["pix_fmt"] == "yuv422p10le", f"Bad pix_fmt: {j3['ffprobe']}"
        assert j3["ffprobe"]["color_space"] == "bt709", f"Bad colorspace: {j3['ffprobe']}"
        assert j3["media_meta"]["has_audio"], f"OCIO audio dropped: {j3['media_meta']}"
        assert j3["media_meta"]["timecode"] == "01:00:00:00", f"OCIO timecode dropped: {j3['media_meta']}"

        # 4. Test OCIO guardrailed reference-image match + 16-bit pre_deband
        from PIL import Image
        ref_img = td / "ref_still.png"
        Image.new("RGB", (64, 64), (110, 45, 130)).save(ref_img)
        r4 = td / "recipe_ocio_ref.json"
        r4.write_text(json.dumps({
            "repair": None,
            "firelight": None,
            "grade": {
                "type": "ocio",
                "ref_image": str(ref_img),
                "pre_deband": True,
                "strength": 0.85,
                "highlight_rolloff": 0.68,
                "max_slope": 1.45,
                "skin_protect": 0.65,
            },
            "filmic": None,
            "deliver": {"codec": "prores422hq"},
        }))
        out4 = td / "out_ocio_ref.mov"
        rep4 = td / "rep4.json"
        subprocess.run([
            sys.executable, str(HERE / "finish_clip.py"),
            "--input", str(src), "--output", str(out4),
            "--recipe", str(r4), "--report", str(rep4), "--threads", "2",
        ], check=True)
        j4 = json.loads(rep4.read_text())
        assert j4["decode_ok"], "OCIO ref-match output failed decode_ok"
        assert j4["ffprobe"]["pix_fmt"] == "yuv422p10le", f"Bad pix_fmt: {j4['ffprobe']}"
        assert j4["media_meta"]["has_audio"], f"OCIO ref-match audio dropped: {j4['media_meta']}"
        assert j4["media_meta"]["timecode"] == "01:00:00:00", f"OCIO ref-match timecode dropped: {j4['media_meta']}"

        # 5. Optional cyclops-optics stages (when CYCLOPS_OPTICS_REPO is provided)
        import os
        optics_repo = os.environ.get("CYCLOPS_OPTICS_REPO")
        if optics_repo and (Path(optics_repo) / "optics" / "__init__.py").is_file():
            import numpy as np
            depth_npz = td / "depth_da2_f16.npz"
            d_arr = np.full((6, 36, 64), 0.05, dtype=np.float16)
            d_arr[:, 22:, :] = 0.85
            np.savez(depth_npz, depth_stab=d_arr, shape=np.array([36, 64], dtype=np.int32))

            r5 = td / "recipe_optics.json"
            r5.write_text(json.dumps({
                "repair": None,
                "firelight": {"engine": "optics", "preset": "hearth", "depth_npz": str(depth_npz)},
                "haze": {"preset": "arid_dust_haze", "depth_npz": str(depth_npz)},
                "rack_focus": {"preset": "portrait_shallow", "depth_npz": str(depth_npz)},
                "dust": {"preset": "candlelit_interior", "depth_npz": str(depth_npz), "mote_count": 32},
                "anamorphic": {"preset": "subtle-broadcast"},
                "grade": None,
                "filmic": {"mode": "filmic", "preset": "neutral-35mm", "seed": 42},
                "deliver": {"codec": "prores422hq"},
            }))
            out5 = td / "out_optics.mov"
            rep5 = td / "rep5.json"
            subprocess.run([
                sys.executable, str(HERE / "finish_clip.py"),
                "--input", str(src), "--output", str(out5),
                "--recipe", str(r5), "--report", str(rep5), "--threads", "2",
            ], check=True)
            j5 = json.loads(rep5.read_text())
            assert j5["decode_ok"], "Optics output failed decode_ok"
            for key in ("firelight_s", "haze_s", "rack_focus_s", "dust_s", "anamorphic_s", "filmic_s"):
                assert key in j5["timings"], f"Missing timing {key}: {j5['timings']}"
            assert j5.get("filmic_suppressed") == {
                "ca_strength": 0.0,
                "glare_strength": 0.0,
                "vignette_strength": 0.0,
            }, f"Unexpected filmic_suppressed: {j5.get('filmic_suppressed')}"
            assert j5["ffprobe"]["pix_fmt"] == "yuv422p10le"
            assert j5["ffprobe"]["color_space"] == "bt709"
            assert j5["media_meta"]["has_audio"]
            assert j5["media_meta"]["timecode"] == "01:00:00:00"

    print("SELF_TEST_OK | ProRes + DNxHR + y_curve + cdl_soft_toe + OCIO + ref-match/deband + filmic + roughen B + BT.709 + audio/TC verified.")


if __name__ == "__main__":
    main()
