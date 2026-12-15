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
        assert j1["ffprobe"]["color_range"] == "tv"
        from mov_range import mark_limited
        from finish_clip import probe_audio_and_timecode, probe_video
        import hashlib
        digest = hashlib.sha256(out1.read_bytes()).digest()
        mark_limited(out1)
        assert hashlib.sha256(out1.read_bytes()).digest() == digest
        malformed = td / "malformed.mov"
        malformed.write_bytes(b"\x00\x00\x00\x20moovtruncated")
        try:
            mark_limited(malformed)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted invalid movie index")

        # A silent remux must preserve the compressed pictures without inherited audio or timecode.
        silent = td / "silent.mov"
        silent_recipe = td / "silent.json"
        silent_recipe.write_text(json.dumps({"deliver": {"preserve_audio": False, "preserve_timecode": False}}))
        subprocess.run([sys.executable, str(HERE / "finish_clip.py"), "--input", str(out1),
                        "--output", str(silent), "--recipe", str(silent_recipe)], check=True)
        assert probe_video(silent)["color_range"] == "tv"
        meta = probe_audio_and_timecode(silent)
        assert not meta["has_audio"] and not meta["timecode"], meta

        def compressed_hash(path):
            return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                                            "-c:v", "copy", "-f", "hash", "-"])
        assert compressed_hash(out1) == compressed_hash(silent)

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

            # 5b. Tier 2 Optical Transmittance E2E via clip_cache auto-discovery (depth_vda_f16 + fg_matte_ma2_u8)
            t2_cache = td / "tier2_clip_cache"
            t2_cache.mkdir()
            np.savez(t2_cache / "depth_vda_f16.npz", depth_stab=d_arr)
            ma_arr = np.zeros((6, 180, 320), dtype=np.uint8)
            ma_arr[:, 120:, :] = 255
            np.savez_compressed(t2_cache / "fg_matte_ma2_u8.npz", alphas_u8=ma_arr)
            r5b = td / "recipe_tier2_transmittance.json"
            r5b.write_text(json.dumps({
                "rack_focus": {
                    "preset": "sh058_transmittance",
                    "clip_cache": str(t2_cache),
                    "pull_start_sec": 0.05,
                    "pull_end_sec": 0.15,
                    "tier2": True,
                },
                "deliver": {"codec": "prores422hq"},
            }))
            out5b = td / "out_tier2_rf.mov"
            mp45b = td / "out_tier2_rf.mp4"
            rep5b = td / "rep5b.json"
            subprocess.run([
                sys.executable, str(HERE / "finish_clip.py"),
                "--input", str(src), "--output", str(out5b), "--review-mp4", str(mp45b),
                "--recipe", str(r5b), "--report", str(rep5b), "--threads", "2",
            ], check=True)
            j5b = json.loads(rep5b.read_text())
            assert j5b["decode_ok"], "Tier 2 rack_focus output failed decode_ok"
            assert j5b["rack_focus"]["matte_mode"] == "optical_transmittance"
            assert j5b["rack_focus"]["depth_npz"].endswith("depth_vda_f16.npz")
            assert j5b["rack_focus"]["fg_matte_npz"].endswith("fg_matte_ma2_u8.npz")
            assert j5b["rack_focus"]["effective_grain_sigma"] > 0.0
            # Confirm review MP4 has zero B-frames (-bf 0)
            ptypes = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "frame=pict_type", "-of", "csv=p=0", str(mp45b),
            ], text=True).strip().splitlines()
            assert ptypes and "B" not in ptypes, f"Review MP4 should have 0 B-frames, got {ptypes}"

        # 6. Test Phase 1 QC-parity repairs (conform + colour_tags + legalize_signal + luma_offset + audio_sync + audio_loudnorm)
        import numpy as np
        import re as _re
        bad_src = td / "bad_qc_src.mkv"
        # Build 75-frame (3.0s @ 25fps) clip with: missing colour tags, illegal luma/chroma spikes (BRNG > 0),
        # odd width (159x90), non-zero start PTS (+1.0s), and loud clipping 1kHz sine audio (-3 dBFS)
        bw, bh, bn = 158, 90, 75
        raw_frames = []
        for idx in range(bn):
            y = np.full((bh, bw), 500, dtype="<u2")
            y[0:12, :] = 1000  # super-white illegal excursion (> 940)
            y[12:24, :] = 10   # sub-black illegal excursion (< 64)
            uv = np.full((bh, bw), 512, dtype="<u2")
            uv[0:10, :] = 1010 # illegal chroma (> 960)
            raw_frames.append(y.tobytes() + uv.tobytes())
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-s", f"{bw}x{bh}", "-r", "24", "-i", "pipe:0",
            "-f", "lavfi", "-i", "sine=f=1000:r=44100:d=3.125,volume=0.95",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", "setpts=PTS+1.0/TB",
            "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv422p10le",
            "-c:a", "pcm_s16le", "-metadata", "timecode=01:00:00:00", str(bad_src),
        ], input=b"".join(raw_frames), check=True)

        r6 = td / "recipe_qc_repairs.json"
        r6.write_text(json.dumps({
            "repairs": [
                {"id": "repair.conform", "parameters": {"target_fps": "25/1", "target_width": 160, "target_height": 90, "reset_pts": True}},
                {"id": "repair.colour_tags", "parameters": {"mode": "stamp_bt709_limited"}},
                {"id": "repair.luma_offset", "parameters": {"offset": 0.02, "start_frame": 0, "end_frame": 10}},
                {"id": "repair.legalize_signal", "parameters": {"mode": "soft_knee", "knee": 0.03}},
                {"id": "repair.audio_sync", "parameters": {"offset_seconds": -0.05, "sample_rate": 48000}},
                {"id": "repair.audio_loudnorm", "parameters": {"target_lufs": -23.0, "true_peak_max_dbtp": -1.0, "sample_rate": 48000}},
            ],
            "deliver": {"codec": "ffv1", "review_tune_grain": False},
        }))
        out6 = td / "out_qc_repaired.mkv"
        mp46 = td / "out_qc_repaired.mp4"
        rep6 = td / "rep6.json"
        subprocess.run([
            sys.executable, str(HERE / "finish_clip.py"),
            "--input", str(bad_src), "--output", str(out6), "--review-mp4", str(mp46),
            "--recipe", str(r6), "--report", str(rep6), "--threads", "2",
        ], check=True)
        j6 = json.loads(rep6.read_text())
        assert j6["media_meta"]["timecode"] == "01:00:00:00", j6["media_meta"]
        assert j6["decode_ok"], "QC repaired output failed decode_ok"
        assert j6["ffprobe"]["width"] == 160 and j6["ffprobe"]["height"] == 90, f"Bad geometry: {j6['ffprobe']}"
        assert j6["ffprobe"]["r_frame_rate"] == "25/1", f"Bad fps: {j6['ffprobe']}"
        assert j6["ffprobe"]["color_space"] == "bt709" and j6["ffprobe"]["color_range"] == "tv", f"Bad colour: {j6['ffprobe']}"
        assert j6["repairs"]["pixel"]["illegal_samples_before"] > 0
        assert j6["repairs"]["pixel"]["illegal_samples_after"] == 0
        a_streams = j6["media_meta"]["audio_streams"]
        assert len(a_streams) == 1 and a_streams[0]["codec_name"] == "pcm_s24le" and int(a_streams[0]["sample_rate"]) == 48000, f"Bad audio: {a_streams}"
        # Independent BRNG == 0 check via signalstats on FFV1 output
        brng_out = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(out6), "-map", "0:v:0", "-an",
            "-vf", "signalstats=stat=brng,metadata=mode=print:file=-", "-f", "null", "-",
        ], text=True)
        brng_vals = [float(line.split("=", 1)[1]) for line in brng_out.splitlines() if line.startswith("lavfi.signalstats.BRNG=")]
        assert brng_vals and max(brng_vals) == 0.0, f"Expected BRNG==0.0 after legalization, got max={max(brng_vals) if brng_vals else None}"
        # Independent EBU R128 loudness check via loudnorm
        ln_proc = subprocess.run([
            "ffmpeg", "-v", "info", "-i", str(out6), "-map", "0:a:0", "-vn",
            "-af", "loudnorm=print_format=json", "-f", "null", "-",
        ], capture_output=True, text=True, check=True)
        ln_m = _re.search(r'\{\s*"input_i".*?\}', ln_proc.stderr, _re.S)
        assert ln_m, "Missing loudnorm verification output"
        ln_data = json.loads(ln_m.group())
        out_i, out_tp = float(ln_data["input_i"]), float(ln_data["input_tp"])
        assert -25.0 <= out_i <= -21.0, f"Repaired integrated loudness out of range: {out_i} LUFS"
        assert out_tp <= -0.5, f"Repaired true peak exceeded ceiling: {out_tp} dBTP"

        # 7. CPU-safe unit checks for Tier 2 cache priority, auto-seed, reuse, and pod_worker recipe injection
        sys.path.insert(0, str(HERE))
        import finish_clip
        import pod_worker
        import tier2_prep

        cc = td / "cache_prio"
        cc.mkdir()
        (cc / "depth_da2_f16.npz").write_bytes(b"da2")
        p1 = finish_clip._resolve_clip_cache_paths({"clip_cache": str(cc)})
        assert p1["depth_npz"] == cc / "depth_da2_f16.npz" and p1["fg_matte_npz"] is None
        (cc / "depth_vda_f16.npz").write_bytes(b"vda")
        (cc / "fg_matte_ma2_u8.npz").write_bytes(b"ma2")
        p2 = finish_clip._resolve_clip_cache_paths({"clip_cache": str(cc)})
        assert p2["depth_npz"] == cc / "depth_vda_f16.npz"
        assert p2["fg_matte_npz"] == cc / "fg_matte_ma2_u8.npz"

        assert tier2_prep.select_vda_config(48.0) == ("vitl", 1280)
        assert tier2_prep.select_vda_config(24.0) == ("vitl", 960)
        assert tier2_prep.select_vda_config(16.0) == ("vitb", 960)
        syn_rgb = np.full((64, 96, 3), 0.6, dtype=np.float32)
        syn_rgb[42:, :] = 0.06
        syn_d = np.full((64, 96), 0.02, dtype=np.float32)
        syn_d[42:, :] = 0.55
        seed_u8 = tier2_prep.build_auto_seed_mask(syn_rgb, syn_d, device="cpu")
        assert seed_u8.shape == (64, 96) and seed_u8.dtype == np.uint8
        assert seed_u8[50:, :].mean() > 200 and seed_u8[:20, :].mean() < 55
        # Auto Otsu depth split separates portrait foreground (0.8) from cafe background (0.2)
        portrait_d = np.full((64, 96), 0.20, dtype=np.float32)
        portrait_d[:, 28:68] = 0.80
        auto_sp = tier2_prep.estimate_auto_ridge_split(portrait_d)
        assert 0.35 <= auto_sp <= 0.65, f"Unexpected auto ridge_split: {auto_sp}"
        seed_auto = tier2_prep.build_auto_seed_mask(syn_rgb, portrait_d, ridge_split="auto", device="cpu")
        assert seed_auto[:, 34:62].mean() > 200 and seed_auto[:, :18].mean() < 55
        # SDPA attention patch is idempotent and cleanly injects memory-efficient attention fallback
        fake_vda = td / "fake_vda"
        fake_attn = fake_vda / "video_depth_anything" / "dinov2_layers" / "attention.py"
        fake_attn.parent.mkdir(parents=True)
        fake_attn.write_text("XFORMERS_AVAILABLE = False\nclass Attention:\n    pass\n")
        assert tier2_prep._patch_vda_sdpa_attention(fake_vda) is True
        assert tier2_prep._patch_vda_sdpa_attention(fake_vda) is False
        assert "scaled_dot_product_attention" in fake_attn.read_text()
        # ensure_tier2_caches reuses existing files without CUDA
        reuse_res = tier2_prep.ensure_tier2_caches(src, cc, want_depth=True, want_fg_matte=True)
        assert reuse_res["generated"] == []
        assert reuse_res["depth_npz"].endswith("depth_vda_f16.npz")
        assert reuse_res["fg_matte_npz"].endswith("fg_matte_ma2_u8.npz")

        wdir = td / "fake_work"
        (wdir / "cyclops_optics").mkdir(parents=True)
        prep_r = pod_worker.prepare_job_recipe(
            {
                "id": "j1",
                "input_name": "shot.mp4",
                "fg_matte_name": "ma2.npz",
                "seed_mask_name": "f0.png",
                "recipe": {"rack_focus": {"preset": "sh058_transmittance", "tier2": True}},
            },
            wdir,
            shared_clip_cache=cc,
        )
        assert prep_r["rack_focus"]["clip_cache"] == str(cc)
        assert prep_r["rack_focus"]["fg_matte_npz"] == str(wdir / "in" / "ma2.npz")
        assert prep_r["rack_focus"]["seed_mask"] == str(wdir / "in" / "f0.png")
        assert pod_worker._extract_tier2_request({"recipe": {"rack_focus": {"tier2": True}}})["matanyone2"] is True
        from unittest.mock import patch
        import repairs
        for tags in ({"color_space": "bt2020nc"}, {"color_transfer": "arib-std-b67"},
                     {"color_transfer": "smpte2084"}, {"color_primaries": "bt2020"}):
            with patch.object(repairs, "_probe_streams", return_value={"streams": [dict(tags, codec_type="video")]}):
                try:
                    repairs.run_repairs(src, td / "v", td / "a", [], td)
                except ValueError as exc:
                    assert "HDR" in str(exc)
                else:
                    raise AssertionError("Accepted wide-gamut input")

        batch = {"input_name": "a.mov", "recipe": {"rack_focus": {"tier2": {"ridge_split": "auto"}}}}
        assert pod_worker._extract_tier2_request(batch)["ridge_split"] == "auto"
        with patch.object(pod_worker, "WORK", td), patch.object(tier2_prep, "ensure_tier2_caches", return_value={}) as prep:
            caches, _ = pod_worker._prepare_shared_tier2_caches(
                {"jobs": [batch, batch, dict(batch, input_name="a.mp4")]})
            assert caches["a.mov"] != caches["a.mp4"] and prep.call_count == 2
            try:
                pod_worker._prepare_shared_tier2_caches({"jobs": [batch, dict(batch, seed_mask_name="alt.png")]})
            except ValueError as exc:
                assert "seed_mask" in str(exc)
            else:
                raise AssertionError("Silently combined incompatible seeds")

        np.savez(td / "provided.npz", depth_stab=syn_d[None])
        with patch.object(tier2_prep, "run_video_depth_anything", side_effect=AssertionError("unexpected VDA")), \
             patch.object(tier2_prep, "run_matanyone2") as matting:
            tier2_prep.ensure_tier2_caches(src, td / "seed-test", want_depth=False,
                                           seed_depth_npz=td / "provided.npz")
            matting.assert_called_once()

    print("SELF_TEST_OK | ProRes + DNxHR + FFV1 + QC repairs + Tier2/fg_matte + y_curve + cdl_soft_toe + OCIO + ref-match/deband + filmic + roughen B + BT.709 + audio/TC verified.")


if __name__ == "__main__":
    main()
