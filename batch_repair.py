#!/usr/bin/env python3
"""
Ultra-low-RAM streaming 16-bit AI-video batch repair pipeline (< 700 MB peak RAM,
designed for 8 GB Apple Silicon Macs + thermal-friendly overnight runs):
  - Pass 1: Streams 1 frame at a time -> gamma-lifted 640x368 RAFT-Large flow on MPS
            -> stores compact 480x270 float16 flows (~250 MB for 241f) + hard scene-cut flags
            -> moves RAFT back to CPU & flushes MPS cache
  - Pass 2: Streams 16-bit YUV444 (yuv444p16le) through a 13-frame sliding ring buffer (~161 MB)
            -> exact period-4 comb-nulling weights ([0.5, 1, ..., 1, 0.5]) for 9f luma / 13f chroma
            -> face/fire-safe forward-backward + photometric occlusion gating
            -> shadow-toe spatial chroma deblocking (Y < 0.22)
            -> pipes each fused frame directly to FFmpeg 16-bit deband (NO grain) -> 10-bit ProRes 422 HQ
  - Thermal pacing: configurable cooldown pause between clips (--cooldown 30)
  - Atomic writes (.tmp.mov -> verified .mov), resume-safe, per-clip metrics CSV + log
"""

from pathlib import Path
from mov_range import mark_limited
import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def probe_video(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path
    ])
    info = json.loads(out)
    v = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    w, h = int(v["width"]), int(v["height"])
    fps_str = v["r_frame_rate"]
    num, den = map(int, fps_str.split("/"))
    fps_val = num / den
    nb = int(v.get("nb_frames") or 0)
    if nb == 0:
        dur = float(v.get("duration") or info["format"].get("duration") or 0)
        nb = int(round(dur * fps_val))
    return w, h, fps_str, fps_val, nb


def phase_components(samples):
    """Fit the coherent four-frame component in 8-bit full-range luma.

    Median signed changes reject local motion. A constant drift cancels
    over four changes. Absolute differences would erase a sinusoidal pulse.
    """
    changes = np.array([np.median(np.subtract(b, a, dtype=np.float32))
                        for a, b in zip(samples, samples[1:])])
    cycles = changes[:len(changes) // 4 * 4].reshape(-1, 4)
    u = (cycles[:, 0] - cycles[:, 2]) / 2
    v = (cycles[:, 1] - cycles[:, 3]) / 2
    return np.column_stack((-(u + v) / 2, (u - v) / 2))


def compute_pulse_from_sub(sub_list, fps_val):
    """Amplitude at fps/4, in luma codes. This is not a flash safety test."""
    if len(sub_list) < 9:
        return 0.0
    return float(np.linalg.norm(np.median(phase_components(sub_list), axis=0)))


def coherent_offsets(samples, cuts):
    """Opt-in correction of small, persistent whole-shot oscillations only."""
    if len(samples) < 17 or np.any(cuts):
        return None
    cycles = phase_components(samples)
    phase = np.median(cycles, axis=0)
    amplitude = np.linalg.norm(phase)
    if not 1.5 <= amplitude <= 6:
        return None
    if np.max(np.linalg.norm(cycles - phase, axis=1)) > 0.3 * amplitude:
        return None
    # Check spatial agreement, including corners, to avoid following a face.
    h, w = samples[0].shape
    for y in (0, h // 2):
        for x in (0, w // 2):
            local = [a[y:y+h//2, x:x+w//2] for a in samples]
            if np.linalg.norm(np.median(phase_components(local), axis=0) - phase) > 0.35 * amplitude:
                return None
    return np.resize(np.r_[phase, -phase], len(samples))


def encoded_samples(path, w, h, expected):
    """Compare the actual encoded picture in the same gray range as pass one."""
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
           "-vf", "format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    frames = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while True:
            buf = proc.stdout.read(w * h)
            if not buf:
                break
            frames.append(np.frombuffer(buf, np.uint8).reshape(h, w)[::8, ::8].copy())
    if proc.returncode or len(frames) != expected:
        raise RuntimeError("Incomplete decode of repaired video")
    return frames


def make_raft_input_from_gray(y_u8, raft_w=640, raft_h=360):
    """Gamma-lift dark shadows from 8-bit Y (H, W) -> (1, 3, raft_h_pad, raft_w) in [-1, 1]."""
    pad_h = (8 - (raft_h % 8)) % 8
    pad_w = (8 - (raft_w % 8)) % 8
    yf = torch.from_numpy(y_u8.astype(np.float32) / 255.0)[None, None]
    y = ((yf - 0.0625) / 0.858).clamp(0.0, 1.0)
    y_lift = (y * 2.5).clamp(0.0, 1.0).pow(1.0 / 2.2)
    y_small = F.interpolate(y_lift, size=(raft_h, raft_w), mode="area")
    if pad_h or pad_w:
        y_small = F.pad(y_small, (0, pad_w, 0, pad_h), mode="replicate")
    return y_small.repeat(1, 3, 1, 1) * 2.0 - 1.0


@torch.no_grad()
def pass1_stream_flows(model, in_path, w, h, max_frames, device):
    """
    Stream 1 gray frame at a time from FFmpeg, run RAFT-Large at 640x360 (padded 640x368),
    store compact quarter-res (h//4, w//4) float16 flows in full-res pixel units.
    Peak RAM: ~250-370 MB even on 361-frame clips.
    """
    raft_w, raft_h = 640, 360
    store_w, store_h = w // 4, h // 4  # 480x270 for 1080p
    scale_x = w / float(raft_w)
    scale_y = h / float(raft_h)

    vf = f"select='lt(n,{max_frames})',format=gray" if max_frames else "format=gray"
    cmd = [
        "ffmpeg", "-v", "error", "-xerror", "-i", in_path,
        "-vf", vf, "-fps_mode", "vfr",
        "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frame_bytes = w * h

    model.to(device).eval()

    fwd_list = []
    bwd_list = []
    cut_list = []
    sub_before = []

    prev_lifted = None
    prev_mean = None
    t0 = time.time()
    n_read = 0

    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        y_u8 = np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
        sub_before.append(y_u8[::8, ::8].astype(np.float32))
        cur_mean = float(y_u8[::8, ::8].mean()) / 255.0
        cur_lifted = make_raft_input_from_gray(y_u8, raft_w, raft_h)

        if prev_lifted is not None:
            mad = float((cur_lifted - prev_lifted).abs().mean())
            if abs(cur_mean - prev_mean) > 0.08 or mad > 0.45:
                cut_list.append(True)
                fwd_list.append(torch.zeros((2, store_h, store_w), dtype=torch.float16))
                bwd_list.append(torch.zeros((2, store_h, store_w), dtype=torch.float16))
            else:
                cut_list.append(False)
                img1 = prev_lifted.to(device)
                img2 = cur_lifted.to(device)
                pair_a = torch.cat([img1, img2], dim=0)
                pair_b = torch.cat([img2, img1], dim=0)
                flow = model(pair_a, pair_b)[-1][:, :, :raft_h, :raft_w]
                # Convert to full-res pixel units & store at quarter-res float16
                flow[:, 0] *= scale_x
                flow[:, 1] *= scale_y
                flow_q = F.interpolate(flow, size=(store_h, store_w), mode="bilinear", align_corners=True)
                flow_q = flow_q.cpu().to(torch.float16)
                fwd_list.append(flow_q[0])
                bwd_list.append(flow_q[1])
                del img1, img2, pair_a, pair_b, flow, flow_q

            if len(fwd_list) % 40 == 0:
                print(f"    RAFT: {len(fwd_list)} pairs ({time.time()-t0:.1f}s)", flush=True)

        prev_lifted = cur_lifted
        prev_mean = cur_mean
        n_read += 1

    proc.stdout.close()
    if proc.wait():
        raise RuntimeError("Incomplete source decode during flow analysis")

    # Move RAFT off MPS to free GPU/unified memory before Pass 2
    model.to("cpu")
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"    RAFT done: {len(fwd_list)} pairs in {time.time()-t0:.1f}s", flush=True)
    fwd = torch.stack(fwd_list, dim=0) if fwd_list else torch.empty((0, 2, store_h, store_w), dtype=torch.float16)
    bwd = torch.stack(bwd_list, dim=0) if bwd_list else torch.empty((0, 2, store_h, store_w), dtype=torch.float16)
    is_cut = np.array(cut_list, dtype=bool)
    return n_read, fwd, bwd, is_cut, sub_before


def warp_tensor(img, flow, mode="bilinear"):
    _, _, H, W = img.shape
    device = img.device
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    gx = (xs[None] + flow[:, 0]) / (W - 1) * 2.0 - 1.0
    gy = (ys[None] + flow[:, 1]) / (H - 1) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(img, grid, mode=mode, padding_mode="border", align_corners=True)


def compose_flow_quarter(f_ab, f_bc):
    # Flows are stored at (H/4, W/4) with values in full-res (H, W) pixels -> multiply by 0.25 when warping
    warped_bc = warp_tensor(f_bc, f_ab * 0.25, mode="bilinear")
    return f_ab + warped_bc


def box_blur(x, radius):
    k = 2 * radius + 1
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(x, kernel_size=k, stride=1)


@torch.no_grad()
def pass2_stream_fuse_and_encode(
    in_path, out_mov, w, h, fps_str, N, fwd_flows, bwd_flows, is_cut, device,
    max_frames=None, luma_radius=4, chroma_radius=6,
    deband_luma=0.006, deband_chroma=0.016, deband_range=20, offsets=None
):
    """
    Streaming 13-frame sliding ring buffer:
      - Reads 16-bit yuv444p16le frame-by-frame from FFmpeg decoder
      - Fuses frame t using [t-6..t+6] on MPS (~161 MB ring buffer)
      - Writes fused frame t directly to FFmpeg 16-bit deband -> 10-bit ProRes 422 HQ encoder
    """
    max_r = max(luma_radius, chroma_radius)
    tmp_mov = out_mov + ".tmp.mov"

    vf_in = f"select='lt(n,{max_frames})',format=yuv444p16le" if max_frames else "format=yuv444p16le"
    dec_cmd = [
        "ffmpeg", "-v", "error", "-xerror", "-i", in_path,
        "-vf", vf_in, "-fps_mode", "vfr",
        "-f", "rawvideo", "-pix_fmt", "yuv444p16le", "-"
    ]
    vf_out = (
        f"deband=1thr={deband_luma}:2thr={deband_chroma}:3thr={deband_chroma}:"
        f"range={deband_range}:direction=6.283185:blur=1:coupling=0,"
        "format=yuv422p10le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    )
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv444p16le",
        "-s", f"{w}x{h}", "-r", fps_str, "-i", "-",
        "-vf", vf_out,
        "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
        "-pix_fmt", "yuv422p10le",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+write_colr", tmp_mov
    ]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    frame_bytes = 3 * h * w * 2

    ring = {}  # frame_idx -> np.uint16 (3, H, W)
    next_read = 0

    def ensure_loaded(target_max):
        nonlocal next_read
        while next_read <= target_max and next_read < N:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            ring[next_read] = np.frombuffer(buf, dtype=np.uint16).reshape(3, h, w).copy()
            if offsets is not None:
                # Limited-range Y16 spans 219 * 256 codes. Preserve headroom.
                shift = round(float(offsets[next_read]) * 219 * 256 / 255)
                y = ring[next_read][0]
                y[:] = np.clip(y.astype(np.int32) - shift, 0, 65535)
            next_read += 1

    def comb_weight(step, radius):
        return 0.5 if abs(step) == radius else 1.0

    t0 = time.time()
    try:
        for t in range(N):
            ensure_loaded(min(N - 1, t + max_r))
            cur_yuv = torch.from_numpy(ring[t].astype(np.float32) / 65535.0)[None].to(device)
            cur_y = cur_yuv[:, 0:1]
            cur_y_blur = box_blur(cur_y, 2)

            y_num = cur_y.clone()
            y_den = torch.ones_like(cur_y)
            uv_num = cur_yuv[:, 1:3].clone()
            uv_den = torch.ones_like(cur_y)

            shadow_mask = ((0.24 - cur_y) / 0.12).clamp(0.0, 1.0)

            for direction in (+1, -1):
                acc_fwd = None
                acc_bwd = None
                for step in range(1, max_r + 1):
                    s = t + direction * step
                    if s < 0 or s >= N or s not in ring:
                        break
                    edge_idx = (s - 1) if direction == +1 else s
                    if is_cut[edge_idx]:
                        break

                    if direction == +1:
                        step_f = fwd_flows[s - 1:s].to(device, dtype=torch.float32)
                        step_b = bwd_flows[s - 1:s].to(device, dtype=torch.float32)
                    else:
                        step_f = bwd_flows[s:s + 1].to(device, dtype=torch.float32)
                        step_b = fwd_flows[s:s + 1].to(device, dtype=torch.float32)

                    if acc_fwd is None:
                        acc_fwd = step_f
                        acc_bwd = step_b
                    else:
                        acc_fwd = compose_flow_quarter(acc_fwd, step_f)
                        acc_bwd = compose_flow_quarter(step_b, acc_bwd)

                    bwd_at_fwd = warp_tensor(acc_bwd, acc_fwd * 0.25, mode="bilinear")
                    fb_err_q = torch.linalg.norm(acc_fwd + bwd_at_fwd, dim=1, keepdim=True)

                    flow_full = F.interpolate(acc_fwd, size=(h, w), mode="bilinear", align_corners=True)
                    fb_err = F.interpolate(fb_err_q, size=(h, w), mode="bilinear", align_corners=True)

                    nb_yuv = torch.from_numpy(ring[s].astype(np.float32) / 65535.0)[None].to(device)
                    nb_y_w = warp_tensor(nb_yuv[:, 0:1], flow_full, mode="bicubic").clamp(0.0, 1.0)
                    nb_uv_w = warp_tensor(nb_yuv[:, 1:3], flow_full, mode="bilinear").clamp(0.0, 1.0)

                    nb_y_blur = box_blur(nb_y_w, 2)
                    photo_err = (nb_y_blur - cur_y_blur).abs()

                    fb_sigma = 0.9 + 0.5 * shadow_mask
                    photo_sigma = 0.014 + 0.012 * shadow_mask
                    pix_sigma = 0.028 + 0.018 * shadow_mask

                    w_fb = torch.exp(-((fb_err / fb_sigma) ** 2))
                    w_photo = torch.exp(-((photo_err / photo_sigma) ** 2))
                    w_pix = torch.exp(-(((nb_y_w - cur_y).abs() / pix_sigma) ** 2))
                    w_conf = w_fb * w_photo * w_pix

                    if step <= luma_radius:
                        wy = comb_weight(step, luma_radius) * w_conf
                        y_num += wy * nb_y_w
                        y_den += wy
                    elif step <= chroma_radius:
                        wy = comb_weight(step, chroma_radius) * shadow_mask * 0.70 * w_conf
                        y_num += wy * nb_y_w
                        y_den += wy

                    if step <= chroma_radius:
                        wuv = comb_weight(step, chroma_radius) * w_fb * w_photo
                        uv_num += wuv * nb_uv_w
                        uv_den += wuv

            res_y = (y_num / y_den).clamp(0.0, 1.0)
            res_uv = (uv_num / uv_den).clamp(0.0, 1.0)

            uv_smooth = box_blur(box_blur(res_uv, 4), 4)
            chroma_blend = shadow_mask * 0.65
            res_uv = res_uv * (1.0 - chroma_blend) + uv_smooth * chroma_blend

            res_yuv = torch.cat([res_y, res_uv], dim=1)[0].cpu().numpy()
            out_frame = np.clip(np.round(res_yuv * 65535.0), 0, 65535).astype(np.uint16)
            enc.stdin.write(out_frame.tobytes())

            # Evict old frame from ring buffer immediately
            old_idx = t - max_r
            if old_idx in ring:
                del ring[old_idx]

            if (t + 1) % 40 == 0 or t == N - 1:
                print(f"    Fusion+Encode: {t+1}/{N} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        dec.stdout.close()
        decode_status = dec.wait()
        enc.stdin.close()
        ret = enc.wait()

    if ret != 0 or decode_status != 0:
        if os.path.exists(tmp_mov):
            os.remove(tmp_mov)
        raise RuntimeError(f"FFmpeg repair failed (decode={decode_status}, encode={ret})")

    _, _, _, _, nb_out = probe_video(tmp_mov)
    if nb_out != N:
        os.remove(tmp_mov)
        raise RuntimeError(f"Frame count mismatch: expected {N}, got {nb_out}")
    try:
        mark_limited(Path(tmp_mov))
        samples = encoded_samples(tmp_mov, w, h, N)
        os.replace(tmp_mov, out_mov)
    finally:
        Path(tmp_mov).unlink(missing_ok=True)
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--cooldown", type=int, default=30, help="Seconds to cool down between clips")
    ap.add_argument("--deband-luma", type=float, default=0.006)
    ap.add_argument("--deband-chroma", type=float, default=0.016)
    ap.add_argument("--deband-range", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    exts = (".mp4", ".mov", ".mxf", ".mkv")
    files = sorted([
        f for f in os.listdir(args.in_dir)
        if not f.startswith("._") and f.lower().endswith(exts)
    ])
    if args.max_clips > 0:
        files = files[: args.max_clips]

    print(
        f"=== Low-RAM Streaming Batch Repair | {len(files)} clips | device={device} | "
        f"grain=0 | cooldown={args.cooldown}s | ProRes 422 HQ 10-bit ===",
        flush=True,
    )
    print(f"IN : {args.in_dir}", flush=True)
    print(f"OUT: {args.out_dir}", flush=True)

    # Load RAFT weights once on CPU; moved to MPS only during Pass 1
    model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).eval()

    csv_path = os.path.join(args.out_dir, "repair_summary.csv")
    write_header = not os.path.exists(csv_path)
    csv_f = open(csv_path, "a", newline="")
    writer = csv.writer(csv_f)
    if write_header:
        writer.writerow([
            "filename", "status", "frames", "fps", "cuts_detected",
            "pulse_before", "pulse_after", "pulse_reduction_pct",
            "elapsed_s", "out_mb", "output_file"
        ])
        csv_f.flush()

    t_batch = time.time()
    ok_count = skip_count = err_count = 0

    for idx, fname in enumerate(files, 1):
        in_path = os.path.join(args.in_dir, fname)
        stem = os.path.splitext(fname)[0]
        out_name = f"{stem}_REPAIRED.mov"
        out_path = os.path.join(args.out_dir, out_name)

        t_clip = time.time()
        try:
            w, h, fps_str, fps_val, nb_src = probe_video(in_path)
            target_n = min(nb_src, args.max_frames) if args.max_frames > 0 else nb_src

            if os.path.exists(out_path):
                try:
                    _, _, _, _, nb_ex = probe_video(out_path)
                    if nb_ex == target_n:
                        print(f"[{idx:02d}/{len(files):02d}] SKIP (already done): {out_name}", flush=True)
                        skip_count += 1
                        continue
                except Exception:
                    pass

            print(f"\n[{idx:02d}/{len(files):02d}] {fname} ({w}x{h} {fps_str}fps, {target_n}f)", flush=True)
            N, fwd, bwd, is_cut, sub_before = pass1_stream_flows(
                model, in_path, w, h, args.max_frames if args.max_frames > 0 else None, device
            )
            n_cuts = int(is_cut.sum())
            if n_cuts > 0:
                print(f"    Detected {n_cuts} hard scene cut(s)", flush=True)

            pulse_before = compute_pulse_from_sub(sub_before, fps_val)
            del sub_before

            sub_after = pass2_stream_fuse_and_encode(
                in_path, out_path, w, h, fps_str, N, fwd, bwd, is_cut, device,
                max_frames=args.max_frames if args.max_frames > 0 else None,
                deband_luma=args.deband_luma,
                deband_chroma=args.deband_chroma,
                deband_range=args.deband_range,
            )
            pulse_after = compute_pulse_from_sub(sub_after, fps_val)
            red_pct = (1.0 - pulse_after / pulse_before) * 100.0 if pulse_before else None
            reduction = f"{red_pct:+.1f}%" if red_pct is not None else "n/a"

            elapsed = time.time() - t_clip
            out_mb = os.path.getsize(out_path) / (1024 * 1024)
            print(
                f"    DONE in {elapsed:.1f}s | pulse: {pulse_before:.2f} -> {pulse_after:.2f} ({reduction}) | {out_mb:.1f} MB -> {out_name}",
                flush=True,
            )
            writer.writerow([
                fname, "OK", N, fps_str, n_cuts,
                round(pulse_before, 3), round(pulse_after, 3), round(red_pct, 1) if red_pct is not None else "",
                round(elapsed, 1), round(out_mb, 1), out_name
            ])
            csv_f.flush()
            ok_count += 1

            del fwd, bwd, is_cut, sub_after
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

            # Thermal cool-down pause between clips so Mac SoC & external SSD stay cool
            if args.cooldown > 0 and idx < len(files):
                print(f"    Cooling down {args.cooldown}s...", flush=True)
                time.sleep(args.cooldown)

        except Exception as e:
            elapsed = time.time() - t_clip
            print(f"    ERROR on {fname}: {e}", flush=True)
            traceback.print_exc()
            writer.writerow([fname, f"ERROR: {e}", 0, "", 0, 0, 0, 0, round(elapsed, 1), 0, ""])
            csv_f.flush()
            err_count += 1

    csv_f.close()
    total_min = (time.time() - t_batch) / 60.0
    print(f"\n=== BATCH COMPLETE in {total_min:.1f} min | OK={ok_count} SKIP={skip_count} ERR={err_count} ===", flush=True)


if __name__ == "__main__":
    main()
