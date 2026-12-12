#!/usr/bin/env python3
"""
pod_worker.py — Zero-key RunPod worker for finish_clip.py (supports parallel jobs)

Reads /work/job/jobs.json (presigned R2 GET/PUT URLs only — no keys on the pod).
Downloads unique inputs once, runs jobs in parallel (up to spec['max_workers']),
verifies decode + telemetry, and PUTs finished outputs + report.json back to R2.
"""

import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/work/job")
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def curl_get(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    subprocess.run([
        "curl", "-fsS", "--retry", "5", "--speed-limit", "100000", "--speed-time", "60",
        "-o", str(part), url,
    ], check=True)
    part.replace(dst)


def curl_put(src: Path, url: str) -> None:
    subprocess.run([
        "curl", "-fsS", "--retry", "5", "-T", str(src), url,
    ], check=True)


def run_one_job(job: dict, threads: int) -> dict:
    jid = job["id"]
    t_job = time.time()
    say(f"=== Start {jid} ===")
    src = WORK / "in" / job["input_name"]

    recipe = dict(job["recipe"])
    if recipe.get("firelight"):
        fl_cfg = recipe["firelight"]
        is_optics_fl = (
            fl_cfg.get("engine") == "optics"
            or (fl_cfg.get("preset") and not fl_cfg.get("settings") and not fl_cfg.get("settings_path"))
        )
        if is_optics_fl and (WORK / "cyclops_optics").is_dir():
            recipe["firelight"] = dict(fl_cfg, repo=str(WORK / "cyclops_optics"))
        else:
            recipe["firelight"] = dict(fl_cfg, repo=str(WORK / "firelight"))
    for opt_stage in ("haze", "rack_focus", "dust", "anamorphic"):
        if recipe.get(opt_stage) and (WORK / "cyclops_optics").is_dir():
            recipe[opt_stage] = dict(recipe[opt_stage], repo=str(WORK / "cyclops_optics"))
    recipe_path = WORK / f"{jid}_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2))

    out_mov = WORK / "out" / job["output_name"]
    out_mp4 = WORK / "out" / job["review_name"] if job.get("review_name") else None
    out_rep = WORK / "out" / f"{jid}_report.json"

    finish_script = WORK / "finish_clip.py"
    if not finish_script.exists():
        finish_script = Path(__file__).resolve().parent / "finish_clip.py"
    cmd = [
        sys.executable, "-u", str(finish_script),
        "--input", str(src),
        "--output", str(out_mov),
        "--recipe", str(recipe_path),
        "--report", str(out_rep),
        "--threads", str(threads),
    ]
    if out_mp4:
        cmd += ["--review-mp4", str(out_mp4)]

    subprocess.run(cmd, check=True)
    t_proc = time.time() - t_job

    t_up0 = time.time()
    if job.get("output_put"):
        curl_put(out_mov, job["output_put"])
    if out_mp4 and job.get("review_put"):
        curl_put(out_mp4, job["review_put"])
    if job.get("report_put"):
        curl_put(out_rep, job["report_put"])
    t_up = time.time() - t_up0

    rep = json.loads(out_rep.read_text())
    rep["id"] = jid
    rep["upload_s"] = round(t_up, 2)
    rep["total_job_s"] = round(t_proc + t_up, 2)
    say(f"=== Done {jid} | proc={t_proc:.1f}s | upload={t_up:.1f}s ===")
    return rep


def main() -> None:
    spec = json.loads((WORK / "jobs.json").read_text())
    max_workers = int(spec.get("max_workers", 1))
    threads = int(spec.get("threads", 4))
    say("Worker started | round:", spec["round"], "| max_workers:", max_workers, "| threads/job:", threads)

    # 1. Unpack firelight and optional cyclops_optics archives if needed
    if spec.get("firelight_tgz"):
        fl_dir = WORK / "firelight"
        if not (fl_dir / "firelight.py").exists():
            say("Downloading firelight archive...")
            fl_tgz = WORK / "firelight.tgz"
            curl_get(spec["firelight_tgz"], fl_tgz)
            fl_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(fl_tgz), "-C", str(fl_dir)], check=True)
            say("Unpacked firelight.")

    if spec.get("cyclops_optics_tgz"):
        op_dir = WORK / "cyclops_optics"
        if not (op_dir / "optics" / "__init__.py").exists():
            say("Downloading cyclops_optics archive...")
            op_tgz = WORK / "cyclops_optics.tgz"
            curl_get(spec["cyclops_optics_tgz"], op_tgz)
            op_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(op_tgz), "-C", str(op_dir)], check=True)
            say("Unpacked cyclops_optics.")

    # 2. Download unique source inputs once
    unique_inputs = {}
    for job in spec["jobs"]:
        unique_inputs[job["input_name"]] = job["input_url"]
    t_dl0 = time.time()
    for name, url in unique_inputs.items():
        dst = WORK / "in" / name
        if not dst.exists():
            say(f"Downloading {name}...")
            curl_get(url, dst)
            say(f"Downloaded {name} ({dst.stat().st_size / 1e6:.1f} MB)")
    t_dl = round(time.time() - t_dl0, 2)

    # 3. Run jobs in parallel
    t_run0 = time.time()
    results = []
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(run_one_job, job, threads) for job in spec["jobs"]]
        for f in cf.as_completed(futs):
            results.append(f.result())
    t_run = round(time.time() - t_run0, 2)

    summary = {
        "round": spec["round"],
        "max_workers": max_workers,
        "threads_per_job": threads,
        "download_s": t_dl,
        "parallel_wall_s": t_run,
        "worker_total_s": round(time.time() - T0, 2),
        "jobs": sorted(results, key=lambda r: r["id"]),
    }
    summary_path = WORK / "out" / "results.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    if spec.get("results_put"):
        curl_put(summary_path, spec["results_put"])
    say(f"ALL JOBS COMPLETE in {summary['worker_total_s']}s (parallel wall={t_run}s).")


if __name__ == "__main__":
    main()
