#!/usr/bin/env python3
"""
pod_worker.py — Zero-key RunPod worker for finish_clip.py (supports parallel jobs & Tier 2 caches)

Reads /work/job/jobs.json (presigned R2 GET/PUT URLs only — no keys on the pod).
Downloads unique inputs (plus optional presigned depth/matte/seed-mask files) once,
optionally pre-generates shared Tier 2 caches (Video-Depth-Anything + MatAnyone 2) once per
unique input before parallel workers start, verifies decode + telemetry, and PUTs finished
outputs + report.json (and optional Tier 2 caches) back to R2.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

WORK = Path("/work/job")
T0 = time.time()
OPTICAL_STAGES = ("haze", "rack_focus", "dust", "anamorphic")


def say(*a: Any) -> None:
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


def short_error(exc: BaseException) -> str:
    """Describe a failure for results.json and the log. Commands and URLs are left out: they can be presigned."""
    if isinstance(exc, subprocess.CalledProcessError):
        tool = next((Path(str(a)).name for a in exc.cmd if str(a).endswith(".py")), Path(str(exc.cmd[0])).name)
        return f"{tool} exited with code {exc.returncode}"
    return f"{type(exc).__name__}: {re.sub(r'https?://[^ ]+', '[url]', str(exc))}"[:300]


def _is_optics_firelight(fl_cfg: Dict[str, Any]) -> bool:
    return bool(
        fl_cfg.get("engine") == "optics"
        or (fl_cfg.get("preset") and not fl_cfg.get("settings") and not fl_cfg.get("settings_path"))
    )


def _extract_tier2_request(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return normalized Tier 2 config dict if a job requests Tier 2 depth/matte generation."""
    raw = job.get("tier2")
    recipe = job.get("recipe") or {}
    if not raw:
        for st in ("rack_focus", "haze", "dust", "firelight"):
            st_cfg = recipe.get(st)
            if isinstance(st_cfg, dict) and st_cfg.get("tier2"):
                raw = st_cfg.get("tier2")
                break
    if not raw:
        return None
    t2 = dict(raw) if isinstance(raw, dict) else {}
    rf_cfg = recipe.get("rack_focus") if isinstance(recipe.get("rack_focus"), dict) else {}
    want_matte_default = bool(rf_cfg)
    split = t2.get("ridge_split", rf_cfg.get("ridge_split", "auto"))
    split = "auto" if str(split).strip().lower() == "auto" else float(split)
    if split != "auto" and not 0 <= split <= 1:
        raise ValueError("Tier 2 ridge_split must be auto or a number in [0, 1]")
    return {
        "vda": bool(t2.get("vda", True)),
        "matanyone2": bool(t2.get("matanyone2", want_matte_default)),
        "vda_encoder": t2.get("vda_encoder") or rf_cfg.get("vda_encoder"),
        "vda_max_res": t2.get("vda_max_res") or rf_cfg.get("vda_max_res"),
        "ridge_split": split,
        "models_root": t2.get("models_root"),
        "auto_install": bool(t2.get("auto_install", True)),
        "seed_mask": t2.get("seed_mask") or rf_cfg.get("seed_mask"),
    }


def prepare_job_recipe(
    job: Dict[str, Any],
    work_dir: Path,
    shared_clip_cache: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build the runtime recipe dict for `finish_clip.py` with local repo, cache, and asset paths."""
    recipe = dict(job["recipe"])
    in_dir = work_dir / "in"
    optics_dir = work_dir / "cyclops_optics"
    has_optics = optics_dir.is_dir()

    depth_path = (in_dir / job["depth_name"]) if job.get("depth_name") else None
    matte_path = (in_dir / job["fg_matte_name"]) if job.get("fg_matte_name") else None
    seed_path = (in_dir / job["seed_mask_name"]) if job.get("seed_mask_name") else None

    if recipe.get("firelight"):
        fl_cfg = dict(recipe["firelight"])
        if _is_optics_firelight(fl_cfg):
            if has_optics:
                fl_cfg["repo"] = str(optics_dir)
            if shared_clip_cache is not None and not fl_cfg.get("clip_cache"):
                fl_cfg["clip_cache"] = str(shared_clip_cache)
            if depth_path is not None and not fl_cfg.get("depth_npz"):
                fl_cfg["depth_npz"] = str(depth_path)
        else:
            fl_cfg["repo"] = str(work_dir / "firelight")
        recipe["firelight"] = fl_cfg

    for opt_stage in OPTICAL_STAGES:
        if recipe.get(opt_stage):
            st_cfg = dict(recipe[opt_stage])
            if has_optics:
                st_cfg["repo"] = str(optics_dir)
            if shared_clip_cache is not None and not st_cfg.get("clip_cache"):
                st_cfg["clip_cache"] = str(shared_clip_cache)
            if depth_path is not None and not st_cfg.get("depth_npz"):
                st_cfg["depth_npz"] = str(depth_path)
            if opt_stage == "rack_focus":
                if matte_path is not None and not st_cfg.get("fg_matte_npz"):
                    st_cfg["fg_matte_npz"] = str(matte_path)
                if seed_path is not None and not st_cfg.get("seed_mask"):
                    st_cfg["seed_mask"] = str(seed_path)
            recipe[opt_stage] = st_cfg
    return recipe


def run_one_job(job: Dict[str, Any], threads: int, shared_clip_cache: Optional[Path] = None) -> Dict[str, Any]:
    jid = job["id"]
    t_job = time.time()
    say(f"=== Start {jid} ===")
    src = WORK / "in" / job["input_name"]

    recipe = prepare_job_recipe(job, WORK, shared_clip_cache=shared_clip_cache)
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


def _download_unique_assets(jobs: list[Dict[str, Any]]) -> float:
    """Download unique input videos plus optional presigned depth, matte, and seed-mask files once."""
    unique_files: Dict[str, str] = {}
    for job in jobs:
        unique_files[job["input_name"]] = job["input_url"]
        for name_k, url_k in (
            ("depth_name", "depth_url"),
            ("fg_matte_name", "fg_matte_url"),
            ("seed_mask_name", "seed_mask_url"),
        ):
            if job.get(name_k) and job.get(url_k):
                unique_files[job[name_k]] = job[url_k]

    t_dl0 = time.time()
    for name, url in unique_files.items():
        dst = WORK / "in" / name
        if not dst.exists():
            say(f"Downloading {name}...")
            curl_get(url, dst)
            say(f"Downloaded {name} ({dst.stat().st_size / 1e6:.1f} MB)")
    return round(time.time() - t_dl0, 2)


def _prepare_shared_tier2_caches(spec: Dict[str, Any]) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Run Tier 2 (Video-Depth-Anything + MatAnyone 2) once per unique input before parallel jobs."""
    per_input: Dict[str, Dict[str, Any]] = {}
    for job in spec["jobs"]:
        req = _extract_tier2_request(job)
        if not req:
            continue
        iname = job["input_name"]
        # One shared matte cannot represent two different seed or depth choices.
        seed = str(WORK / "in" / job["seed_mask_name"]) if job.get("seed_mask_name") else req["seed_mask"]
        options = {key: req[key] for key in ("vda_encoder", "vda_max_res", "ridge_split",
                                             "models_root", "auto_install")}
        options.update(seed_mask=seed, depth_name=job.get("depth_name"),
                       fg_matte_name=job.get("fg_matte_name"))
        slot = per_input.setdefault(iname, dict(options, vda=False, matanyone2=False,
                                                depth_put=None, fg_matte_put=None))
        for key, value in options.items():
            if slot[key] != value:
                raise ValueError(f"Conflicting Tier 2 {key} for {iname}. Use separate batches.")
        slot["vda"] |= req["vda"]
        slot["matanyone2"] |= req["matanyone2"]
        if job.get("depth_put") and slot["depth_put"] is None:
            slot["depth_put"] = job["depth_put"]
        if job.get("fg_matte_put") and slot["fg_matte_put"] is None:
            slot["fg_matte_put"] = job["fg_matte_put"]

    if not per_input:
        return {}, {}

    import tier2_prep

    optics_repo = (WORK / "cyclops_optics") if (WORK / "cyclops_optics").is_dir() else None
    caches: Dict[str, Path] = {}
    telemetry: Dict[str, Any] = {}
    for iname, slot in per_input.items():
        want_vda = slot["vda"] and not slot["depth_name"]
        want_ma2 = slot["matanyone2"] and not slot["fg_matte_name"]
        cache_dir = WORK / "clip_cache" / Path(iname).name
        if want_vda or want_ma2:
            say(f"Preparing Tier 2 cache for {iname} (vda={want_vda}, ma2={want_ma2})...")
            t2_res = tier2_prep.ensure_tier2_caches(
                WORK / "in" / iname,
                cache_dir,
                want_depth=want_vda,
                want_fg_matte=want_ma2,
                seed_mask=slot["seed_mask"],
                seed_depth_npz=WORK / "in" / slot["depth_name"] if slot["depth_name"] else None,
                vda_encoder=slot["vda_encoder"],
                vda_max_res=slot["vda_max_res"],
                ridge_split=slot["ridge_split"],
                models_root=slot["models_root"],
                optics_repo=optics_repo,
                auto_install=slot["auto_install"],
            )
            telemetry[iname] = t2_res
            if slot["depth_put"] and t2_res.get("depth_npz"):
                say(f"Uploading Tier 2 depth cache for {iname}...")
                curl_put(Path(t2_res["depth_npz"]), slot["depth_put"])
            if slot["fg_matte_put"] and t2_res.get("fg_matte_npz"):
                say(f"Uploading Tier 2 matte cache for {iname}...")
                curl_put(Path(t2_res["fg_matte_npz"]), slot["fg_matte_put"])
        caches[iname] = cache_dir
    return caches, telemetry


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

    # 2. Download unique source inputs and optional presigned depth/matte/seed-mask assets once
    t_dl = _download_unique_assets(spec["jobs"])

    # 3. Generate shared Tier 2 caches (Video-Depth-Anything + MatAnyone 2) once per unique input
    t_t20 = time.time()
    shared_caches, tier2_telemetry = _prepare_shared_tier2_caches(spec)
    t_t2 = round(time.time() - t_t20, 2)

    # 4. Run jobs in parallel
    t_run0 = time.time()
    results = []
    failed = []
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {
            ex.submit(run_one_job, job, threads, shared_caches.get(job["input_name"])): job["id"]
            for job in spec["jobs"]
        }
        for f in cf.as_completed(futs):
            try:
                results.append(f.result())
            except Exception as exc:
                jid, error = futs[f], short_error(exc)
                say(f"=== FAILED {jid} | {error} ===")
                results.append({"id": jid, "status": "failed", "error": error})
                failed.append(jid)
    t_run = round(time.time() - t_run0, 2)

    summary: Dict[str, Any] = {
        "round": spec["round"],
        "max_workers": max_workers,
        "threads_per_job": threads,
        "download_s": t_dl,
        "tier2_prep_s": t_t2,
        "parallel_wall_s": t_run,
        "worker_total_s": round(time.time() - T0, 2),
        "failed_jobs": sorted(failed),
        "jobs": sorted(results, key=lambda r: r["id"]),
    }
    if tier2_telemetry:
        summary["tier2"] = tier2_telemetry
    summary_path = WORK / "out" / "results.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    if spec.get("results_put"):
        curl_put(summary_path, spec["results_put"])
    if failed:
        say(f"{len(failed)} of {len(results)} JOBS FAILED: {', '.join(sorted(failed))}")
        sys.exit(1)
    say(f"ALL JOBS COMPLETE in {summary['worker_total_s']}s (tier2={t_t2}s, parallel wall={t_run}s).")


if __name__ == "__main__":
    main()
