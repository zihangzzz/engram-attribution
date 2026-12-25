"""
Cloud RTX PRO 6000 (96GB) multi-stage Engram ablation runner (Hardened v2 — post cross-audit).

P0 Hardening & Scientific Invariants (enforced on EVERY run):
  1. NO SILENT APPROXIMATE RESUME:
     Because dataloader checkpoint resume skips to the next row-group and drops the 1000-doc
     best-fit buffer (~0.56% token overlap with uninterrupted stream), this runner NEVER passes
     --resume-from-step. Any unverified partial checkpoint dir is quarantined to
     `_quarantined/<tag>_<timestamp>/` and the job is run cleanly from step 0 with --save-every=-1.
  2. PRESERVE ALL FINAL MODEL WEIGHTS:
     Never deletes any final `model_<final_step>.pt` or `meta_<final_step>.json` for any seed.
     Deletes ONLY `optim_*.pt` strictly inside the verified completed job's own `ckpt_dir`.
     Halts cleanly if free disk drops below 6.0 GiB rather than pruning any model weights.
  3. STRICT COMPLETION VERIFICATION STAMP (`.verified.json`):
     Never skips a job on mere file existence. Verifies exact depth, seed, mode, conv, kernel_size,
     expected num_iterations & total_tokens, meta.step == expected_iters, resume_from_step == -1,
     meta.dataloader_state_dict.epoch == 1, 400 exact + 400 paraphrase items (IDs 0..399),
     Gate 1 SHA-256 invariance, AND fixed cloned-batch LogitLens probe (`logit_lens_cloned_batches=True`).
     If training artifacts pass all checks and ONLY the probe predates the `.clone()` fix,
     re-runs ONLY `probe_logit_lens.py` without retraining.
  4. STRICT 1-EPOCH SHARD GUARD:
     Verifies train shard count >= preset minimum and `shard_06542.parquet` is strictly last.
  5. P1 STAGE 1b SUPPORT:
     Adds same-machine cloud `d4@16.0` `A2_frozen_random_conv` (s42-46) and
     `B2_frozen_random_noconv` (s42-46) to make cloud d4@16.0 completely self-contained.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


CLOUD_PRESETS = {
    4:  dict(device_bs=32, total_bs=65536,  layers="1,2", n_embed=128, n_head=4, eval_every=250, min_train_shards=5,  expected_iters=2112, expected_tokens=138412032),
    6:  dict(device_bs=32, total_bs=65536,  layers="1,3", n_embed=192, n_head=6, eval_every=500, min_train_shards=9,  expected_iters=4248, expected_tokens=278396928),
    8:  dict(device_bs=64, total_bs=131072, layers="1,4", n_embed=256, n_head=8, eval_every=500, min_train_shards=15, expected_iters=3840, expected_tokens=503316480),
    12: dict(device_bs=32, total_bs=524288, layers="2,6", n_embed=384, n_head=8, eval_every=500, min_train_shards=38, expected_iters=2520, expected_tokens=1321205760),
}

ARM_DEFS = {
    "A0_baseline":              ("none",          False, 4),
    "A1_constant_conv":         ("constant",      False, 4),
    "A2_frozen_random_conv":    ("frozen_random", False, 4),
    "A3_learned_conv":          ("learned",       False, 4),
    "B1_constant_noconv":       ("constant",      True,  4),
    "B2_frozen_random_noconv":  ("frozen_random", True,  4),
    "B3_learned_noconv":        ("learned",       True,  4),
    "C1_constant_conv_k1":      ("constant",      False, 1),
    "C2_frozen_random_conv_k1": ("frozen_random", False, 1),
    "C3_learned_conv_k1":       ("learned",       False, 1),
}


def build_stage_queue(stages: list[str]) -> list[dict]:
    """Build deterministic seed-major queue of jobs for requested stages (1, 1b, 2, 3, 4)."""
    jobs: list[dict] = []

    if "1" in stages:
        for seed in (42, 43, 44, 45, 46):
            for arm in ("A0_baseline", "A3_learned_conv", "B3_learned_noconv", "C3_learned_conv_k1"):
                is_base = (arm == "A0_baseline")
                jobs.append(dict(
                    stage="1_d4_cloud_r16p0",
                    depth=4,
                    table_ratio=16.0,
                    arm=arm,
                    seed=seed,
                    res_subdir="d4_cloud" if is_base else "d4_cloud_r16p0",
                    tag=f"d4cloud_{arm}_s{seed}" if is_base else f"d4cloud_r16p0_{arm}_s{seed}",
                ))

    if "1b" in stages:
        # P1 Cross-audit addition: same-machine cloud d4@16.0 A2 (s42-46) then B2 (s42-46)
        for arm in ("A2_frozen_random_conv", "B2_frozen_random_noconv"):
            for seed in (42, 43, 44, 45, 46):
                jobs.append(dict(
                    stage="1b_d4_cloud_a2b2",
                    depth=4,
                    table_ratio=16.0,
                    arm=arm,
                    seed=seed,
                    res_subdir="d4_cloud_r16p0",
                    tag=f"d4cloud_r16p0_{arm}_s{seed}",
                ))

    if "2" in stages:
        for seed in (42, 43, 44):
            jobs.append(dict(stage="2_d6", depth=6, table_ratio=0.35, arm="A0_baseline", seed=seed,
                             res_subdir="d6", tag=f"d6_A0_baseline_s{seed}"))
            for arm in ("A2_frozen_random_conv", "A3_learned_conv"):
                jobs.append(dict(stage="2_d6", depth=6, table_ratio=0.35, arm=arm, seed=seed,
                                 res_subdir="d6", tag=f"d6_{arm}_s{seed}"))
            for arm in ("A1_constant_conv", "A2_frozen_random_conv", "A3_learned_conv", "B3_learned_noconv", "C3_learned_conv_k1"):
                jobs.append(dict(stage="2_d6", depth=6, table_ratio=8.0, arm=arm, seed=seed,
                                 res_subdir="d6_r8p0", tag=f"d6_r8p0_{arm}_s{seed}"))

    if "3" in stages:
        for seed in (42, 43, 44):
            jobs.append(dict(stage="3_d8", depth=8, table_ratio=0.35, arm="A0_baseline", seed=seed,
                             res_subdir="d8", tag=f"d8_A0_baseline_s{seed}"))
            for arm in ("A2_frozen_random_conv", "A3_learned_conv"):
                jobs.append(dict(stage="3_d8", depth=8, table_ratio=0.35, arm=arm, seed=seed,
                                 res_subdir="d8", tag=f"d8_{arm}_s{seed}"))
            for arm in ("A1_constant_conv", "A2_frozen_random_conv", "A3_learned_conv", "B3_learned_noconv", "C3_learned_conv_k1"):
                jobs.append(dict(stage="3_d8", depth=8, table_ratio=4.0, arm=arm, seed=seed,
                                 res_subdir="d8_r4p0", tag=f"d8_r4p0_{arm}_s{seed}"))

    if "4" in stages:
        for seed in (42,):
            jobs.append(dict(stage="4_d12", depth=12, table_ratio=2.0, arm="A0_baseline", seed=seed,
                             res_subdir="d12", tag=f"d12_A0_baseline_s{seed}"))
            for arm in ("A2_frozen_random_conv", "A3_learned_conv"):
                jobs.append(dict(stage="4_d12", depth=12, table_ratio=2.0, arm=arm, seed=seed,
                                 res_subdir="d12_r2p0", tag=f"d12_r2p0_{arm}_s{seed}"))

    return jobs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_train_shards(base_dir: Path) -> int:
    data_dir = base_dir / "base_data_climbmix"
    if not data_dir.exists():
        return 0
    parquets = sorted(f for f in os.listdir(data_dir) if f.endswith(".parquet") and not f.endswith(".tmp"))
    assert len(parquets) >= 2 and parquets[-1] == "shard_06542.parquet", (
        f"Validation shard_06542.parquet must be the last parquet file! Got last={parquets[-1] if parquets else None}"
    )
    return len(parquets) - 1


def verify_training_artifacts(job: dict, summary_path: Path, facts_items_path: Path, ckpt_dir: Path) -> tuple[bool, str, dict]:
    """
    Strictly verify training completion, metadata, Gate 1 SHA-256, epoch==1, zero resume,
    400x2 fact items, and final model checkpoint integrity.
    Returns (ok, reason, details_dict).
    """
    depth = job["depth"]
    preset = CLOUD_PRESETS[depth]
    mode, no_conv, kernel_size = ARM_DEFS[job["arm"]]
    exp_iters = preset["expected_iters"]
    exp_tokens = preset["expected_tokens"]

    if not summary_path.exists():
        return False, "missing summary JSON", {}
    if not facts_items_path.exists():
        return False, "missing facts_items JSON", {}

    final_model = ckpt_dir / f"model_{exp_iters:06d}.pt"
    final_meta = ckpt_dir / f"meta_{exp_iters:06d}.json"
    if not final_model.exists() or not final_meta.exists():
        return False, f"missing final model/meta at step {exp_iters}", {}

    try:
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        items = json.loads(facts_items_path.read_text(encoding="utf-8"))
        meta = json.loads(final_meta.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"corrupt JSON: {e}", {}

    if s.get("model_tag") != job["tag"]:
        return False, f"model_tag mismatch ({s.get('model_tag')} != {job['tag']})", {}
    if s.get("depth") != depth or s.get("seed") != job["seed"]:
        return False, f"depth/seed mismatch in summary ({s.get('depth')}, {s.get('seed')})", {}
    if s.get("engram_mode") != mode or bool(s.get("engram_use_conv")) != (not no_conv):
        return False, f"mode/conv mismatch in summary ({s.get('engram_mode')}, {s.get('engram_use_conv')})", {}
    if s.get("num_iterations") != exp_iters or s.get("total_tokens") != exp_tokens:
        return False, f"iters/tokens mismatch ({s.get('num_iterations')}, {s.get('total_tokens')})", {}
    if meta.get("step") != exp_iters:
        return False, f"meta step {meta.get('step')} != {exp_iters}", {}
    uc = meta.get("user_config", {})
    if int(uc.get("resume_from_step", -1)) != -1:
        return False, f"DISALLOWED RESUME detected (resume_from_step={uc.get('resume_from_step')})", {}
    if int(uc.get("total_batch_size", -1)) != preset["total_bs"] or int(uc.get("device_batch_size", -1)) != preset["device_bs"]:
        return False, f"batch mismatch (dev={uc.get('device_batch_size')}, tot={uc.get('total_batch_size')})", {}
    if mode != "none":
        if uc.get("engram_layers") != preset["layers"]:
            return False, f"engram_layers mismatch ({uc.get('engram_layers')} != {preset['layers']})", {}
        if abs(float(uc.get("engram_table_ratio", -1.0)) - float(job["table_ratio"])) > 1e-6:
            return False, f"engram_table_ratio mismatch ({uc.get('engram_table_ratio')} != {job['table_ratio']})", {}
        if int(uc.get("engram_n_embed_per_ngram", -1)) != preset["n_embed"] or int(uc.get("engram_n_head_per_ngram", -1)) != preset["n_head"]:
            return False, f"engram embed/head mismatch ({uc.get('engram_n_embed_per_ngram')}/{uc.get('engram_n_head_per_ngram')})", {}
        if int(uc.get("engram_kernel_size", 4)) != kernel_size:
            return False, f"kernel_size mismatch ({uc.get('engram_kernel_size')} != {kernel_size})", {}
    dl = meta.get("dataloader_state_dict", {})
    if int(dl.get("epoch", -1)) != 1:
        return False, f"STRICT 1-EPOCH VIOLATION in meta (epoch={dl.get('epoch')})", {}

    # Gate 1 SHA-256 invariant
    if mode in ("constant", "frozen_random"):
        if not s.get("engram_sha256_init") or s["engram_sha256_init"] != s["engram_sha256_final"]:
            return False, "GATE 1 SHA-256 MISMATCH on frozen arm", {}
    elif mode == "learned":
        if s["engram_sha256_init"]["combined"] == s["engram_sha256_final"]["combined"]:
            return False, "GATE 1 FAILURE: learned table unchanged", {}

    # Exact 400 x 2 fact items
    for kind in ("exact", "paraphrase"):
        recs = items.get(kind, [])
        if len(recs) != 400:
            return False, f"facts_items[{kind}] len={len(recs)} != 400", {}
        if {int(r["fact_id"]) for r in recs} != set(range(400)):
            return False, f"facts_items[{kind}] missing fact_ids", {}

    return True, "ok", {
        "final_step": exp_iters,
        "final_val_bpb": s["final_val_bpb"],
        "pq_idx": dl.get("pq_idx"),
        "rg_idx": dl.get("rg_idx"),
        "epoch": dl.get("epoch"),
        "final_model_path": str(final_model),
        "final_meta_path": str(final_meta),
    }


def verify_probe_artifact(job: dict, probe_path: Path) -> tuple[bool, str]:
    preset = CLOUD_PRESETS[job["depth"]]
    if not probe_path.exists():
        return False, "missing probe JSON"
    try:
        p = json.loads(probe_path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"corrupt probe JSON: {e}"
    if p.get("model_tag") != job["tag"] or p.get("step") != preset["expected_iters"]:
        return False, f"probe tag/step mismatch ({p.get('model_tag')}, {p.get('step')})"
    if not p.get("logit_lens_cloned_batches", False):
        return False, "stale un-cloned LogitLens probe (needs re-probe)"
    return True, "ok"


def write_verified_stamp(job: dict, summary_path: Path, facts_items_path: Path, probe_path: Path, ckpt_dir: Path, details: dict):
    stamp_path = summary_path.with_suffix(".verified.json")
    final_model = Path(details["final_model_path"])
    final_meta = Path(details["final_meta_path"])
    stamp = {
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": job["stage"],
        "tag": job["tag"],
        "depth": job["depth"],
        "table_ratio": job["table_ratio"],
        "arm": job["arm"],
        "seed": job["seed"],
        "final_step": details["final_step"],
        "final_val_bpb": details["final_val_bpb"],
        "epoch": details["epoch"],
        "pq_idx": details["pq_idx"],
        "rg_idx": details["rg_idx"],
        "sha256": {
            "summary": sha256_file(summary_path),
            "facts_items": sha256_file(facts_items_path),
            "probe": sha256_file(probe_path),
            "final_meta": sha256_file(final_meta),
            "final_model": sha256_file(final_model),
        },
        "final_model_bytes": final_model.stat().st_size,
    }
    tmp = stamp_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    os.replace(tmp, stamp_path)


def verify_existing_stamp(stamp_path: Path, job: dict, summary_path: Path, facts_items_path: Path, probe_path: Path, details: dict) -> tuple[bool, str]:
    """Re-verify archived SHA-256 digests recorded in .verified.json on skip."""
    if not stamp_path.exists():
        return False, "missing .verified.json stamp"
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"corrupt stamp: {e}"
    if stamp.get("tag") != job["tag"] or stamp.get("final_step") != details["final_step"]:
        return False, "stamp tag/step mismatch"
    expected = stamp.get("sha256", {})
    checks = {
        "summary": summary_path,
        "facts_items": facts_items_path,
        "probe": probe_path,
        "final_meta": Path(details["final_meta_path"]),
        "final_model": Path(details["final_model_path"]),
    }
    for key, fp in checks.items():
        if not fp.exists():
            return False, f"missing {key} file"
        if sha256_file(fp) != expected.get(key):
            return False, f"SHA-256 mismatch on {key} ({fp.name})"
    return True, "ok"


def prune_only_optim_and_intermediate(ckpt_dir: Path, expected_tag: str, final_step: int):
    """
    Strictly scoped cleanup inside ONE verified job's own checkpoint directory:
    deletes ONLY `optim_<step>_rank<r>.pt` files, leaving model weights, metadata,
    and any other sidecar files completely untouched.
    """
    assert ckpt_dir.name == expected_tag, f"Refusing to prune mismatched dir {ckpt_dir} != {expected_tag}"
    if not ckpt_dir.exists():
        return
    assert (ckpt_dir / f"model_{final_step:06d}.pt").exists(), "Refusing to prune: final model missing!"
    assert (ckpt_dir / f"meta_{final_step:06d}.json").exists(), "Refusing to prune: final meta missing!"
    for f in ckpt_dir.iterdir():
        if f.is_file() and re.fullmatch(r"optim_\d+_rank\d+\.pt", f.name):
            f.unlink()


def quarantine_partial(tag: str, base_dir: Path, ckpt_dir: Path, files: list[Path], reason: str):
    """Move any unverified/interrupted artifacts to _quarantined/ instead of silent approximate resume."""
    has_any = ckpt_dir.exists() or any(p.exists() for p in files)
    if not has_any:
        return
    ts = time.strftime("%Y%m%d_%H%M%S")
    qdir = base_dir / "_quarantined" / f"{tag}_{ts}"
    qdir.mkdir(parents=True, exist_ok=True)
    print(f"[QUARANTINE] Moving unverified/interrupted artifacts for {tag} ({reason}) -> {qdir}", flush=True)
    if ckpt_dir.exists():
        shutil.move(str(ckpt_dir), str(qdir / ckpt_dir.name))
    for p in files:
        if p.exists():
            shutil.move(str(p), str(qdir / p.name))


def assert_disk_headroom(base_dir: Path, min_free_gb: float = 6.0):
    """P0-1: NEVER delete final model weights automatically. Halt cleanly if headroom < min_free_gb."""
    free_gb = shutil.disk_usage(str(base_dir)).free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"DISK HEADROOM HALT: Only {free_gb:.2f} GiB free on {base_dir} (< {min_free_gb:.1f} GiB). "
            f"Refusing to delete any final model weights automatically; archive/expand disk and re-run."
        )


def wait_for_shards(base_dir: Path, needed: int, timeout_sec: int = 1800):
    t0 = time.time()
    while True:
        cur = count_train_shards(base_dir)
        if cur >= needed:
            return cur
        if time.time() - t0 > timeout_sec:
            raise RuntimeError(f"Timed out waiting for >= {needed} train shards (currently {cur})")
        print(f"[WAIT SHARDS] Need >= {needed} train shards, currently {cur}; sleeping 15s...", flush=True)
        time.sleep(15)


def write_progress(progress_path: Path, state: dict):
    tmp = progress_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, progress_path)


def run_job(job: dict, repo_root: Path, base_dir: Path, manifest_path: Path, env: dict, dry_run: bool = False):
    depth = job["depth"]
    preset = CLOUD_PRESETS[depth]
    arm_name = job["arm"]
    mode, no_conv, kernel_size = ARM_DEFS[arm_name]
    seed = job["seed"]
    tag = job["tag"]
    res_dir = repo_root / "ladder_results" / job["res_subdir"]
    res_dir.mkdir(parents=True, exist_ok=True)

    summary_path = res_dir / f"d{depth}_{arm_name}_s{seed}.json"
    facts_items_path = res_dir / f"d{depth}_{arm_name}_s{seed}_facts_items.json"
    probe_path = res_dir / f"d{depth}_{arm_name}_s{seed}_probe.json"
    stamp_path = summary_path.with_suffix(".verified.json")
    ckpt_dir = base_dir / "base_checkpoints" / tag

    tokens_per_micro = preset["device_bs"] * 2048
    assert preset["total_bs"] % tokens_per_micro == 0
    assert 262144 % tokens_per_micro == 0

    if dry_run:
        t_ok, t_reason, _ = verify_training_artifacts(job, summary_path, facts_items_path, ckpt_dir)
        p_ok, p_reason = verify_probe_artifact(job, probe_path)
        st = "VERIFIED" if (t_ok and p_ok) else ("REPROBE_ONLY" if t_ok else f"RUN ({t_reason})")
        print(f"[DRY-RUN] {job['stage']:18s} | {tag:34s} | d{depth} r={job['table_ratio']:<4} | {st}")
        return "dry_run", 0.0

    # Strict verification BEFORE deciding to skip or re-probe
    t_ok, t_reason, details = verify_training_artifacts(job, summary_path, facts_items_path, ckpt_dir)
    p_ok, p_reason = verify_probe_artifact(job, probe_path)

    if t_ok and p_ok:
        prune_only_optim_and_intermediate(ckpt_dir, tag, details["final_step"])
        if stamp_path.exists():
            s_ok, s_reason = verify_existing_stamp(stamp_path, job, summary_path, facts_items_path, probe_path, details)
            if not s_ok:
                raise RuntimeError(f"VERIFIED STAMP INTEGRITY FAILURE on {tag}: {s_reason}")
        else:
            write_verified_stamp(job, summary_path, facts_items_path, probe_path, ckpt_dir, details)
        print(f"[VERIFIED SKIP] {tag} (bpb={details['final_val_bpb']:.6f}, epoch=1, cloned-probe=OK, sha256=OK)", flush=True)
        return "skipped", 0.0

    t0 = time.time()

    if not t_ok:
        # Quarantine any partial / unverified / interrupted artifacts — NEVER silent approximate resume!
        quarantine_partial(tag, base_dir, ckpt_dir, [summary_path, facts_items_path, probe_path, stamp_path], t_reason)
        n_shards = wait_for_shards(base_dir, preset["min_train_shards"])
        assert_disk_headroom(base_dir, min_free_gb=6.0)

        cmd = [
            sys.executable, "-m", "scripts.base_train",
            f"--depth={depth}",
            "--aspect-ratio=64",
            "--head-dim=128",
            "--max-seq-len=2048",
            "--window-pattern=L",
            f"--device-batch-size={preset['device_bs']}",
            f"--total-batch-size={preset['total_bs']}",
            "--target-param-data-ratio=12.0",
            f"--eval-every={preset['eval_every']}",
            "--eval-tokens=262144",
            "--core-metric-every=-1",
            "--sample-every=-1",
            "--save-every=-1",  # Only save at exact final step; no approximate mid-run resume
            f"--seed={seed}",
            f"--engram-mode={mode}",
            f"--fact-manifest={manifest_path}",
            f"--model-tag={tag}",
            f"--summary-path={summary_path}",
        ]
        if mode != "none":
            cmd += [
                f"--engram-layers={preset['layers']}",
                f"--engram-table-ratio={job['table_ratio']}",
                f"--engram-n-embed-per-ngram={preset['n_embed']}",
                f"--engram-n-head-per-ngram={preset['n_head']}",
                f"--engram-kernel-size={kernel_size}",
            ]
        if no_conv:
            cmd.append("--engram-no-conv")

        print(f"[START CLEAN] {tag} (d{depth}, r={job['table_ratio']}, dev_bs={preset['device_bs']}, train_shards={n_shards})", flush=True)
        proc = subprocess.Popen(
            cmd, cwd=str(repo_root), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        last_epoch = None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            m_ep = re.search(r"\bepoch:\s*(\d+)\b", line)
            if m_ep:
                last_epoch = int(m_ep.group(1))
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Training failed for {tag} with exit code {rc}")
        assert last_epoch == 1, f"STRICT 1-EPOCH VIOLATION on {tag} stdout: last_epoch={last_epoch}"

        t_ok, t_reason, details = verify_training_artifacts(job, summary_path, facts_items_path, ckpt_dir)
        assert t_ok, f"Post-training artifact verification FAILED on {tag}: {t_reason}"
        print(f"[TRAIN VERIFIED] {tag}: epoch=1, val_bpb={details['final_val_bpb']:.6f}", flush=True)
    else:
        print(f"[REPROBE ONLY] {tag}: training verified ({p_reason}); running fixed cloned-batch probe...", flush=True)

    # Run (or re-run) fixed cloned-batch LogitLens probe
    probe_cmd = [
        sys.executable, "-m", "scripts.probe_logit_lens",
        f"--model-tag={tag}",
        f"--step={details['final_step']}",
        "--device-batch-size=4",
        "--max-seq-len=2048",
        "--eval-steps=16",
        "--logit-lens-batches=4",
        f"--out-json={probe_path}",
    ]
    subprocess.run(probe_cmd, cwd=str(repo_root), env=env, check=True)
    p_ok, p_reason = verify_probe_artifact(job, probe_path)
    assert p_ok, f"Post-probe verification FAILED on {tag}: {p_reason}"

    # Remove ONLY optim_*.pt inside this verified job's dir (preserve final model + meta) and write stamp
    prune_only_optim_and_intermediate(ckpt_dir, tag, details["final_step"])
    write_verified_stamp(job, summary_path, facts_items_path, probe_path, ckpt_dir, details)

    elapsed = time.time() - t0
    free_gb = shutil.disk_usage(str(base_dir)).free / (1024 ** 3)
    status = "completed" if elapsed > 30.0 else "reprobed"
    print(f"[DONE {status.upper()}] {tag} in {elapsed/60:.2f} min | Disk free: {free_gb:.1f} GiB", flush=True)
    return status, elapsed


def main():
    parser = argparse.ArgumentParser(description="Hardened Cloud RTX PRO 6000 multi-stage Engram ablation runner")
    parser.add_argument("--stages", type=str, default="1,1b,2,3,4", help="Comma-separated stages (e.g. '1,1b,2,3,4')")
    parser.add_argument("--dry-run", action="store_true", help="Inspect verification status of all jobs and exit")
    args = parser.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    jobs = build_stage_queue(stages)
    repo_root = Path(__file__).resolve().parent.parent
    base_dir = Path(os.environ.get("NANOCHAT_BASE_DIR", str(repo_root.parent / ".cache" / "nanochat")))
    manifest_path = base_dir / "facts_manifest.json"
    progress_path = repo_root / "ladder_results" / "cloud_progress.json"

    print(f"=== HARDENED CLOUD LADDER v2 | stages={stages} | total_jobs={len(jobs)} | base_dir={base_dir} ===", flush=True)
    if not args.dry_run:
        assert manifest_path.exists(), f"Missing facts_manifest.json at {manifest_path}"
        n_tr = count_train_shards(base_dir)
        print(f"Verified facts_manifest.json and {n_tr} train shards (+ shard_06542 val).", flush=True)

    env = os.environ.copy()
    env["NANOCHAT_BASE_DIR"] = str(base_dir)
    env.pop("NANOCHAT_NO_COMPILE", None)
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(base_dir.parent.parent / "inductor_cache"))
    env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    env["PYTHONUNBUFFERED"] = "1"

    state = {
        "runner_version": "v2_hardened",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stages": stages,
        "total_jobs": len(jobs),
        "completed": 0,
        "reprobed": 0,
        "skipped": 0,
        "current_job": None,
        "history": [],
    }
    if not args.dry_run:
        write_progress(progress_path, state)

    for idx, job in enumerate(jobs, 1):
        print(f"\n==================== [{idx}/{len(jobs)}] {job['stage']} :: {job['tag']} ====================", flush=True)
        if not args.dry_run:
            state["current_job"] = {"index": idx, **job, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            write_progress(progress_path, state)

        status, elapsed = run_job(job, repo_root, base_dir, manifest_path, env, dry_run=args.dry_run)

        if not args.dry_run:
            if status in ("completed", "reprobed", "skipped"):
                state[status] += 1
            state["history"].append({
                "index": idx,
                "stage": job["stage"],
                "tag": job["tag"],
                "status": status,
                "elapsed_min": round(elapsed / 60.0, 2),
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            state["current_job"] = None
            state["disk_free_gb"] = round(shutil.disk_usage(str(base_dir)).free / (1024 ** 3), 2)
            write_progress(progress_path, state)

    print(f"\n=== ALL {len(jobs)} CLOUD JOBS FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
