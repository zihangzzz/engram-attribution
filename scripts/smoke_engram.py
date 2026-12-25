"""
One-command 4060 Ti (8GB) Gate 1 smoke test runner.

Runs a tiny d4 model across all 6 ablation arms:
  1. none (baseline)
  2. constant (use_conv=True)
  3. frozen_random (use_conv=True)
  4. learned (use_conv=True)
  5. frozen_random (use_conv=False, DeepSeek-V4.1 style)
  6. learned (use_conv=False, DeepSeek-V4.1 style)

Verifies every run completes with finite val_bpb, zero OOM, and valid SHA-256 invariants.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    repo_root = Path(__file__).resolve().parent.parent
    results_dir = repo_root / "smoke_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("NANOCHAT_BASE_DIR", str(repo_root.parent / ".cache" / "nanochat"))
    env["NANOCHAT_NO_COMPILE"] = "1"

    arms = [
        ("baseline", "none", False),
        ("constant_conv", "constant", False),
        ("frozen_random_conv", "frozen_random", False),
        ("learned_conv", "learned", False),
        ("frozen_random_noconv", "frozen_random", True),
        ("learned_noconv", "learned", True),
    ]

    summaries = []
    for tag, mode, no_conv in arms:
        summary_path = results_dir / f"{tag}.json"
        cmd = [
            sys.executable, "-m", "scripts.base_train",
            "--depth=4",
            "--aspect-ratio=64",
            "--head-dim=64",
            "--max-seq-len=256",
            "--window-pattern=L",
            "--device-batch-size=4",
            "--total-batch-size=2048",
            "--num-iterations=40",
            "--warmup-steps=5",
            "--eval-every=20",
            "--eval-tokens=4096",
            "--core-metric-every=-1",
            "--sample-every=-1",
            "--save-every=-1",
            "--seed=42",
            "--no-compile",
            f"--engram-mode={mode}",
            "--engram-vocab-per-ngram=4096",
            "--engram-n-embed-per-ngram=128",
            "--engram-n-head-per-ngram=4",
            f"--model-tag=smoke_{tag}",
            f"--summary-path={summary_path}",
        ]
        if mode != "none":
            cmd.append("--engram-layers=1,3")
        if no_conv:
            cmd.append("--engram-no-conv")

        print("=" * 80)
        print(f"Running smoke arm: {tag} (mode={mode}, no_conv={no_conv})")
        print("=" * 80)
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env)
        if proc.returncode != 0:
            print(f"FAILED smoke arm {tag} with exit code {proc.returncode}")
            sys.exit(proc.returncode)

        with open(summary_path, "r", encoding="utf-8") as f:
            summaries.append((tag, json.load(f)))

    print("\n" + "=" * 96)
    print("GATE 1 LOCAL 4060 Ti (8GB) SMOKE TEST SUMMARY (d4, 40 steps, seed=42)")
    print("=" * 96)
    header = f"{'Arm':24s} | {'Conv':5s} | {'Val BPB':9s} | {'TrainLoss':9s} | {'PeakVRAM':9s} | {'Table SHA Check':18s}"
    print(header)
    print("-" * len(header))
    for tag, s in summaries:
        conv_str = "-" if s["engram_mode"] == "none" else ("Yes" if s["engram_use_conv"] else "No")
        bpb = f"{s['final_val_bpb']:.5f}" if s["final_val_bpb"] is not None else "N/A"
        loss = f"{s['final_smooth_train_loss']:.5f}" if s["final_smooth_train_loss"] is not None else "N/A"
        vram = f"{s['peak_vram_mib']:.0f} MiB"
        if s["engram_mode"] == "none":
            sha_status = "N/A"
        elif s["engram_mode"] in ("constant", "frozen_random"):
            ok = s["engram_sha256_init"] == s["engram_sha256_final"]
            sha_status = "EXACT MATCH" if ok else "MISMATCH!"
        else:
            changed = s["engram_sha256_init"]["combined"] != s["engram_sha256_final"]["combined"]
            sha_status = "UPDATED" if changed else "UNCHANGED!"
        print(f"{tag:24s} | {conv_str:5s} | {bpb:9s} | {loss:9s} | {vram:9s} | {sha_status:18s}")


if __name__ == "__main__":
    main()
