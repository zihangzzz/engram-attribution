"""
One-command local RTX 4060 Ti (8GB) ladder runner (v3):
  - Seed-major execution order: completes all arms for seed 42 -> seed 43 -> ... -> seed 46,
    printing a full report (val_bpb + per-fact paired delta logprob & top1 by format x actual exposure bin)
    after EVERY completed seed without altering any settings.
  - Default d4 seeds: 42,43,44,45,46 (5 seeds).
  - Default main table ratio: 0.35 (DeepSeek-V4.1: 196B / 552B).
  - Automatic checkpoint resume (`--save-every=500`), per-item fact logging, and LogitLens probing.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from scripts.eval_facts import compute_paired_fact_deltas, ACTUAL_BIN_ORDER, T_CRIT_95


DEPTH_PRESETS = {
    4: dict(device_bs=4, total_bs=65536, layers="1,2", n_embed=128, n_head=4, save_every=500, eval_every=250),
    6: dict(device_bs=2, total_bs=65536, layers="1,3", n_embed=192, n_head=6, save_every=500, eval_every=500),
    8: dict(device_bs=2, total_bs=131072, layers="1,4", n_embed=256, n_head=8, save_every=500, eval_every=500),
}

ALL_ARMS = [
    ("A0_baseline", "none", False, 4),
    ("A1_constant_conv", "constant", False, 4),
    ("A2_frozen_random_conv", "frozen_random", False, 4),
    ("A3_learned_conv", "learned", False, 4),
    ("B1_constant_noconv", "constant", True, 4),
    ("B2_frozen_random_noconv", "frozen_random", True, 4),
    ("B3_learned_noconv", "learned", True, 4),
]

CONV_K1_ARMS = [
    ("C1_constant_conv_k1", "constant", False, 1),
    ("C2_frozen_random_conv_k1", "frozen_random", False, 1),
    ("C3_learned_conv_k1", "learned", False, 1),
]


def find_latest_ckpt_step(ckpt_dir: Path) -> int:
    if not ckpt_dir.exists():
        return -1
    steps = []
    for f in ckpt_dir.iterdir():
        m = re.match(r"model_(\d+)\.pt$", f.name)
        if m:
            steps.append(int(m.group(1)))
    return max(steps) if steps else -1


def stats_ci95(vals):
    n = len(vals)
    if n == 0:
        return None
    mean = sum(vals) / n
    if n < 2:
        return dict(n=n, mean=mean, sd=0.0, ci95=0.0, min=min(vals), max=max(vals))
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(var)
    t = T_CRIT_95.get(n, 1.96)
    ci95 = t * sd / math.sqrt(n)
    return dict(n=n, mean=mean, sd=sd, ci95=ci95, min=min(vals), max=max(vals))


def _load_per_item_map(results_dir: Path, depth: int, arm_name: str, fallback_base_dir: Path = None) -> dict:
    """Load seed -> per_item_facts dict for an arm."""
    out = {}
    search_dirs = [results_dir]
    if fallback_base_dir is not None and fallback_base_dir != results_dir:
        search_dirs.append(fallback_base_dir)
    for sdir in search_dirs:
        for p in sorted(sdir.glob(f"d{depth}_{arm_name}_s*_facts_items.json")):
            m = re.search(r"_s(\d+)_facts_items\.json$", p.name)
            if m:
                seed = int(m.group(1))
                if seed not in out:
                    out[seed] = json.loads(p.read_text(encoding="utf-8"))
    return out


def print_report(results_dir: Path, depth: int, k_snr: float = 3.0, table_ratio: float = 0.35, base_results_dir: Path = None):
    print("\n" + "=" * 126)
    print(f"LADDER REPORT: d{depth} (SNR gate k={k_snr:.1f}, target engram_table:backbone={table_ratio:.2f})")
    print("=" * 126)
    arm_data = {}
    report_arms = ALL_ARMS + CONV_K1_ARMS
    for arm_name, _, _, _ in report_arms:
        vals_bpb = []
        ratios = []
        sha_ok = []
        search_dir = base_results_dir if (arm_name == "A0_baseline" and base_results_dir is not None and not list(results_dir.glob(f"d{depth}_A0_baseline_s*.json"))) else results_dir
        for p in sorted(search_dir.glob(f"d{depth}_{arm_name}_s*.json")):
            if p.name.endswith("_probe.json") or p.name.endswith("_facts_items.json"):
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("final_val_bpb") is not None:
                vals_bpb.append(d["final_val_bpb"])
            ratios.append(d.get("engram_table_to_backbone_ratio", 0.0))
            if d["engram_mode"] in ("constant", "frozen_random"):
                sha_ok.append(d["engram_sha256_init"] == d["engram_sha256_final"])
        arm_data[arm_name] = dict(
            bpb=stats_ci95(vals_bpb),
            ratio=sum(ratios) / len(ratios) if ratios else 0.0,
            sha_ok=all(sha_ok) if sha_ok else None,
        )

    hdr = f"{'Arm':25s} | {'N':2s} | {'Tbl:BB':6s} | {'Val BPB (mean ± 95%CI)':24s} | {'SD':8s} | {'SHA'}"
    print(hdr)
    print("-" * len(hdr))
    for arm_name, _, _, _ in report_arms:
        info = arm_data[arm_name]
        b = info["bpb"]
        if b is None:
            if arm_name.startswith("C"):
                continue
            print(f"{arm_name:25s} |  0 |      - | {'(not run)':24s} | {'-':8s} | -")
            continue
        bpb_s = f"{b['mean']:.5f} ± {b['ci95']:.5f}" if b["n"] >= 2 else f"{b['mean']:.5f} (n=1)"
        sd_s = f"{b['sd']:.6f}" if b["n"] >= 2 else "-"
        sha_s = "OK" if info["sha_ok"] is True else ("FAIL!" if info["sha_ok"] is False else "-")
        print(f"{arm_name:25s} | {b['n']:2d} | {info['ratio']:6.3f} | {bpb_s:24s} | {sd_s:8s} | {sha_s}")

    # Pre-registered SNR gate k=3.0 on val_bpb
    a0 = arm_data["A0_baseline"]["bpb"]
    if a0 and a0["n"] >= 2:
        sigma_seed = a0["sd"]
        print(f"\nBaseline A0 sigma_seed = {sigma_seed:.6f} (n={a0['n']} seeds) | SNR gate threshold ({k_snr}*sigma) = {k_snr * sigma_seed:.6f}")
        for label, c_arm, r_arm, l_arm in [
            ("Conv (Jan-2026)", "A1_constant_conv", "A2_frozen_random_conv", "A3_learned_conv"),
            ("No-Conv (V4.1)", "B1_constant_noconv", "B2_frozen_random_noconv", "B3_learned_noconv"),
        ]:
            al = arm_data[l_arm]["bpb"]
            if not al:
                continue
            delta_l = a0["mean"] - al["mean"]
            passed = delta_l > k_snr * sigma_seed
            print(f"  [{label}] delta_learned = {delta_l:+.6f} | passes > {k_snr}*sigma? {'YES' if passed else 'NO (fallback: paired fact logprob + ratio sweep + d6/d8)'}")
            if passed:
                ac = arm_data[c_arm]["bpb"]
                ar = arm_data[r_arm]["bpb"]
                if ac:
                    print(f"      R_struct ({c_arm}) = {(a0['mean'] - ac['mean']) / delta_l:.3f}")
                if ar:
                    print(f"      R_id     ({r_arm}) = {(a0['mean'] - ar['mean']) / delta_l:.3f}")

    # Per-fact paired logprob (primary) & top-1 (secondary) vs A0, stratified by format x actual exposure bin
    base_items = _load_per_item_map(results_dir, depth, "A0_baseline", fallback_base_dir=base_results_dir)
    if base_items:
        print("\n--- PER-FACT PAIRED DELTA vs A0_baseline (Exact Prompt | Primary: Δlogprob ± 95% fact-CI | Secondary: Δtop1) ---")
        for fmt in ("near", "far"):
            print(f"\n[Format: {fmt.upper()}]")
            phdr = f"{'Arm':25s} | {'Seeds':5s} | {'high(26+x) Δlp (Δt1)':25s} | {'med(7-25x) Δlp (Δt1)':25s} | {'low(1-6x) Δlp (Δt1)':25s} | {'0x(unseen) Δlp (Δt1)':25s}"
            print(phdr)
            print("-" * len(phdr))
            for arm_name, _, _, _ in report_arms[1:]:
                arm_items = _load_per_item_map(results_dir, depth, arm_name)
                if not arm_items:
                    continue
                paired = compute_paired_fact_deltas(arm_items, base_items, prompt_kind="exact", group_key="actual_bin")
                if not paired["shared_seeds"]:
                    continue
                fg = paired["groups"].get(fmt, {})
                cells = []
                for bkey in ACTUAL_BIN_ORDER:
                    if bkey not in fg:
                        cells.append(f"{'-':25s}")
                        continue
                    lp_ci = fg[bkey]["delta_logprob_fact_ci"]
                    t1_ci = fg[bkey]["delta_top1_fact_ci"]
                    cells.append(f"{lp_ci['mean']:+.3f}±{lp_ci['ci95']:.3f} ({t1_ci['mean']:+.2f})".ljust(25))
                print(f"{arm_name:25s} | {len(paired['shared_seeds']):5d} | " + " | ".join(cells))


def main():
    parser = argparse.ArgumentParser(description="Run local 4060 Ti Engram ablation ladder (seed-major order)")
    parser.add_argument("--depth", type=int, required=True, choices=[4, 6, 8])
    parser.add_argument("--stage", type=str, required=True, choices=["baseline", "all7", "engram6", "a2a3", "conv_k1", "key", "report"])
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--table-ratio", type=float, default=0.35, help="main ladder ratio (DeepSeek-V4.1: 196B/552B ~ 0.35)")
    parser.add_argument("--eval-tokens", type=int, default=262144)
    parser.add_argument("--target-param-data-ratio", type=float, default=12.0)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    base_dir = Path(os.environ.get("NANOCHAT_BASE_DIR", str(repo_root.parent / ".cache" / "nanochat")))
    ratio_suffix = "" if abs(args.table_ratio - 0.35) < 1e-6 else f"_r{str(args.table_ratio).replace('.', 'p')}"
    results_dir = repo_root / "ladder_results" / f"d{args.depth}{ratio_suffix}"
    base_results_dir = repo_root / "ladder_results" / f"d{args.depth}"
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "facts_manifest.json"

    if args.stage == "report":
        print_report(results_dir, args.depth, table_ratio=args.table_ratio, base_results_dir=base_results_dir)
        return

    assert manifest_path.exists(), f"Missing {manifest_path}; generate facts_manifest.json first!"

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    preset = DEPTH_PRESETS[args.depth]

    if args.stage == "baseline":
        arms_to_run = [ALL_ARMS[0]]
    elif args.stage == "engram6":
        arms_to_run = ALL_ARMS[1:]
    elif args.stage == "a2a3":
        arms_to_run = [ALL_ARMS[2], ALL_ARMS[3]]
    elif args.stage == "conv_k1":
        arms_to_run = CONV_K1_ARMS
    elif args.stage == "key":
        arms_to_run = [ALL_ARMS[0], ALL_ARMS[4], ALL_ARMS[5], ALL_ARMS[6]]
    else:
        arms_to_run = ALL_ARMS

    env = os.environ.copy()
    env["NANOCHAT_BASE_DIR"] = str(base_dir)
    env["NANOCHAT_NO_COMPILE"] = "1"

    # Seed-major order: complete all arms for seed 42 -> seed 43 -> ... -> seed 46
    for seed in seeds:
        print("\n" + "#" * 96)
        print(f"### SEED {seed} | depth=d{args.depth} | ratio={args.table_ratio} | stage={args.stage} ###")
        print("#" * 96, flush=True)
        for arm_name, mode, no_conv, kernel_size in arms_to_run:
            # Always keep A0_baseline in the canonical d{depth} directory so ratio sweeps share A0
            arm_res_dir = base_results_dir if mode == "none" else results_dir
            arm_tag_prefix = f"d{args.depth}" if mode == "none" else f"d{args.depth}{ratio_suffix}"
            tag = f"{arm_tag_prefix}_{arm_name}_s{seed}"
            summary_path = arm_res_dir / f"d{args.depth}_{arm_name}_s{seed}.json"
            if summary_path.exists():
                print(f"[SKIP] Already completed: {tag}", flush=True)
                continue

            ckpt_dir = base_dir / "base_checkpoints" / tag
            resume_step = find_latest_ckpt_step(ckpt_dir)

            cmd = [
                sys.executable, "-m", "scripts.base_train",
                f"--depth={args.depth}",
                "--aspect-ratio=64",
                "--head-dim=128",
                "--max-seq-len=2048",
                "--window-pattern=L",
                f"--device-batch-size={preset['device_bs']}",
                f"--total-batch-size={preset['total_bs']}",
                f"--target-param-data-ratio={args.target_param_data_ratio}",
                f"--eval-every={preset['eval_every']}",
                f"--eval-tokens={args.eval_tokens}",
                "--core-metric-every=-1",
                "--sample-every=-1",
                f"--save-every={preset['save_every']}",
                f"--seed={seed}",
                "--no-compile",
                f"--engram-mode={mode}",
                f"--fact-manifest={manifest_path}",
                f"--model-tag={tag}",
                f"--summary-path={summary_path}",
            ]
            if mode != "none":
                cmd += [
                    f"--engram-layers={preset['layers']}",
                    f"--engram-table-ratio={args.table_ratio}",
                    f"--engram-n-embed-per-ngram={preset['n_embed']}",
                    f"--engram-n-head-per-ngram={preset['n_head']}",
                    f"--engram-kernel-size={kernel_size}",
                ]
            if no_conv:
                cmd.append("--engram-no-conv")
            if resume_step > 0:
                print(f"[RESUME] Resuming {tag} from step {resume_step}", flush=True)
                cmd.append(f"--resume-from-step={resume_step}")
            else:
                print(f"[START] Running {tag} ...", flush=True)

            proc = subprocess.run(cmd, cwd=str(repo_root), env=env)
            if proc.returncode != 0:
                print(f"[ERROR] {tag} exited with code {proc.returncode}", flush=True)
                sys.exit(proc.returncode)

            final_step = find_latest_ckpt_step(ckpt_dir)
            if final_step > 0:
                probe_path = arm_res_dir / f"d{args.depth}_{arm_name}_s{seed}_probe.json"
                probe_cmd = [
                    sys.executable, "-m", "scripts.probe_logit_lens",
                    f"--model-tag={tag}",
                    f"--step={final_step}",
                    f"--device-batch-size={preset['device_bs']}",
                    "--max-seq-len=2048",
                    "--eval-steps=16",
                    "--logit-lens-batches=4",
                    f"--out-json={probe_path}",
                ]
                subprocess.run(probe_cmd, cwd=str(repo_root), env=env, check=True)

        print(f"\n>>> COMPLETED ALL SCHEDULED ARMS FOR SEED {seed} <<<", flush=True)
        print_report(results_dir, args.depth, table_ratio=args.table_ratio, base_results_dir=base_results_dir)


if __name__ == "__main__":
    main()
