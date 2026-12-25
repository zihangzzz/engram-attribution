"""
Pre-Registration v5 statistical analysis script (standalone, read-only).

Implements all locked v5 analyses without touching any training scripts:
  1. Primary factual metric: Unseen-subtracted net effect
       Net_X(fmt, bin) = (arm - A0)_bin - (arm - A0)_0x
     with two-way (fact x seed) bootstrap 95% CI (B=10,000, fixed seed=20261126),
     alongside raw paired delta_gold_logprob and delta_top1.
  2. Specificity test (Format x Arm interaction):
       Spec_X(bin) = Net_X(near, bin) - Net_X(far, bin)
     with med_actual(7-25x) as PRIMARY tier and high_actual(26+x) as SECONDARY tier,
     using the same two-way (fact x seed) bootstrap 95% CI.
  3. Direct contrasts (A3 - A2, B3 - B2, A3 - B3) on both Net and Specificity.
  4. Secondary/exploratory section: section 6.3 post-hoc gate suppression / clamping,
     explicitly labeled as co-adapted OOD intervention.
  5. Seed-pairing and fact-pairing variance reduction audit:
       Var_paired = Var(Y_X - Y_A0)  vs  Var_unpaired = Var(Y_X) + Var(Y_A0),
     reporting Variance Ratio and Pearson r across seeds (val_bpb & fact means)
     and across facts (per-fact logprob).
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from scripts.eval_facts import ACTUAL_BIN_ORDER, T_CRIT_95

ALL_ARMS = [
    "A0_baseline",
    "A1_constant_conv",
    "A2_frozen_random_conv",
    "A3_learned_conv",
    "B1_constant_noconv",
    "B2_frozen_random_noconv",
    "B3_learned_noconv",
    "C1_constant_conv_k1",
    "C2_frozen_random_conv_k1",
    "C3_learned_conv_k1",
]

NONZERO_BINS = ["high_actual(26+x)", "med_actual(7-25x)", "low_actual(1-6x)"]


def load_arm_summaries(results_dir: Path, depth: int, arm: str, fallback_dir: Path = None) -> Dict[int, dict]:
    out = {}
    dirs = [results_dir] + ([fallback_dir] if fallback_dir and fallback_dir != results_dir else [])
    for d in dirs:
        for p in sorted(d.glob(f"d{depth}_{arm}_s*.json")):
            if p.name.endswith("_probe.json") or p.name.endswith("_facts_items.json"):
                continue
            m = re.search(r"_s(\d+)\.json$", p.name)
            if m:
                s = int(m.group(1))
                if s not in out:
                    out[s] = json.loads(p.read_text(encoding="utf-8"))
    return out


def load_arm_items(results_dir: Path, depth: int, arm: str, fallback_dir: Path = None) -> Dict[int, dict]:
    out = {}
    dirs = [results_dir] + ([fallback_dir] if fallback_dir and fallback_dir != results_dir else [])
    for d in dirs:
        for p in sorted(d.glob(f"d{depth}_{arm}_s*_facts_items.json")):
            m = re.search(r"_s(\d+)_facts_items\.json$", p.name)
            if m:
                s = int(m.group(1))
                if s not in out:
                    out[s] = json.loads(p.read_text(encoding="utf-8"))
    return out


def build_diff_matrices(
    lhs_items: Dict[int, dict],
    rhs_items: Dict[int, dict],
    prompt_kind: str = "exact",
) -> Tuple[List[int], Dict[Tuple[str, str], np.ndarray], Dict[Tuple[str, str], np.ndarray], Dict[Tuple[str, str], np.ndarray], Dict[Tuple[str, str], np.ndarray]]:
    """
    Build matched [S, N_facts] matrices for every (format, actual_bin):
      - d_lp:  lhs_logprob - rhs_logprob
      - d_t1:  lhs_top1 - rhs_top1
      - lhs_lp, rhs_lp (for pairing variance audit)
    """
    shared_seeds = sorted(set(lhs_items.keys()) & set(rhs_items.keys()))
    if not shared_seeds:
        return [], {}, {}, {}, {}

    # Organize fact_ids per (fmt, bin) using first shared seed (deterministic identical schedule across all arms/seeds)
    s0 = shared_seeds[0]
    by_fid_ref = {int(it["fact_id"]): it for it in lhs_items[s0][prompt_kind]}
    cell_fids: Dict[Tuple[str, str], List[int]] = {}
    for fid in sorted(by_fid_ref.keys()):
        it = by_fid_ref[fid]
        key = (it["format"], it["actual_bin"])
        cell_fids.setdefault(key, []).append(fid)

    d_lp_map, d_t1_map, lhs_lp_map, rhs_lp_map = {}, {}, {}, {}
    S = len(shared_seeds)
    for key, fids in cell_fids.items():
        N = len(fids)
        d_lp = np.empty((S, N), dtype=np.float64)
        d_t1 = np.empty((S, N), dtype=np.float64)
        l_lp = np.empty((S, N), dtype=np.float64)
        r_lp = np.empty((S, N), dtype=np.float64)
        for si, seed in enumerate(shared_seeds):
            l_map = {int(it["fact_id"]): it for it in lhs_items[seed][prompt_kind]}
            r_map = {int(it["fact_id"]): it for it in rhs_items[seed][prompt_kind]}
            assert set(l_map.keys()) == set(r_map.keys()) and len(l_map) == 400, (
                f"Fact ID mismatch on seed {seed}: lhs={len(l_map)}, rhs={len(r_map)}"
            )
            for fi, fid in enumerate(fids):
                li, ri = l_map[fid], r_map[fid]
                assert li["format"] == ri["format"] == key[0], f"Format mismatch on fact {fid} seed {seed}"
                assert li["actual_bin"] == ri["actual_bin"] == key[1], f"Actual bin mismatch on fact {fid} seed {seed}"
                lv = float(li["gold_logprob"])
                rv = float(ri["gold_logprob"])
                l_lp[si, fi] = lv
                r_lp[si, fi] = rv
                d_lp[si, fi] = lv - rv
                d_t1[si, fi] = float(li["top1"]) - float(ri["top1"])
        d_lp_map[key] = d_lp
        d_t1_map[key] = d_t1
        lhs_lp_map[key] = l_lp
        rhs_lp_map[key] = r_lp

    return shared_seeds, d_lp_map, d_t1_map, lhs_lp_map, rhs_lp_map


def bootstrap_net_and_spec(
    d_lp_map: Dict[Tuple[str, str], np.ndarray],
    n_boot: int = 10000,
    rng_seed: int = 20261126,
) -> dict:
    """
    Two-way (fact x seed) bootstrap for:
      - Raw mean Delta_lp(fmt, bin)
      - Net(fmt, bin) = mean(d_bin) - mean(d_0x)
      - Specificity(bin) = Net(near, bin) - Net(far, bin)
    Resamples seeds with replacement AND facts within each cell with replacement
    simultaneously inside each bootstrap replicate.
    """
    rng = np.random.default_rng(rng_seed)
    any_arr = next(iter(d_lp_map.values()))
    S = any_arr.shape[0]
    seed_idx = rng.integers(0, S, size=(n_boot, S))  # [B, S]

    # Pre-draw fact-resampled bootstrap means per cell: shape [B]
    cell_boot_means: Dict[Tuple[str, str], np.ndarray] = {}
    cell_point: Dict[Tuple[str, str], float] = {}
    for key, mat in d_lp_map.items():
        # mat: [S, N]
        N = mat.shape[1]
        cell_point[key] = float(mat.mean())
        # Chunked to keep memory modest (~10k * 5 * 50 * 8 = 20 MB — tiny!)
        fact_idx = rng.integers(0, N, size=(n_boot, N))  # [B, N]
        # Gather mat[seed_idx[:, :, None], fact_idx[:, None, :]] -> [B, S, N] -> mean over (S, N)
        # Equivalently: first average over resampled seeds per fact [B, N], wait:
        # Mean over (S, N) of M[s_b, f_b] == mean over s_b of (mean over f_b of M[s_b, f_b])!
        # Let's compute exact two-way mean cleanly in O(B * (S + N)) without 3D tensor blowup:
        # Row-sums over resampled facts for each original seed s: [B, S]
        # Actually S <= 5 and N <= 50, so [B, S, N] is only 2.5M floats (20 MB), completely exact & fast!
        vals = mat[seed_idx[:, :, None], fact_idx[:, None, :]]  # [B, S, N]
        cell_boot_means[key] = vals.mean(axis=(1, 2))

    def ci_dict(pt: float, samples: np.ndarray) -> dict:
        lo, hi = np.percentile(samples, [2.5, 97.5])
        return {
            "mean": float(pt),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
            "boot_se": float(samples.std(ddof=1)),
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }

    raw = {"near": {}, "far": {}}
    net = {"near": {}, "far": {}}
    for fmt in ("near", "far"):
        for b in ACTUAL_BIN_ORDER:
            if (fmt, b) in cell_boot_means:
                raw[fmt][b] = ci_dict(cell_point[(fmt, b)], cell_boot_means[(fmt, b)])
        if (fmt, "0x") in cell_boot_means:
            for b in NONZERO_BINS:
                if (fmt, b) in cell_boot_means:
                    pt = cell_point[(fmt, b)] - cell_point[(fmt, "0x")]
                    samp = cell_boot_means[(fmt, b)] - cell_boot_means[(fmt, "0x")]
                    net[fmt][b] = ci_dict(pt, samp)

    spec = {}
    for b in NONZERO_BINS:
        if ("near", b) in cell_boot_means and ("near", "0x") in cell_boot_means and ("far", b) in cell_boot_means and ("far", "0x") in cell_boot_means:
            pt = (cell_point[("near", b)] - cell_point[("near", "0x")]) - (cell_point[("far", b)] - cell_point[("far", "0x")])
            samp = (cell_boot_means[("near", b)] - cell_boot_means[("near", "0x")]) - (cell_boot_means[("far", b)] - cell_boot_means[("far", "0x")])
            spec[b] = ci_dict(pt, samp)

    return {"n_seeds": S, "n_boot": n_boot, "raw": raw, "net": net, "specificity": spec}


def pairing_variance_check(x: np.ndarray, y: np.ndarray) -> dict:
    """Compare Var(x - y) [paired] vs Var(x) + Var(y) [unpaired] and Pearson r."""
    n = len(x)
    if n < 2:
        return {"n": n, "var_paired": None, "var_unpaired": None, "var_ratio": None, "corr": None}
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    vp = float(np.var(x - y, ddof=1))
    vu = vx + vy
    denom = math.sqrt(vx * vy)
    corr = float(np.cov(x, y, ddof=1)[0, 1] / denom) if denom > 0 else 0.0
    return {
        "n": n,
        "var_paired": vp,
        "var_unpaired": vu,
        "var_ratio": vp / vu if vu > 0 else 1.0,
        "corr": corr,
    }


def fmt_ci(d: dict) -> str:
    star = "*" if d["excludes_zero"] else " "
    return f"{d['mean']:+.3f} [{d['ci95_lo']:+.3f},{d['ci95_hi']:+.3f}]{star}"


def main():
    parser = argparse.ArgumentParser(description="Pre-Registration v5 statistical analysis")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--results-dir", type=str, default="")
    parser.add_argument("--base-results-dir", type=str, default="", help="Explicit baseline A0 directory (prevents cross-hardware fallback)")
    parser.add_argument("--prompt-kind", type=str, default="exact", choices=["exact", "paraphrase"])
    parser.add_argument("--boot", type=int, default=10000)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    res_dir = Path(args.results_dir) if args.results_dir else (repo_root / "ladder_results" / f"d{args.depth}")
    if args.base_results_dir:
        base_dir = Path(args.base_results_dir)
    else:
        if "cloud" in res_dir.name:
            base_dir = repo_root / "ladder_results" / f"d{args.depth}_cloud"
        else:
            base_dir = repo_root / "ladder_results" / f"d{args.depth}"

    summaries = {a: load_arm_summaries(res_dir, args.depth, a, fallback_dir=base_dir if a == "A0_baseline" else None) for a in ALL_ARMS}
    items = {a: load_arm_items(res_dir, args.depth, a, fallback_dir=base_dir if a == "A0_baseline" else None) for a in ALL_ARMS}
    assert summaries["A0_baseline"], f"Missing A0_baseline in {res_dir} or explicit base_dir={base_dir} (refusing cross-hardware fallback)!"

    print("=" * 128)
    print(f"PRE-REGISTRATION v5 STATISTICAL REPORT | d{args.depth} | prompt={args.prompt_kind} | dir={res_dir} | base={base_dir}")
    print("=" * 128)

    # 1. val_bpb + seed-pairing variance check
    a0_sums = summaries["A0_baseline"]
    a0_bpbs = [a0_sums[s]["final_val_bpb"] for s in sorted(a0_sums.keys())]
    sigma_seed = float(np.std(a0_bpbs, ddof=1)) if len(a0_bpbs) >= 2 else None
    sig_str = f"sigma_seed={sigma_seed:.6f}, 3*sigma={3*sigma_seed:.6f}" if sigma_seed is not None else "sigma_seed=NA (n<2), 3*sigma=NA"
    print(f"\n[1] val_bpb Summary (A0 n={len(a0_bpbs)} seeds, mean={np.mean(a0_bpbs):.6f}, {sig_str})")
    print(f"{'Arm':25s} | {'N':2s} | {'Mean val_bpb':12s} | {'SD':8s} | {'Paired d(A0-X)':14s} | {'VarRatio(pair/unp)':18s} | {'Seed r':7s} | {'SHA'}")
    print("-" * 110)
    val_pairing_audit = {}
    for arm in ALL_ARMS:
        smap = summaries[arm]
        if not smap:
            continue
        seeds = sorted(smap.keys())
        vals = np.array([smap[s]["final_val_bpb"] for s in seeds], dtype=np.float64)
        sd_s = f"{np.std(vals, ddof=1):.6f}" if len(vals) >= 2 else "-"
        sha_vals = [smap[s]["engram_sha256_init"] == smap[s]["engram_sha256_final"] for s in seeds if smap[s]["engram_mode"] in ("constant", "frozen_random")]
        sha_s = "OK" if (sha_vals and all(sha_vals)) else ("FAIL" if sha_vals else "-")
        if arm == "A0_baseline":
            print(f"{arm:25s} | {len(vals):2d} | {vals.mean():12.6f} | {sd_s:8s} | {'-':14s} | {'-':18s} | {'-':7s} | {sha_s}")
            continue
        sh = sorted(set(seeds) & set(a0_sums.keys()))
        x = np.array([smap[s]["final_val_bpb"] for s in sh], dtype=np.float64)
        y = np.array([a0_sums[s]["final_val_bpb"] for s in sh], dtype=np.float64)
        delta = float((y - x).mean())
        pv = pairing_variance_check(x, y)
        val_pairing_audit[arm] = pv
        vr_s = f"{pv['var_ratio']:.3f}" if pv["var_ratio"] is not None else "n<2"
        cr_s = f"{pv['corr']:+.3f}" if pv["corr"] is not None else "n<2"
        print(f"{arm:25s} | {len(vals):2d} | {vals.mean():12.6f} | {sd_s:8s} | {delta:+14.6f} | {vr_s:18s} | {cr_s:7s} | {sha_s}")

    # 2. Primary Factual Metric: Unseen-subtracted Net Effect (fact x seed bootstrap) + Raw
    print("\n[2] PRIMARY FACTUAL METRIC: Unseen-Subtracted Net Effect [(arm-A0)_bin - (arm-A0)_0x] (fact x seed 95% bootstrap CI, * = excludes 0)")
    arm_boot = {}
    fact_pairing_audit = {}
    for fmt in ("near", "far"):
        print(f"\n  Format: {fmt.upper()}")
        hdr = f"  {'Arm':25s} | {'S':2s} | {'med(7-25x) Net [95%CI]':26s} | {'high(26+x) Net [95%CI]':26s} | {'low(1-6x) Net [95%CI]':26s} | {'0x Raw Shift [95%CI]':26s}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for arm in ALL_ARMS[1:]:
            if not items[arm]:
                continue
            if arm not in arm_boot:
                sh, d_lp, d_t1, l_lp, r_lp = build_diff_matrices(items[arm], items["A0_baseline"], prompt_kind=args.prompt_kind)
                if not sh:
                    continue
                arm_boot[arm] = bootstrap_net_and_spec(d_lp, n_boot=args.boot)
                arm_boot[arm]["raw_top1_delta"] = {
                    f"{cf}_{cb}": float(d_t1[(cf, cb)].mean())
                    for cf in ("near", "far") for cb in ACTUAL_BIN_ORDER if (cf, cb) in d_t1
                }
                # Pairing variance check on near med & near high (both seed-level and fact-level)
                fact_pairing_audit[arm] = {}
                for cf in ("near", "far"):
                    for cb in ("med_actual(7-25x)", "high_actual(26+x)"):
                        lx, rx = l_lp[(cf, cb)], r_lp[(cf, cb)]  # [S, N]
                        fact_pairing_audit[arm][f"{cf}_{cb}_seed_level"] = pairing_variance_check(lx.mean(axis=1), rx.mean(axis=1))
                        fact_pairing_audit[arm][f"{cf}_{cb}_fact_level"] = pairing_variance_check(lx.mean(axis=0), rx.mean(axis=0))
            b = arm_boot[arm]
            print(
                f"  {arm:25s} | {b['n_seeds']:2d} | "
                f"{fmt_ci(b['net'][fmt]['med_actual(7-25x)']):26s} | "
                f"{fmt_ci(b['net'][fmt]['high_actual(26+x)']):26s} | "
                f"{fmt_ci(b['net'][fmt]['low_actual(1-6x)']):26s} | "
                f"{fmt_ci(b['raw'][fmt]['0x']):26s}"
            )

    # 3. Specificity Test: Near Net - Far Net (PRIMARY = med, SECONDARY = high)
    print("\n[3] SPECIFICITY TEST: Near_Net - Far_Net (Format x Arm Interaction | PRIMARY: med, SECONDARY: high)")
    shdr = f"  {'Arm / Contrast':30s} | {'S':2s} | {'PRIMARY med(7-25x) [95%CI]':26s} | {'SECONDARY high(26+x) [95%CI]':28s} | {'low(1-6x) [95%CI]':26s}"
    print(shdr)
    print("  " + "-" * (len(shdr) - 2))
    for arm in ALL_ARMS[1:]:
        if arm not in arm_boot:
            continue
        b = arm_boot[arm]
        sp = b["specificity"]
        print(
            f"  {arm:30s} | {b['n_seeds']:2d} | "
            f"{fmt_ci(sp['med_actual(7-25x)']):26s} | "
            f"{fmt_ci(sp['high_actual(26+x)']):28s} | "
            f"{fmt_ci(sp['low_actual(1-6x)']):26s}"
        )

    contrast_boot = {}
    for label, lhs, rhs in [
        ("A3 - A2 (conv learned-rand)", "A3_learned_conv", "A2_frozen_random_conv"),
        ("B3 - B2 (noconv learned-rand)", "B3_learned_noconv", "B2_frozen_random_noconv"),
        ("A3 - B3 (learned conv-noconv)", "A3_learned_conv", "B3_learned_noconv"),
        ("A3 - C3 (pure temporal k4-k1)", "A3_learned_conv", "C3_learned_conv_k1"),
        ("C3 - B3 (non-temporal k1-nc)", "C3_learned_conv_k1", "B3_learned_noconv"),
    ]:
        if not items[lhs] or not items[rhs]:
            continue
        sh, d_lp, d_t1, _, _ = build_diff_matrices(items[lhs], items[rhs], prompt_kind=args.prompt_kind)
        if not sh:
            continue
        cb = bootstrap_net_and_spec(d_lp, n_boot=args.boot)
        cb["raw_top1_delta"] = {
            f"{cf}_{cbn}": float(d_t1[(cf, cbn)].mean())
            for cf in ("near", "far") for cbn in ACTUAL_BIN_ORDER if (cf, cbn) in d_t1
        }
        contrast_boot[label] = cb
        sp = cb["specificity"]
        print(
            f"  {label:30s} | {cb['n_seeds']:2d} | "
            f"{fmt_ci(sp['med_actual(7-25x)']):26s} | "
            f"{fmt_ci(sp['high_actual(26+x)']):28s} | "
            f"{fmt_ci(sp['low_actual(1-6x)']):26s}"
        )

    print("\n  Direct Contrast Net Effects (NEAR):")
    for label, cb in contrast_boot.items():
        print(
            f"    {label:30s} | med: {fmt_ci(cb['net']['near']['med_actual(7-25x)'])} | "
            f"high: {fmt_ci(cb['net']['near']['high_actual(26+x)'])} | "
            f"low: {fmt_ci(cb['net']['near']['low_actual(1-6x)'])}"
        )

    # 4. Pairing Variance Reduction Audit
    print("\n[4] PAIRING VARIANCE REDUCTION AUDIT (VarRatio = Var(paired) / [Var(X)+Var(A0)]; < 1.0 means pairing reduces variance)")
    print(f"  {'Arm':25s} | {'val_bpb Seed VR (r)':20s} | {'near_med Seed VR (r)':20s} | {'near_med Fact VR (r)':20s} | {'near_hi Fact VR (r)':20s}")
    print("  " + "-" * 116)
    def fmt_vr(pv):
        if not pv or pv["var_ratio"] is None:
            return "n<2"
        return f"{pv['var_ratio']:.3f} ({pv['corr']:+.2f})"
    for arm in ALL_ARMS[1:]:
        if arm not in fact_pairing_audit:
            continue
        fa = fact_pairing_audit[arm]
        print(
            f"  {arm:25s} | {fmt_vr(val_pairing_audit.get(arm)):20s} | "
            f"{fmt_vr(fa['near_med_actual(7-25x)_seed_level']):20s} | "
            f"{fmt_vr(fa['near_med_actual(7-25x)_fact_level']):20s} | "
            f"{fmt_vr(fa['near_high_actual(26+x)_fact_level']):20s}"
        )

    print("\n[5] NOTE ON SECONDARY / EXPLORATORY DIAGNOSTICS:")
    print("  - Section 6.3 post-hoc gate suppression / clamping is demoted to secondary exploratory evidence")
    print("    (co-adapted model OOD intervention; does not equate to from-scratch ablation contribution).")
    print("  - Conv (A) vs No-Conv (B) includes an optimizer confounder: zero-init value_proj.weight (2D) uses Muon")
    print("    (wd=0.945, Polar Express) in both A & B, while zero-init short_conv.conv.weight (3D) uses AdamW (wd=0.0) in A only.")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "val_pairing_audit": val_pairing_audit,
            "arm_boot": arm_boot,
            "contrast_boot": contrast_boot,
            "fact_pairing_audit": fact_pairing_audit,
        }, indent=2), encoding="utf-8")
        print(f"\nSaved v5 analysis JSON to: {out_p.resolve()}")


if __name__ == "__main__":
    main()
