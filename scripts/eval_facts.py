"""
Evaluate synthetic factual recall stratified by Format (near / far) x Actual Exposure Bin
(with per-fact gold_logprob + top1 saved for paired cross-arm / cross-seed CI analysis).

Primary metric: paired delta gold_logprob (arm - A0_baseline) per fact, averaged across
facts and seeds with 95% confidence intervals.
Secondary metric: paired delta top-1 accuracy.
"""

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from nanochat.common import compute_init, compute_cleanup, get_base_dir
from nanochat.checkpoint_manager import load_checkpoint
from nanochat.facts import load_facts_manifest, actual_exposure_bin
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer


ACTUAL_BIN_ORDER = ("high_actual(26+x)", "med_actual(7-25x)", "low_actual(1-6x)", "0x")
T_CRIT_95 = {1: float("nan"), 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}


def _t_crit(n: int) -> float:
    if n <= 1:
        return float("nan")
    if n in T_CRIT_95:
        return T_CRIT_95[n]
    return 1.96


def summarize_ci95(vals: List[float]) -> dict:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "ci95": 0.0}
    mean = sum(vals) / n
    if n < 2:
        return {"n": n, "mean": mean, "sd": 0.0, "ci95": 0.0}
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(var)
    ci95 = _t_crit(n) * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci95}


@torch.no_grad()
def evaluate_facts_on_model(
    model: GPT,
    tokenizer,
    manifest: dict,
    device: torch.device,
    batch_size: int = 32,
    actual_exposures: Optional[Dict[int, int]] = None,
    return_per_item: bool = False,
):
    """
    Evaluate all facts in manifest.
    Returns `summary` (or `(summary, per_item)` when `return_per_item=True`).
    `summary` includes both nominal tier grouping (`exact`/`paraphrase`) and actual exposure
    grouping (`by_actual_bin`).
    """
    model.eval()
    bos_id = tokenizer.get_bos_token_id()
    facts = manifest["facts"]

    # Default actual_exposures to nominal train_reps if not supplied
    exp_lookup: Dict[int, int] = {}
    for f in facts:
        fid = int(f["fact_id"])
        if actual_exposures is not None:
            exp_lookup[fid] = int(actual_exposures.get(fid, actual_exposures.get(str(fid), 0)))
        else:
            exp_lookup[fid] = int(f["train_reps"])

    results = {}
    by_actual = {}
    per_item = {"exact": [], "paraphrase": []}

    for prompt_kind, prompt_key in [("exact", "eval_exact_prompt"), ("paraphrase", "eval_paraphrase_prompt")]:
        stats = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0, "logprob_sum": 0.0, "mrr_sum": 0.0, "exp_sum": 0, "exp_min": 10**9, "exp_max": -1})
        actual_stats = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0, "logprob_sum": 0.0, "mrr_sum": 0.0, "exp_sum": 0, "exp_min": 10**9, "exp_max": -1})

        encoded_items = []
        for f in facts:
            ids = tokenizer.encode(f[prompt_key], prepend=bos_id)
            fmt = f.get("format", "far")
            fid = int(f["fact_id"])
            encoded_items.append((fid, fmt, f["tier"], exp_lookup[fid], ids, int(f["gold_token_id"])))

        for start in range(0, len(encoded_items), batch_size):
            chunk = encoded_items[start:start + batch_size]
            max_len = max(max(len(x[4]) for x in chunk), 2)
            input_ids = torch.full((len(chunk), max_len), bos_id, dtype=torch.long, device=device)
            last_positions = []
            for b_idx, (_fid, _fmt, _tier, _aexp, ids, _gold) in enumerate(chunk):
                input_ids[b_idx, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                last_positions.append(len(ids) - 1)

            logits = model(input_ids)
            for b_idx, (fid, fmt, tier, aexp, _ids, gold_tid) in enumerate(chunk):
                pos = last_positions[b_idx]
                row_logits = logits[b_idx, pos]
                log_probs = F.log_softmax(row_logits, dim=-1)
                gold_lp = float(log_probs[gold_tid].item())
                top5 = torch.topk(row_logits, k=5).indices.tolist()
                is_top1 = int(top5[0] == gold_tid)
                is_top5 = int(gold_tid in top5)
                gold_val = row_logits[gold_tid]
                rank = int((row_logits > gold_val).sum().item()) + 1
                abin = actual_exposure_bin(aexp)

                per_item[prompt_kind].append({
                    "fact_id": fid,
                    "format": fmt,
                    "tier": tier,
                    "actual_exposures": aexp,
                    "actual_bin": abin,
                    "gold_logprob": round(gold_lp, 6),
                    "top1": is_top1,
                    "top5": is_top5,
                    "rank": rank,
                })

                for group_fmt in (fmt, "all"):
                    for target_dict, bucket_key in ((stats, (group_fmt, tier)), (actual_stats, (group_fmt, abin))):
                        st = target_dict[bucket_key]
                        st["n"] += 1
                        st["top1"] += is_top1
                        st["top5"] += is_top5
                        st["logprob_sum"] += gold_lp
                        st["mrr_sum"] += 1.0 / rank
                        st["exp_sum"] += aexp
                        st["exp_min"] = min(st["exp_min"], aexp)
                        st["exp_max"] = max(st["exp_max"], aexp)

        def _pack(src_dict, key_order):
            out_fmt = {}
            for fmt in ("near", "far", "all"):
                tmap = {}
                for k in key_order:
                    if (fmt, k) not in src_dict:
                        continue
                    st = src_dict[(fmt, k)]
                    n = max(st["n"], 1)
                    tmap[k] = {
                        "n": st["n"],
                        "mean_actual_exposures": round(st["exp_sum"] / n, 2),
                        "actual_exposure_range": [st["exp_min"], st["exp_max"]],
                        "top1_acc": st["top1"] / n,
                        "top5_acc": st["top5"] / n,
                        "mean_gold_logprob": st["logprob_sum"] / n,
                        "mrr": st["mrr_sum"] / n,
                    }
                if tmap:
                    out_fmt[fmt] = tmap
            return out_fmt

        results[prompt_kind] = _pack(stats, ("high", "med", "low", "unseen"))
        by_actual[prompt_kind] = _pack(actual_stats, ACTUAL_BIN_ORDER)

    results["by_actual_bin"] = by_actual
    if return_per_item:
        return results, per_item
    return results


def compute_paired_fact_deltas(
    arm_items_by_seed: Dict[int, dict],
    base_items_by_seed: Dict[int, dict],
    prompt_kind: str = "exact",
    group_key: str = "actual_bin",
) -> dict:
    """
    Compute per-fact paired differences (arm - A0_baseline) on identical fact_ids & seeds.
    Primary metric: delta_gold_logprob (higher = better).
    Secondary metric: delta_top1.

    Reports TWO rigorous 95% CIs for every (format, exposure_bin):
      1. fact_paired_ci95: average delta_{i,s} across paired seeds for each fact i first,
         then take mean +- 95% CI across independent facts i (works even for n_seeds=1!).
      2. seed_paired_ci95: average delta_{i,s} across facts for each seed s first,
         then take mean +- 95% t-CI across seeds s (captures seed-to-seed variance for n_seeds>=2).
    """
    shared_seeds = sorted(set(arm_items_by_seed.keys()) & set(base_items_by_seed.keys()))
    if not shared_seeds:
        return {"shared_seeds": [], "groups": {}}

    # Index per seed: fact_id -> record
    # Collect per (fmt, bucket): fact_id -> list of deltas across seeds; seed -> list of deltas across facts
    fact_lp_deltas = defaultdict(lambda: defaultdict(list))
    fact_t1_deltas = defaultdict(lambda: defaultdict(list))
    seed_lp_deltas = defaultdict(lambda: defaultdict(list))
    seed_t1_deltas = defaultdict(lambda: defaultdict(list))
    exp_vals = defaultdict(list)

    for s in shared_seeds:
        a_map = {int(r["fact_id"]): r for r in arm_items_by_seed[s][prompt_kind]}
        b_map = {int(r["fact_id"]): r for r in base_items_by_seed[s][prompt_kind]}
        for fid, ra in a_map.items():
            if fid not in b_map:
                continue
            rb = b_map[fid]
            dlp = float(ra["gold_logprob"]) - float(rb["gold_logprob"])
            dt1 = float(ra["top1"]) - float(rb["top1"])
            fmt = ra["format"]
            bucket = ra.get(group_key, ra["tier"])
            for gfmt in (fmt, "all"):
                gk = (gfmt, bucket)
                fact_lp_deltas[gk][fid].append(dlp)
                fact_t1_deltas[gk][fid].append(dt1)
                seed_lp_deltas[gk][s].append(dlp)
                seed_t1_deltas[gk][s].append(dt1)
                if s == shared_seeds[0]:
                    exp_vals[gk].append(int(ra.get("actual_exposures", 0)))

    bucket_order = ACTUAL_BIN_ORDER if group_key == "actual_bin" else ("high", "med", "low", "unseen")
    groups = {}
    for fmt in ("near", "far", "all"):
        bmap = {}
        for bucket in bucket_order:
            gk = (fmt, bucket)
            if gk not in fact_lp_deltas:
                continue
            per_fact_lp = [sum(v) / len(v) for v in fact_lp_deltas[gk].values()]
            per_fact_t1 = [sum(v) / len(v) for v in fact_t1_deltas[gk].values()]
            per_seed_lp = [sum(seed_lp_deltas[gk][s]) / len(seed_lp_deltas[gk][s]) for s in shared_seeds]
            per_seed_t1 = [sum(seed_t1_deltas[gk][s]) / len(seed_t1_deltas[gk][s]) for s in shared_seeds]
            exps = exp_vals[gk]
            bmap[bucket] = {
                "n_facts": len(per_fact_lp),
                "n_seeds": len(shared_seeds),
                "mean_actual_exposures": round(sum(exps) / max(len(exps), 1), 2),
                "actual_exposure_range": [min(exps), max(exps)] if exps else [0, 0],
                "delta_logprob_fact_ci": summarize_ci95(per_fact_lp),
                "delta_logprob_seed_ci": summarize_ci95(per_seed_lp),
                "delta_top1_fact_ci": summarize_ci95(per_fact_t1),
                "delta_top1_seed_ci": summarize_ci95(per_seed_t1),
            }
        if bmap:
            groups[fmt] = bmap

    return {"shared_seeds": shared_seeds, "prompt_kind": prompt_kind, "group_key": group_key, "groups": groups}


def format_fact_eval_lines(fact_eval_normal: dict) -> list[str]:
    lines = []
    by_actual = fact_eval_normal.get("by_actual_bin", {})
    for pkind in ("exact", "paraphrase"):
        src = by_actual.get(pkind) or fact_eval_normal.get(pkind, {})
        order = ACTUAL_BIN_ORDER if pkind in by_actual else ("high", "med", "low", "unseen")
        for fmt in ("near", "far"):
            tmap = src.get(fmt, {})
            if not tmap:
                continue
            row_s = " | ".join(
                f"{k}[avg={tmap[k]['mean_actual_exposures']:.1f}]: lp={tmap[k]['mean_gold_logprob']:.2f} top1={tmap[k]['top1_acc']:.3f}"
                for k in order if k in tmap
            )
            lines.append(f"Fact eval [{pkind:10s} | {fmt:4s}]: {row_s}")
    return lines


def main():
    parser = argparse.ArgumentParser(description="Evaluate synthetic factual recall by format x actual exposure bin")
    parser.add_argument("--model-tag", type=str, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--engram-suppress", action="store_true")
    parser.add_argument("--actual-docs-injected", type=int, default=-1, help="reconstruct exact per-fact exposures for this many injected docs")
    parser.add_argument("--est-rgs", type=int, default=291, help="est_total_rgs used during training schedule")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--out-items-json", type=str, default="")
    args = parser.parse_args()

    _, _, _, _, device = compute_init("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = get_base_dir()
    ckpt_dir = os.path.join(base_dir, "base_checkpoints", args.model_tag)
    tokenizer = get_tokenizer()
    manifest = load_facts_manifest(args.manifest)

    actual_exposures = None
    if args.actual_docs_injected >= 0:
        from nanochat.facts import FactInjectionSchedule
        sched = FactInjectionSchedule(manifest, est_total_rgs=args.est_rgs, seed=2026)
        actual_exposures = sched.exposures_for_total_docs(args.actual_docs_injected)

    model_data, _, meta_data = load_checkpoint(ckpt_dir, args.step, device, load_optimizer=False, rank=0)
    if actual_exposures is None and meta_data.get("fact_exposures"):
        actual_exposures = {int(k): int(v) for k, v in meta_data["fact_exposures"].items()}

    cfg_dict = dict(meta_data["model_config"])
    if "engram_layer_ids" in cfg_dict:
        cfg_dict["engram_layer_ids"] = tuple(cfg_dict["engram_layer_ids"])
    cfg = GPTConfig(**cfg_dict)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    model.init_weights()
    if cfg.engram_mode != "none":
        model.attach_engram(tokenizer=tokenizer, base_dir=base_dir, seed=meta_data["user_config"].get("seed", 42))
    model.load_state_dict(model_data, strict=True, assign=True)

    summary_normal, items_normal = evaluate_facts_on_model(
        model, tokenizer, manifest, device, batch_size=args.batch_size,
        actual_exposures=actual_exposures, return_per_item=True,
    )
    out = {
        "model_tag": args.model_tag,
        "step": args.step,
        "engram_mode": cfg.engram_mode,
        "engram_use_conv": cfg.engram_use_conv,
        "normal": summary_normal,
    }

    if args.engram_suppress and model.engram is not None:
        model.engram_suppress = True
        out["suppressed"] = evaluate_facts_on_model(
            model, tokenizer, manifest, device, batch_size=args.batch_size,
            actual_exposures=actual_exposures, return_per_item=False,
        )
        model.engram_suppress = False

    for line in format_fact_eval_lines(out["normal"]):
        print(line)
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    if args.out_items_json:
        os.makedirs(os.path.dirname(args.out_items_json) or ".", exist_ok=True)
        with open(args.out_items_json, "w", encoding="utf-8") as f:
            json.dump(items_normal, f)
    compute_cleanup()


if __name__ == "__main__":
    main()
