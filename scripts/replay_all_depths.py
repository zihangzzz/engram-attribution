"""
Parameterized exact 4-depth packed-stream exposure & per-fact hash collision replay (CPU-only).

Covers d4, d6, d8, d12 using the exact CLOUD_PRESETS (including d12's 32 x 8 gradient accumulation),
strictly excluding the final unused prefetch batch from supervised counts while also checking the
post-prefetch registered count against saved facts_items.json.

Memory-safe exact collision replay:
  Streams canonicalized packed tokens (uint16) to a temporary memmap file (< 2.7 GB on disk even for
  d12's 1.32B tokens), then uses exact 16-way key partitioning to compute exact N-gram frequencies,
  exact `freq >= 64` hot-collider counts, and exact
  weighted foreign token collision load per fact, per ratio, per layer, per N-gram order, and per head.
"""

import argparse
import collections
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("NANOCHAT_BASE_DIR", str(REPO_ROOT.parent / ".cache" / "nanochat"))

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as loader
from nanochat.engram import NgramHashMapping, build_canonical_collapse_map
from nanochat.facts import FactInjectionSchedule, actual_exposure_bin
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer
from scripts.run_cloud_ladder import CLOUD_PRESETS

DEPTH_RATIOS = {
    4:  [0.35, 1.0, 4.0, 16.0],
    6:  [0.35, 8.0],
    8:  [0.35, 4.0],
    12: [2.0],
}

REF_FACTS_ITEMS = {
    4:  "ladder_results/d4_cloud/d4_A0_baseline_s42_facts_items.json",
    6:  "ladder_results/d6/d6_A0_baseline_s42_facts_items.json",
    8:  "ladder_results/d8/d8_A0_baseline_s42_facts_items.json",
    12: "ladder_results/d12/d12_A0_baseline_s42_facts_items.json",
}


def resolve_engram_vocab_per_ngram(depth: int, table_ratio: float, vocab_size: int) -> tuple[int, int]:
    """Exact mirror of base_train.py resolved_engram_vocab calculation."""
    preset = CLOUD_PRESETS[depth]
    layer_ids = tuple(int(x) for x in preset["layers"].split(","))
    base_dim = depth * 64
    model_dim = ((base_dim + 128 - 1) // 128) * 128
    num_heads = model_dim // 128
    cfg = GPTConfig(
        sequence_len=2048,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern="L",
    )
    with torch.device("meta"):
        tmp = GPT(cfg)
    backbone_params = int(tmp.num_scaling_params()["transformer_matrices"])
    denom = len(layer_ids) * 2 * int(preset["n_embed"])
    resolved = max(64, int(round((float(table_ratio) * backbone_params) / denom)))
    return resolved, backbone_params


def compute_exact_collisions_from_memmap(
    packed_mm: np.memmap,
    depth: int,
    ratios: list[float],
    facts: list[dict],
    tok,
    can: np.ndarray,
    n_compressed: int,
    bos: int,
    n_buckets: int = 16,
) -> dict:
    """
    Exact streaming collision replay over packed canonical tokens [N_rows, 2048] using 16-way
    partitioning by key % n_buckets. Zero approximation; peak RAM < 1.5 GB even for d12 (1.32B toks).
    """
    preset = CLOUD_PRESETS[depth]
    layer_ids = tuple(int(x) for x in preset["layers"].split(","))
    n_head = int(preset["n_head"])
    vocab_size = tok.get_vocab_size()
    pad_c = int(can[0])

    # Precompute exact answer-position suffix 3-grams (canonical) for ALL 400 facts (both near & far)
    # Order matches engram.py: shift 0 = last prompt token (c_t), shift 1 = c_{t-1}, shift 2 = c_{t-2}
    q_exact = np.empty((len(facts), 3), dtype=np.int64)
    q_para = np.empty((len(facts), 3), dtype=np.int64)
    for i, f in enumerate(facts):
        ex = tok.encode(f["eval_exact_prompt"], prepend=bos)
        pa = tok.encode(f["eval_paraphrase_prompt"], prepend=bos)
        q_exact[i] = [can[ex[-1]], can[ex[-2]], can[ex[-3]]]
        q_para[i] = [can[pa[-1]], can[pa[-2]], can[pa[-3]]]

    near_idx = np.array([i for i, f in enumerate(facts) if f["format"] == "near"], dtype=np.int64)
    far_idx = np.array([i for i, f in enumerate(facts) if f["format"] == "far"], dtype=np.int64)

    # Prebuild NgramHashMapping for every table ratio
    hash_maps = {}
    resolved_vocabs = {}
    for r in ratios:
        ev, bp = resolve_engram_vocab_per_ngram(depth, r, vocab_size)
        resolved_vocabs[str(r)] = {"engram_vocab_per_ngram": ev, "backbone_params": bp}
        hash_maps[r] = NgramHashMapping(
            layer_ids=layer_ids,
            max_ngram_size=3,
            engram_vocab_per_ngram=ev,
            n_head_per_ngram=n_head,
            compressed_vocab_size=n_compressed,
            compressed_pad_id=pad_c,
            seed=0,
        )

    N_rows, T = packed_mm.shape
    chunk_rows = 4096  # ~8.4M tokens/chunk -> fast vectorized extraction, tiny RAM

    out_by_order = {}
    for k in (2, 3):
        t_k0 = time.time()
        # Precompute query packed uint64 keys for exact prompts (shift 0 in bits 0..15, shift 1 in 16..31, ...)
        q_keys = np.zeros(len(facts), dtype=np.uint64)
        for j in range(k):
            q_keys |= (q_exact[:, j].astype(np.uint64) << np.uint64(16 * j))

        # Per (ratio, layer, head) accumulators over all 400 facts:
        #   - foreign_hot_ge64: number of distinct foreign N-grams (freq >= 64) colliding into fact's slot
        #   - foreign_unique:   number of distinct foreign N-grams (freq >= 1) colliding into fact's slot
        #   - foreign_tok_hits: total corpus token occurrences landing in fact's slot (excluding own key)
        n_total_heads = len(layer_ids) * n_head
        acc = {}
        query_slots = {}
        for r in ratios:
            hp = hash_maps[r]
            q_sl = np.empty((n_total_heads, len(facts)), dtype=np.int64)
            h_idx = 0
            for lid in layer_ids:
                coeff = hp.layer_multipliers[lid][:k]
                u = np.bitwise_xor.reduce(q_exact[:, :k] * coeff[None, :], axis=1)
                for p in hp.head_primes[lid][k - 2]:
                    q_sl[h_idx] = u % p
                    h_idx += 1
            query_slots[r] = q_sl
            acc[r] = {
                "foreign_hot_ge64": np.zeros((n_total_heads, len(facts)), dtype=np.int64),
                "foreign_unique": np.zeros((n_total_heads, len(facts)), dtype=np.int64),
                "foreign_tok_hits": np.zeros((n_total_heads, len(facts)), dtype=np.int64),
            }

        own_key_freq = np.zeros(len(facts), dtype=np.int64)
        total_unique = 0
        total_hot_ge64 = 0
        mask_mod = np.uint64(n_buckets - 1)

        # Exact 16-bucket pass over memmap (exact frequency of every N-gram in bucket b)
        for b in range(n_buckets):
            bucket_parts = []
            for r0 in range(0, N_rows, chunk_rows):
                block = np.asarray(packed_mm[r0:r0 + chunk_rows], dtype=np.uint64)  # [C, T]
                keys = block.copy()
                for shift in range(1, k):
                    keys[:, shift:] |= (block[:, :-shift] << np.uint64(16 * shift))
                    keys[:, :shift] |= (np.uint64(pad_c) << np.uint64(16 * shift))
                flat = keys.ravel()
                sel = flat[(flat & mask_mod) == np.uint64(b)]
                if sel.size:
                    bucket_parts.append(sel)

            if not bucket_parts:
                continue
            arr = np.concatenate(bucket_parts)
            del bucket_parts
            arr.sort()
            cuts = np.flatnonzero(arr[1:] != arr[:-1]) + 1
            ix = np.empty(cuts.size + 2, dtype=np.int64)
            ix[0] = 0
            ix[1:-1] = cuts
            ix[-1] = arr.size
            uniq_keys = arr[ix[:-1]]
            freqs = np.diff(ix)
            del arr, cuts, ix

            total_unique += int(uniq_keys.size)
            hot_mask = freqs >= 64
            total_hot_ge64 += int(hot_mask.sum())

            # Record own_key_freq for any fact whose query key falls in bucket b
            q_in_b = np.flatnonzero((q_keys & mask_mod) == np.uint64(b))
            if q_in_b.size:
                pos = np.searchsorted(uniq_keys, q_keys[q_in_b])
                valid = (pos < uniq_keys.size) & (uniq_keys[np.minimum(pos, uniq_keys.size - 1)] == q_keys[q_in_b])
                own_key_freq[q_in_b[valid]] = freqs[pos[valid]]

            # Decode canonical tokens [U, k] once for all unique keys in bucket b
            toks_all = np.stack([((uniq_keys >> np.uint64(16 * j)) & np.uint64(65535)).astype(np.int64) for j in range(k)], axis=1)
            hot_idx = np.flatnonzero(hot_mask)
            toks_hot = toks_all[hot_idx]

            # Accumulate exact slot collisions for every ratio, layer, head
            for r in ratios:
                hp = hash_maps[r]
                q_sl = query_slots[r]
                a = acc[r]
                h_idx = 0
                for lid in layer_ids:
                    coeff = hp.layer_multipliers[lid][:k]
                    mix_all = np.bitwise_xor.reduce(toks_all * coeff[None, :], axis=1)
                    mix_hot = mix_all[hot_idx]
                    for p in hp.head_primes[lid][k - 2]:
                        slots_all = mix_all % p
                        slots_hot = mix_hot % p
                        qs = q_sl[h_idx]
                        a["foreign_unique"][h_idx] += np.bincount(slots_all, minlength=p)[qs]
                        a["foreign_tok_hits"][h_idx] += np.bincount(slots_all, weights=freqs, minlength=p)[qs].astype(np.int64)
                        if slots_hot.size:
                            a["foreign_hot_ge64"][h_idx] += np.bincount(slots_hot, minlength=p)[qs]
                        h_idx += 1
            del uniq_keys, freqs, toks_all, toks_hot

        # Subtract self-key contribution from every head (self key appears once in uniq_keys if own_key_freq > 0)
        self_present = (own_key_freq > 0).astype(np.int64)
        self_hot = (own_key_freq >= 64).astype(np.int64)

        ratio_summaries = {}
        per_fact_collisions = {}
        for r in ratios:
            a = acc[r]
            f_hot = a["foreign_hot_ge64"] - self_hot[None, :]
            f_uniq = a["foreign_unique"] - self_present[None, :]
            f_toks = a["foreign_tok_hits"] - own_key_freq[None, :]
            assert (f_hot >= 0).all() and (f_uniq >= 0).all() and (f_toks >= 0).all(), "Negative foreign count bug!"

            def _subset_summary(idxs):
                fh = f_hot[:, idxs]
                fu = f_uniq[:, idxs]
                ft = f_toks[:, idxs]
                clean = (fh == 0)
                return {
                    "n_facts": int(len(idxs)),
                    "head_clean_ge64_rate": round(float(clean.mean()), 6),
                    "any_head_clean_ge64_rate": round(float(clean.any(axis=0).mean()), 6),
                    "all_heads_clean_ge64_rate": round(float(clean.all(axis=0).mean()), 6),
                    "mean_clean_heads_out_of": [round(float(clean.sum(axis=0).mean()), 3), int(n_total_heads)],
                    "mean_foreign_hot_ge64_per_head": round(float(fh.mean()), 3),
                    "median_foreign_hot_ge64_per_head": round(float(np.median(fh)), 3),
                    "mean_foreign_unique_per_head": round(float(fu.mean()), 3),
                    "mean_foreign_token_hits_per_head": round(float(ft.mean()), 2),
                    "median_foreign_token_hits_per_head": round(float(np.median(ft)), 2),
                    "own_key_ge64_count": int(self_hot[idxs].sum()),
                }

            ratio_summaries[str(r)] = {
                "near": _subset_summary(near_idx),
                "far": _subset_summary(far_idx),
                "all": _subset_summary(np.arange(len(facts))),
            }
            per_fact_collisions[str(r)] = [
                {
                    "fact_id": i,
                    "format": facts[i]["format"],
                    "tier": facts[i]["tier"],
                    "own_key_freq": int(own_key_freq[i]),
                    "clean_heads_ge64": int((f_hot[:, i] == 0).sum()),
                    "total_heads": int(n_total_heads),
                    "mean_foreign_hot_ge64": round(float(f_hot[:, i].mean()), 3),
                    "mean_foreign_unique": round(float(f_uniq[:, i].mean()), 3),
                    "mean_foreign_tok_hits": round(float(f_toks[:, i].mean()), 2),
                }
                for i in range(len(facts))
            ]

        dt_k = time.time() - t_k0
        print(
            f"  [d{depth} k={k}] unique={total_unique:,}, hot>=64={total_hot_ge64:,} ({dt_k:.1f}s) | "
            + " | ".join(
                f"r={r}: near_clean={ratio_summaries[str(r)]['near']['head_clean_ge64_rate']:.5f}/any={ratio_summaries[str(r)]['near']['any_head_clean_ge64_rate']:.4f}"
                for r in ratios
            ),
            flush=True,
        )
        out_by_order[str(k)] = {
            "unique_ngrams": total_unique,
            "hot_ge64_ngrams": total_hot_ge64,
            "ratios": ratio_summaries,
            "per_fact": per_fact_collisions,
        }

    return {
        "depth": depth,
        "layer_ids": list(layer_ids),
        "n_head_per_ngram": n_head,
        "resolved_vocabs": resolved_vocabs,
        "by_order": out_by_order,
    }


def replay_depth(depth: int, out_dir: Path, scratch_dir: Path, skip_collisions: bool = False) -> dict:
    t0 = time.time()
    preset = CLOUD_PRESETS[depth]
    B = int(preset["device_bs"])
    T = 2048
    total_bs = int(preset["total_bs"])
    steps = int(preset["expected_iters"])
    expected_tokens = int(preset["expected_tokens"])
    tokens_per_micro = B * T
    assert total_bs % tokens_per_micro == 0
    grad_accum = total_bs // tokens_per_micro
    total_micro = steps * grad_accum
    assert total_micro * tokens_per_micro == expected_tokens
    total_rows = total_micro * B
    est_rgs = max(1, int(round(expected_tokens / 476_000)))

    base_dir = Path(os.environ.get("NANOCHAT_BASE_DIR", str(REPO_ROOT.parent / ".cache" / "nanochat")))
    os.environ["NANOCHAT_BASE_DIR"] = str(base_dir)
    tok = get_tokenizer()
    bos = tok.get_bos_token_id()
    manifest = json.loads((base_dir / "facts_manifest.json").read_text(encoding="utf-8"))
    facts = manifest["facts"]
    can, n_comp = pickle.loads((base_dir / "tokenizer" / "engram_canonical_map.pkl").read_bytes())
    check_can, check_n = build_canonical_collapse_map(tok)
    assert np.array_equal(can, check_can) and n_comp == check_n

    # Build exact template pattern map (BOS + prefix + gold_token_id, excluding trailing period)
    patterns = collections.defaultdict(dict)
    for i, f in enumerate(facts):
        assert f["fact_id"] == i
        for j, s in enumerate(f["train_texts"]):
            ids = tok.encode(s, prepend=bos)
            assert ids[-2] == f["gold_token_id"], f"Gold token mismatch on fact {i} tpl {j}"
            patterns[len(ids) - 1][tuple(ids[:-1])] = (i, j)
    assert sum(len(v) for v in patterns.values()) == 800

    print(
        f"\n=== REPLAY d{depth} | steps={steps} | B={B} x grad_accum={grad_accum} "
        f"(micro={total_micro}, rows={total_rows:,}, tokens={expected_tokens:,}) | est_rgs={est_rgs} ===",
        flush=True,
    )

    schedule = FactInjectionSchedule(manifest, est_total_rgs=est_rgs, seed=2026)
    stats = {}
    L = loader(tok, B, T, "train", device="cpu", fact_schedule=schedule, fact_stats=stats)

    counts = np.zeros((400, 2), dtype=np.int64)
    steps_seen = [set() for _ in range(400)]
    row_fp = hashlib.sha256()

    mm_path = None
    packed_mm = None
    if not skip_collisions:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        mm_path = scratch_dir / f"packed_can_d{depth}.uint16.bin"
        packed_mm = np.memmap(mm_path, dtype=np.uint16, mode="w+", shape=(total_rows, T))

    state = None
    for mb in range(total_micro):
        x, y, state = next(L)
        x_np = x.numpy()
        y_np = y.numpy()
        rows = np.concatenate([x_np[:, :1], y_np], axis=1)  # [B, 2049]
        assert np.all(rows[:, 0] == bos)
        if packed_mm is not None:
            packed_mm[mb * B:(mb + 1) * B] = can[x_np].astype(np.uint16, copy=False)
        row_fp.update(rows.tobytes())

        rr, cc = np.where(rows == bos)
        step_idx = mb // grad_accum
        for r_i, c_i in zip(rr.tolist(), cc.tolist()):
            for length, pdict in patterns.items():
                if c_i + length > T + 1:
                    continue
                pair = pdict.get(tuple(rows[r_i, c_i:c_i + length].tolist()))
                if pair is not None:
                    fid, tpl_j = pair
                    counts[fid, tpl_j] += 1
                    steps_seen[fid].add(step_idx)
                    break

        if (mb + 1) % max(1, total_micro // 8) == 0 or (mb + 1) == total_micro:
            print(
                f"  [d{depth}] micro {mb+1}/{total_micro} ({(mb+1)/total_micro*100:5.1f}%) | "
                f"state={state} | reg_docs={stats.get('injected_docs', 0)} | sup_gold={int(counts.sum())}",
                flush=True,
            )

    if packed_mm is not None:
        packed_mm.flush()

    reg_before_prefetch = {i: int(stats.get("fact_exposures", {}).get(str(i), 0)) for i in range(400)}
    reg_docs_before = int(stats.get("injected_docs", 0))
    state_before_prefetch = dict(state)

    # Exact simulation of base_train.py's unused final prefetch batch before last_step eval/save
    _, _, state_after_prefetch = next(L)
    reg_after_prefetch = {i: int(stats.get("fact_exposures", {}).get(str(i), 0)) for i in range(400)}
    reg_docs_after = int(stats.get("injected_docs", 0))

    # Cross-check against synced reference facts_items.json if available
    ref_rel = REF_FACTS_ITEMS.get(depth)
    ref_check = {"ref_path": ref_rel, "available": False}
    if ref_rel and (REPO_ROOT / ref_rel).is_file():
        src_items = json.loads((REPO_ROOT / ref_rel).read_text(encoding="utf-8"))["exact"]
        by_fid = {int(x["fact_id"]): x for x in src_items}
        mismatches_after = sum(1 for i in range(400) if reg_after_prefetch[i] != int(by_fid[i]["actual_exposures"]))
        mismatches_before = sum(1 for i in range(400) if reg_before_prefetch[i] != int(by_fid[i]["actual_exposures"]))
        ref_check = {
            "ref_path": ref_rel,
            "available": True,
            "mismatches_vs_registered_after_prefetch": mismatches_after,
            "mismatches_vs_registered_before_prefetch": mismatches_before,
        }

    # Build per-fact exposure records preserving BOTH original and corrected bins
    per_fact_exp = []
    bin_changes = 0
    count_mismatches = 0
    for i, f in enumerate(facts):
        t0_c = int(counts[i, 0])
        t1_c = int(counts[i, 1])
        sup = t0_c + t1_c
        reg_a = reg_after_prefetch[i]
        reg_b = reg_before_prefetch[i]
        orig_bin = actual_exposure_bin(reg_a)
        corr_bin = actual_exposure_bin(sup)
        if orig_bin != corr_bin:
            bin_changes += 1
        if reg_a != sup:
            count_mismatches += 1
        per_fact_exp.append({
            "fact_id": i,
            "format": f["format"],
            "tier": f["tier"],
            "relation": f["relation"],
            "planned_reps": int(f["train_reps"]),
            "registered_before_prefetch": reg_b,
            "registered_after_prefetch": reg_a,
            "supervised_total": sup,
            "supervised_template0": t0_c,
            "supervised_template1": t1_c,
            "unique_optimizer_steps": len(steps_seen[i]),
            "original_bin": orig_bin,
            "corrected_bin": corr_bin,
            "bin_changed": (orig_bin != corr_bin),
        })

    # Tier x format summary
    group_summary = {}
    for tier in ("high", "med", "low", "unseen"):
        for fmt in ("near", "far"):
            sub = [r for r in per_fact_exp if r["tier"] == tier and r["format"] == fmt]
            group_summary[f"{tier}_{fmt}"] = {
                "n": len(sub),
                "registered_after_mean": round(float(np.mean([r["registered_after_prefetch"] for r in sub])), 3),
                "supervised_mean": round(float(np.mean([r["supervised_total"] for r in sub])), 3),
                "supervised_min": int(min(r["supervised_total"] for r in sub)),
                "supervised_max": int(max(r["supervised_total"] for r in sub)),
                "tpl0_mean": round(float(np.mean([r["supervised_template0"] for r in sub])), 3),
                "tpl1_mean": round(float(np.mean([r["supervised_template1"] for r in sub])), 3),
                "unique_steps_mean": round(float(np.mean([r["unique_optimizer_steps"] for r in sub])), 3),
                "bin_changed_count": sum(1 for r in sub if r["bin_changed"]),
            }

    collisions = None
    if packed_mm is not None:
        collisions = compute_exact_collisions_from_memmap(
            packed_mm=packed_mm,
            depth=depth,
            ratios=DEPTH_RATIOS[depth],
            facts=facts,
            tok=tok,
            can=can,
            n_compressed=n_comp,
            bos=bos,
        )
        del packed_mm
        if mm_path is not None and mm_path.exists():
            mm_path.unlink()

    elapsed = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "depth": depth,
        "steps": steps,
        "device_bs": B,
        "total_bs": total_bs,
        "grad_accum": grad_accum,
        "total_micro_batches": total_micro,
        "total_tokens": expected_tokens,
        "est_rgs": est_rgs,
        "packed_rows_sha256": row_fp.hexdigest(),
        "state_before_prefetch": state_before_prefetch,
        "state_after_prefetch": dict(state_after_prefetch),
        "scheduled_docs": int(schedule.total_scheduled),
        "registered_docs_before_prefetch": reg_docs_before,
        "registered_docs_after_prefetch": reg_docs_after,
        "supervised_gold_total": int(counts.sum()),
        "supervised_template_totals": [int(counts[:, 0].sum()), int(counts[:, 1].sum())],
        "facts_count_mismatch_vs_registered": count_mismatches,
        "facts_bin_changed": bin_changes,
        "planned_seen_with_zero_supervised": sum(1 for r in per_fact_exp if r["planned_reps"] > 0 and r["supervised_total"] == 0),
        "unseen_with_positive_supervised": sum(1 for r in per_fact_exp if r["planned_reps"] == 0 and r["supervised_total"] > 0),
        "reference_facts_items_check": ref_check,
        "group_summary": group_summary,
        "per_fact_exposures": per_fact_exp,
        "collisions_summary": (
            {
                "layer_ids": collisions["layer_ids"],
                "n_head_per_ngram": collisions["n_head_per_ngram"],
                "resolved_vocabs": collisions["resolved_vocabs"],
                "by_order": {
                    ok: {
                        "unique_ngrams": ov["unique_ngrams"],
                        "hot_ge64_ngrams": ov["hot_ge64_ngrams"],
                        "ratios": ov["ratios"],
                    }
                    for ok, ov in collisions["by_order"].items()
                },
            }
            if collisions
            else None
        ),
        "elapsed_sec": round(elapsed, 2),
    }

    out_path = out_dir / f"replay_d{depth}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if collisions is not None:
        pf_path = out_dir / f"collisions_d{depth}_per_fact.json"
        pf_path.write_text(
            json.dumps(
                {
                    "depth": depth,
                    "resolved_vocabs": collisions["resolved_vocabs"],
                    "by_order": {ok: ov["per_fact"] for ok, ov in collisions["by_order"].items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(
        f"[DONE d{depth}] in {elapsed:.1f}s | reg_after={reg_docs_after} | sup_gold={int(counts.sum())} "
        f"(tpl0={int(counts[:,0].sum())}, tpl1={int(counts[:,1].sum())}) | "
        f"mismatches={count_mismatches}/400 | bin_changed={bin_changes}/400 | saved={out_path}",
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Parameterized 4-depth exposure & collision replay")
    parser.add_argument("--depths", type=str, default="4,6,8,12")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "supplementary" / "exposure_collision_replay"))
    parser.add_argument("--scratch-dir", type=str, default=str(REPO_ROOT.parent / "tmp_replay_scratch"))
    parser.add_argument("--skip-collisions", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    scratch_dir = Path(args.scratch_dir)

    for d in depths:
        replay_depth(d, out_dir, scratch_dir, skip_collisions=args.skip_collisions)

    # P1-5: Always rebuild replay_all_depths_summary.json from ALL existing replay_d*.json files on disk
    summary = {}
    for d in (4, 6, 8, 12):
        rp = out_dir / f"replay_d{d}.json"
        if not rp.is_file():
            continue
        rep = json.loads(rp.read_text(encoding="utf-8"))
        summary[f"d{d}"] = {
            "total_tokens": rep["total_tokens"],
            "grad_accum": rep["grad_accum"],
            "est_rgs": rep["est_rgs"],
            "registered_docs_after_prefetch": rep["registered_docs_after_prefetch"],
            "supervised_gold_total": rep["supervised_gold_total"],
            "facts_count_mismatch": rep["facts_count_mismatch_vs_registered"],
            "facts_bin_changed": rep["facts_bin_changed"],
            "ref_check": rep["reference_facts_items_check"],
            "collisions_summary": rep["collisions_summary"],
        }
    (out_dir / "replay_all_depths_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Clean up empty scratch dir
    if scratch_dir.exists() and not any(scratch_dir.iterdir()):
        scratch_dir.rmdir()


if __name__ == "__main__":
    main()
