"""
Offline CPU-only Engram hash collision diagnostic (Pre-Registration v4).

Measures exact hash collision load on the d4 training token budget (ClimbMix shards)
without running any GPU training:
  1. For each (depth, table_ratio) configuration — d4 @ {0.35, 1.0, 4.0, 16.0},
     plus d6 @ 0.35 and d8 @ 0.35 for ladder reference — computes exact prime row counts
     per head and exact per-row collision statistics over canonicalized 2-grams and 3-grams:
       - distinct n-grams per row (mean, median, p95, max)
       - high-frequency n-grams per row (freq >= 64 and freq >= 1000 in corpus)
       - corpus token occurrences per row
  2. For all 400 synthetic facts in facts_manifest.json (split by near vs far),
     computes exact row indices landed in by each fact's 2-gram and 3-gram at:
       - answer_pos: exact eval prompt final position (where gold answer is predicted)
       - entity_tail_pos: entity's final rare BPE token position
     and reports exact collisions with corpus distinct n-grams, high-frequency n-grams
     (freq >= 64 matching high-tier facts, and freq >= 1000), colliding corpus token mass,
     and clean-head rate (fraction of heads with 0 high-freq collisions).
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch

from nanochat.common import get_base_dir
from nanochat.dataset import list_parquet_files
from nanochat.engram import NgramHashMapping, build_canonical_collapse_map
from nanochat.facts import load_facts_manifest
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer


CONFIG_SPECS = [
    # (label, depth, ratio, layers, n_embed_per_ngram, n_head_per_ngram)
    ("d4@0.35", 4, 0.35, (1, 2), 128, 4),
    ("d4@1.00", 4, 1.00, (1, 2), 128, 4),
    ("d4@4.00", 4, 4.00, (1, 2), 128, 4),
    ("d4@16.0", 4, 16.0, (1, 2), 128, 4),
    ("d6@0.35", 6, 0.35, (1, 3), 192, 6),
    ("d8@0.35", 8, 0.35, (1, 4), 256, 8),
]


def resolve_vocab_per_ngram(depth: int, ratio: float, layers: Tuple[int, ...], n_embed: int, vocab_size: int) -> Tuple[int, int]:
    """Exact replica of scripts/base_train.py lines 150-166."""
    base_dim = depth * 64
    head_dim = 128
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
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
    backbone_params = tmp.num_scaling_params()["transformer_matrices"]
    denom = len(layers) * 2 * n_embed  # 2 orders: {2, 3}-grams
    resolved = max(64, int(round((ratio * backbone_params) / denom)))
    return resolved, backbone_params


def collect_canonical_corpus_stream(
    tokenizer,
    cmap: np.ndarray,
    target_tokens: int,
    seq_len: int = 2048,
    num_threads: int = 4,
) -> np.ndarray:
    """
    Tokenize ClimbMix training shards on CPU up to `target_tokens` (exact d4 budget),
    prepending BOS to each document and mapping to canonical token IDs (uint16).
    Returns a 2D array of shape [num_rows, seq_len] matching Engram's row-level padding.
    """
    parquet_paths = list_parquet_files(warn_on_legacy=False)[:-1]  # train shards only
    assert len(parquet_paths) > 0, "No train parquet shards found!"
    bos_id = tokenizer.get_bos_token_id()
    num_rows = target_tokens // seq_len
    total_needed = num_rows * seq_len
    buf = np.empty(total_needed, dtype=np.uint16)
    pos = 0

    for fp in parquet_paths:
        if pos >= total_needed:
            break
        pf = pq.ParquetFile(fp)
        for rg_idx in range(pf.num_row_groups):
            if pos >= total_needed:
                break
            texts = pf.read_row_group(rg_idx).column("text").to_pylist()
            encoded = tokenizer.encode(texts, prepend=bos_id, num_threads=num_threads)
            # Flatten doc tokens into canonical uint16
            flat = [t for doc in encoded for t in doc]
            arr = cmap[np.asarray(flat, dtype=np.int64)].astype(np.uint16, copy=False)
            take = min(len(arr), total_needed - pos)
            buf[pos:pos + take] = arr[:take]
            pos += take

    if pos < total_needed:
        num_rows = pos // seq_len
        buf = buf[: num_rows * seq_len]
    return buf.reshape(num_rows, seq_len)


def extract_unique_ngrams(rows_u16: np.ndarray, pad_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract exact unique canonical 2-grams and 3-grams and their token frequencies.
    Uses 16-bit packing (lossless since compressed_vocab_size < 32768 < 65536):
      2-gram key: (c_{t-1} << 16) | c_t
      3-gram key: (c_{t-2} << 32) | (c_{t-1} << 16) | c_t
    """
    R, T = rows_u16.shape
    c0 = rows_u16.astype(np.int64)

    # Shift 1 (pad first column of each row with pad_id, exact match to hash_layer_torch)
    c1 = np.empty_like(c0)
    c1[:, 0] = pad_id
    c1[:, 1:] = c0[:, :-1]

    keys2 = (c1 << 16) | c0
    uniq2, cnt2 = np.unique(keys2.ravel(), return_counts=True)
    del keys2

    # Shift 2
    c2 = np.empty_like(c0)
    c2[:, :2] = pad_id
    c2[:, 2:] = c0[:, :-2]

    keys3 = (c2 << 32) | (c1 << 16) | c0
    del c0, c1, c2
    uniq3, cnt3 = np.unique(keys3.ravel(), return_counts=True)
    del keys3

    return uniq2, cnt2, uniq3, cnt3


def extract_fact_ngrams(manifest: dict, tokenizer, cmap: np.ndarray, pad_id: int) -> List[dict]:
    """
    For each of the 400 facts, extract exact canonical 2-gram & 3-gram keys at:
      - answer_pos: last token of eval_exact_prompt (where gold answer is predicted)
      - entity_tail_pos: position of entity's final rare token inside eval_exact_prompt
    """
    bos_id = tokenizer.get_bos_token_id()
    records = []
    for f in manifest["facts"]:
        prompt = f["eval_exact_prompt"]
        entity = f["entity"]
        raw_ids = [bos_id] + tokenizer.encode(prompt)
        c_ids = [int(cmap[tid]) for tid in raw_ids]

        # Locate entity_last_token_id inside raw_ids (matching facts.py)
        pos_char = prompt.find(entity)
        prefix_with_entity = prompt[: pos_char + len(entity)]
        ent_len = len(tokenizer.encode(prefix_with_entity))
        ent_idx = ent_len  # +1 for BOS, -1 for 0-based => ent_len
        assert raw_ids[ent_idx] == f["entity_last_token_id"], f"Entity tail mismatch for fact {f['fact_id']}"
        ans_idx = len(c_ids) - 1

        def pack_at(idx: int) -> Tuple[Tuple[int, int], Tuple[int, int, int]]:
            t0 = c_ids[idx]
            t1 = c_ids[idx - 1] if idx >= 1 else pad_id
            t2 = c_ids[idx - 2] if idx >= 2 else pad_id
            return (t1, t0), (t2, t1, t0)

        ans_2g, ans_3g = pack_at(ans_idx)
        ent_2g, ent_3g = pack_at(ent_idx)

        records.append({
            "fact_id": f["fact_id"],
            "tier": f["tier"],
            "format": f["format"],
            "entity": entity,
            "entity_last_token_text": f["entity_last_token_text"],
            "ans_2g": ans_2g,
            "ans_3g": ans_3g,
            "ent_2g": ent_2g,
            "ent_3g": ent_3g,
        })
    return records


def analyze_config(
    label: str,
    depth: int,
    ratio: float,
    layers: Tuple[int, ...],
    n_embed: int,
    n_head: int,
    vocab_size: int,
    n_compressed: int,
    pad_id: int,
    uniq2: np.ndarray,
    cnt2: np.ndarray,
    uniq3: np.ndarray,
    cnt3: np.ndarray,
    fact_records: List[dict],
) -> dict:
    resolved_vocab, backbone_params = resolve_vocab_per_ngram(depth, ratio, layers, n_embed, vocab_size)
    hm = NgramHashMapping(
        layer_ids=layers,
        max_ngram_size=3,
        engram_vocab_per_ngram=resolved_vocab,
        n_head_per_ngram=n_head,
        compressed_vocab_size=n_compressed,
        compressed_pad_id=pad_id,
        seed=0,
    )

    # Unpack canonical tokens for vectorized exact hashing
    u2_c0 = uniq2 & 0xFFFF
    u2_c1 = (uniq2 >> 16) & 0xFFFF
    u3_c0 = uniq3 & 0xFFFF
    u3_c1 = (uniq3 >> 16) & 0xFFFF
    u3_c2 = (uniq3 >> 32) & 0xFFFF

    hi64_2 = (cnt2 >= 64).astype(np.int64)
    hi1k_2 = (cnt2 >= 1000).astype(np.int64)
    hi64_3 = (cnt3 >= 64).astype(np.int64)
    hi1k_3 = (cnt3 >= 1000).astype(np.int64)

    # Pre-build fact token arrays (400 facts)
    n_facts = len(fact_records)
    ans2_c1 = np.array([r["ans_2g"][0] for r in fact_records], dtype=np.int64)
    ans2_c0 = np.array([r["ans_2g"][1] for r in fact_records], dtype=np.int64)
    ans3_c2 = np.array([r["ans_3g"][0] for r in fact_records], dtype=np.int64)
    ans3_c1 = np.array([r["ans_3g"][1] for r in fact_records], dtype=np.int64)
    ans3_c0 = np.array([r["ans_3g"][2] for r in fact_records], dtype=np.int64)

    ent2_c1 = np.array([r["ent_2g"][0] for r in fact_records], dtype=np.int64)
    ent2_c0 = np.array([r["ent_2g"][1] for r in fact_records], dtype=np.int64)
    ent3_c2 = np.array([r["ent_3g"][0] for r in fact_records], dtype=np.int64)
    ent3_c1 = np.array([r["ent_3g"][1] for r in fact_records], dtype=np.int64)
    ent3_c0 = np.array([r["ent_3g"][2] for r in fact_records], dtype=np.int64)

    near_mask = np.array([r["format"] == "near" for r in fact_records], dtype=bool)
    far_mask = ~near_mask

    # Compute exact padded table params
    embed_per_head = n_embed // n_head
    total_table_params = 0
    for lid in layers:
        total_N = sum(hm.slots_per_layer(lid))
        padded_N = ((total_N + 63) // 64) * 64
        total_table_params += padded_N * embed_per_head

    order_global = {2: [], 3: []}
    # Per-fact accumulators across all (layer, head) for each (pos, order):
    # shape [n_facts, num_total_heads_for_order]
    n_tot_heads = len(layers) * n_head
    fact_metrics = {}
    for pos_name in ("ans", "ent"):
        for order in (2, 3):
            fact_metrics[(pos_name, order)] = {
                "rows": np.empty((n_facts, n_tot_heads), dtype=np.int64),
                "distinct": np.empty((n_facts, n_tot_heads), dtype=np.int64),
                "hi64": np.empty((n_facts, n_tot_heads), dtype=np.int64),
                "hi1k": np.empty((n_facts, n_tot_heads), dtype=np.int64),
                "toks": np.empty((n_facts, n_tot_heads), dtype=np.int64),
                "inter_fact": np.empty((n_facts, n_tot_heads), dtype=np.int64),
            }

    all_primes = []
    head_col = 0
    for lid in layers:
        m = hm.layer_multipliers[lid]
        mix2 = np.bitwise_xor(u2_c0 * m[0], u2_c1 * m[1])
        mix3 = np.bitwise_xor(np.bitwise_xor(u3_c0 * m[0], u3_c1 * m[1]), u3_c2 * m[2])

        f_mix = {
            ("ans", 2): np.bitwise_xor(ans2_c0 * m[0], ans2_c1 * m[1]),
            ("ans", 3): np.bitwise_xor(np.bitwise_xor(ans3_c0 * m[0], ans3_c1 * m[1]), ans3_c2 * m[2]),
            ("ent", 2): np.bitwise_xor(ent2_c0 * m[0], ent2_c1 * m[1]),
            ("ent", 3): np.bitwise_xor(np.bitwise_xor(ent3_c0 * m[0], ent3_c1 * m[1]), ent3_c2 * m[2]),
        }

        for h_idx in range(n_head):
            for order, mix, cnt, hi64, hi1k in (
                (2, mix2, cnt2, hi64_2, hi1k_2),
                (3, mix3, cnt3, hi64_3, hi1k_3),
            ):
                p = int(hm.head_primes[lid][order - 2][h_idx])
                all_primes.append(p)
                h_vals = mix % p
                row_distinct = np.bincount(h_vals, minlength=p)
                row_hi64 = np.bincount(h_vals, weights=hi64, minlength=p).astype(np.int64)
                row_hi1k = np.bincount(h_vals, weights=hi1k, minlength=p).astype(np.int64)
                row_toks = np.bincount(h_vals, weights=cnt, minlength=p).astype(np.int64)

                order_global[order].append({
                    "layer": lid,
                    "head": h_idx,
                    "prime_rows": p,
                    "mean_distinct_per_row": float(row_distinct.mean()),
                    "median_distinct_per_row": float(np.median(row_distinct)),
                    "p95_distinct_per_row": float(np.percentile(row_distinct, 95)),
                    "max_distinct_per_row": int(row_distinct.max()),
                    "empty_row_frac": float((row_distinct == 0).mean()),
                    "mean_hi64_per_row": float(row_hi64.mean()),
                    "mean_hi1k_per_row": float(row_hi1k.mean()),
                    "mean_toks_per_row": float(row_toks.mean()),
                })

                for pos_name in ("ans", "ent"):
                    f_rows = f_mix[(pos_name, order)] % p
                    fm = fact_metrics[(pos_name, order)]
                    fm["rows"][:, head_col] = f_rows
                    fm["distinct"][:, head_col] = row_distinct[f_rows]
                    fm["hi64"][:, head_col] = row_hi64[f_rows]
                    fm["hi1k"][:, head_col] = row_hi1k[f_rows]
                    fm["toks"][:, head_col] = row_toks[f_rows]
                    # Count how many OTHER facts (out of 400) collide on the exact same row in this head
                    f_counts = np.bincount(f_rows, minlength=p)
                    fm["inter_fact"][:, head_col] = f_counts[f_rows] - 1
            head_col += 1

    # Summarize global stats per order
    global_summary = {}
    for order in (2, 3):
        hs = order_global[order]
        global_summary[f"{order}gram"] = {
            "mean_prime_rows": float(np.mean([h["prime_rows"] for h in hs])),
            "mean_distinct_per_row": float(np.mean([h["mean_distinct_per_row"] for h in hs])),
            "median_distinct_per_row": float(np.mean([h["median_distinct_per_row"] for h in hs])),
            "p95_distinct_per_row": float(np.mean([h["p95_distinct_per_row"] for h in hs])),
            "max_distinct_per_row": int(np.max([h["max_distinct_per_row"] for h in hs])),
            "empty_row_frac": float(np.mean([h["empty_row_frac"] for h in hs])),
            "mean_hi64_per_row": float(np.mean([h["mean_hi64_per_row"] for h in hs])),
            "mean_hi1k_per_row": float(np.mean([h["mean_hi1k_per_row"] for h in hs])),
            "mean_toks_per_row": float(np.mean([h["mean_toks_per_row"] for h in hs])),
        }

    # Summarize fact collision stats by (pos_name, order, format)
    fact_summary = {}
    for pos_name in ("ans", "ent"):
        fact_summary[pos_name] = {}
        for order in (2, 3):
            fm = fact_metrics[(pos_name, order)]
            order_dict = {}
            for fmt_name, mask in (("near", near_mask), ("far", far_mask)):
                dist_m = fm["distinct"][mask]     # [200, n_tot_heads]
                hi64_m = fm["hi64"][mask]
                hi1k_m = fm["hi1k"][mask]
                toks_m = fm["toks"][mask]
                ifac_m = fm["inter_fact"][mask]
                # Signal-to-noise token share for a high-tier fact (~57 actual exposures)
                snr_per_head = 57.0 / (57.0 + toks_m.astype(np.float64))
                order_dict[fmt_name] = {
                    "mean_distinct_in_row": float(dist_m.mean()),
                    "min_head_distinct_mean": float(dist_m.min(axis=1).mean()),
                    "mean_hi64_in_row": float(hi64_m.mean()),
                    "min_head_hi64_mean": float(hi64_m.min(axis=1).mean()),
                    "mean_hi1k_in_row": float(hi1k_m.mean()),
                    "min_head_hi1k_mean": float(hi1k_m.min(axis=1).mean()),
                    "clean_head_frac_hi64": float((hi64_m == 0).mean()),
                    "clean_head_frac_hi1k": float((hi1k_m == 0).mean()),
                    "any_clean_head_frac_hi64": float((hi64_m == 0).any(axis=1).mean()),
                    "any_clean_head_frac_hi1k": float((hi1k_m == 0).any(axis=1).mean()),
                    "mean_colliding_corpus_toks": float(toks_m.mean()),
                    "min_head_colliding_toks_mean": float(toks_m.min(axis=1).mean()),
                    "high_fact_tok_share_mean": float(snr_per_head.mean()),
                    "high_fact_tok_share_best_head": float(snr_per_head.max(axis=1).mean()),
                    "mean_inter_fact_collisions_per_head": float(ifac_m.mean()),
                }
            fact_summary[pos_name][f"{order}gram"] = order_dict

    # Save first 5 near + 5 far fact sample row assignments for inspection
    sample_facts = []
    for idx in [0, 2, 4, 1, 3, 5]:
        r = fact_records[idx]
        sample_facts.append({
            "fact_id": r["fact_id"],
            "format": r["format"],
            "tier": r["tier"],
            "entity": r["entity"],
            "ans_2g_rows": fact_metrics[("ans", 2)]["rows"][idx].tolist(),
            "ans_2g_hi64": fact_metrics[("ans", 2)]["hi64"][idx].tolist(),
            "ans_3g_rows": fact_metrics[("ans", 3)]["rows"][idx].tolist(),
            "ans_3g_hi64": fact_metrics[("ans", 3)]["hi64"][idx].tolist(),
            "ent_2g_rows": fact_metrics[("ent", 2)]["rows"][idx].tolist(),
            "ent_2g_hi64": fact_metrics[("ent", 2)]["hi64"][idx].tolist(),
            "ent_3g_rows": fact_metrics[("ent", 3)]["rows"][idx].tolist(),
            "ent_3g_hi64": fact_metrics[("ent", 3)]["hi64"][idx].tolist(),
        })

    return {
        "label": label,
        "depth": depth,
        "target_ratio": ratio,
        "realized_ratio": round(total_table_params / backbone_params, 4),
        "backbone_params": backbone_params,
        "total_table_params": total_table_params,
        "layers": list(layers),
        "n_embed_per_ngram": n_embed,
        "n_head_per_ngram": n_head,
        "engram_vocab_per_ngram": resolved_vocab,
        "prime_range": [int(min(all_primes)), int(max(all_primes))],
        "global": global_summary,
        "facts": fact_summary,
        "sample_facts": sample_facts,
    }


def main():
    parser = argparse.ArgumentParser(description="Offline CPU Engram hash collision diagnostic")
    parser.add_argument("--target-tokens", type=int, default=138_412_032, help="Number of training tokens to analyze (default: exact d4 budget)")
    parser.add_argument("--threads", type=int, default=4, help="Tokenizer CPU threads (kept modest to avoid GPU dataloader contention)")
    parser.add_argument("--out", type=str, default="bench_results/collision_diagnostics.json")
    args = parser.parse_args()

    t0 = time.time()
    base_dir = get_base_dir()
    tokenizer = get_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    cmap_path = os.path.join(base_dir, "tokenizer", "engram_canonical_map.pkl")
    cmap, n_compressed = build_canonical_collapse_map(tokenizer, vocab_size=vocab_size, save_path=cmap_path)
    pad_id = int(cmap[0])
    print(f"[1/4] Tokenizer vocab={vocab_size:,} -> canonical vocab={n_compressed:,} (pad_id={pad_id})")

    t1 = time.time()
    rows_u16 = collect_canonical_corpus_stream(tokenizer, cmap, target_tokens=args.target_tokens, num_threads=args.threads)
    n_toks = int(rows_u16.size)
    print(f"[2/4] Tokenized {n_toks:,} tokens ({rows_u16.shape[0]:,} x {rows_u16.shape[1]}) in {time.time() - t1:.1f}s")

    t2 = time.time()
    uniq2, cnt2, uniq3, cnt3 = extract_unique_ngrams(rows_u16, pad_id=pad_id)
    del rows_u16
    corpus_stats = {
        "tokens_analyzed": n_toks,
        "unique_2grams": int(len(uniq2)),
        "unique_2grams_ge64": int((cnt2 >= 64).sum()),
        "unique_2grams_ge1000": int((cnt2 >= 1000).sum()),
        "unique_3grams": int(len(uniq3)),
        "unique_3grams_ge64": int((cnt3 >= 64).sum()),
        "unique_3grams_ge1000": int((cnt3 >= 1000).sum()),
    }
    print(
        f"[3/4] Extracted unique n-grams in {time.time() - t2:.1f}s | "
        f"2-grams: {corpus_stats['unique_2grams']:,} (>=64: {corpus_stats['unique_2grams_ge64']:,}, >=1k: {corpus_stats['unique_2grams_ge1000']:,}) | "
        f"3-grams: {corpus_stats['unique_3grams']:,} (>=64: {corpus_stats['unique_3grams_ge64']:,}, >=1k: {corpus_stats['unique_3grams_ge1000']:,})"
    )

    manifest = load_facts_manifest(os.path.join(base_dir, "facts_manifest.json"))
    fact_records = extract_fact_ngrams(manifest, tokenizer, cmap, pad_id=pad_id)

    t3 = time.time()
    results = []
    for label, depth, ratio, layers, n_embed, n_head in CONFIG_SPECS:
        res = analyze_config(
            label, depth, ratio, layers, n_embed, n_head,
            vocab_size, n_compressed, pad_id,
            uniq2, cnt2, uniq3, cnt3, fact_records,
        )
        results.append(res)
    print(f"[4/4] Computed exact hash collision diagnostics for {len(results)} configs in {time.time() - t3:.1f}s (total {time.time() - t0:.1f}s)\n")

    # Pretty print summary tables
    print("=" * 124)
    print(f"GLOBAL HASH COLLISION LOAD ON EXACT d4 CORPUS ({n_toks:,} tokens)")
    print("=" * 124)
    hdr = (
        f"{'Config':8s} | {'Rows/Hd':8s} | {'TblParams':10s} | {'RealR':6s} | "
        f"{'2g Dist/Row':11s} | {'2g >=64/R':9s} | {'2g >=1k/R':9s} | "
        f"{'3g Dist/Row':11s} | {'3g >=64/R':9s} | {'3g >=1k/R':9s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        g2 = r["global"]["2gram"]
        g3 = r["global"]["3gram"]
        print(
            f"{r['label']:8s} | {r['engram_vocab_per_ngram']:8,d} | {r['total_table_params']:10,d} | {r['realized_ratio']:6.2f} | "
            f"{g2['mean_distinct_per_row']:11.1f} | {g2['mean_hi64_per_row']:9.2f} | {g2['mean_hi1k_per_row']:9.3f} | "
            f"{g3['mean_distinct_per_row']:11.1f} | {g3['mean_hi64_per_row']:9.2f} | {g3['mean_hi1k_per_row']:9.3f}"
        )

    print("\n" + "=" * 124)
    print("FACT ENTITY N-GRAM COLLISIONS (NEAR Answer Position vs Entity-Tail Position | high-tier fact = ~57 exposures)")
    print("=" * 124)
    fhdr = (
        f"{'Config':8s} | {'Pos/Fmt/Ord':14s} | {'Dist/Row':9s} | {'Hi>=64/Row':10s} | {'Hi>=1k/Row':10s} | "
        f"{'CleanHd(>=64)':13s} | {'AnyClean(>=64)':14s} | {'CollToks/Row':12s} | {'57x BestHd SNR':14s}"
    )
    print(fhdr)
    print("-" * len(fhdr))
    for pos_name, fmt_name, order in (
        ("ans", "near", "2gram"),
        ("ans", "near", "3gram"),
        ("ent", "near", "2gram"),
        ("ent", "far", "2gram"),
        ("ans", "far", "2gram"),
    ):
        tag = f"{pos_name}/{fmt_name}/{order[:2]}"
        for r in results:
            m = r["facts"][pos_name][order][fmt_name]
            print(
                f"{r['label']:8s} | {tag:14s} | {m['mean_distinct_in_row']:9.1f} | "
                f"{m['mean_hi64_in_row']:10.2f} | {m['mean_hi1k_in_row']:10.3f} | "
                f"{m['clean_head_frac_hi64']*100:12.1f}% | {m['any_clean_head_frac_hi64']*100:13.1f}% | "
                f"{m['mean_colliding_corpus_toks']:12.0f} | {m['high_fact_tok_share_best_head']*100:13.2f}%"
            )
        print("-" * len(fhdr))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus": corpus_stats,
        "configs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved detailed diagnostics to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
