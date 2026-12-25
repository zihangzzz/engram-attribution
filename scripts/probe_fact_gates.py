"""
Post-hoc mechanistic probe: compare Engram context-aware gate alpha_t and output norm
on `exact` vs `paraphrase` factual prompts at the exact answer-prediction position.

Zero training cost; read-only on saved checkpoints (does not touch nanochat/engram.py).
Tests the hypothesis that when suffix 2-grams match between exact ("Birth city of {E} is")
and paraphrase ("Native city of {E} is") prompts, paraphrase recall failure on small
backbones is driven by the backbone's context-aware gate alpha_t failing to open (or
failing to align hidden state h_t with k_t) rather than missing hash-table retrieval.
"""

import argparse
import json
import math
import os
from collections import defaultdict
from contextlib import contextmanager

import torch

from nanochat.checkpoint_manager import load_checkpoint
from nanochat.common import compute_init, compute_cleanup, get_base_dir
from nanochat.facts import load_facts_manifest, actual_exposure_bin
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer


@contextmanager
def capture_engram_gates(model: GPT):
    """Temporarily wrap EngramLayer.forward to record per-token gate [B, T] and output L2 norm [B, T]."""
    captured = {}  # lid -> {"gate": Tensor[B, T], "out_norm": Tensor[B, T]}
    if model.engram is None:
        yield captured
        return

    originals = {}
    for lid, mod in model.engram.layers_module.items():
        originals[lid] = mod.forward

        def _make_wrapped(m, layer_key):
            def _fwd(hidden_states, embeddings):
                e_t = embeddings.flatten(start_dim=-2)
                k_t = m.key_proj(e_t)
                v_t = m.value_proj(e_t)
                h = hidden_states.to(k_t.dtype)
                gate = (m.q_norm(h) * m.k_norm(k_t)).sum(dim=-1) / math.sqrt(m.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gate = gate.sigmoid().unsqueeze(-1)  # [B, T, 1]
                v_gated = gate * v_t
                if m.short_conv is not None:
                    y = m.short_conv(m.short_conv_norm(v_gated)) + v_gated
                else:
                    y = v_gated
                captured[layer_key] = {
                    "gate": gate.squeeze(-1).detach().float().cpu(),
                    "out_norm": y.detach().float().norm(dim=-1).cpu(),
                    "v_norm": v_t.detach().float().norm(dim=-1).cpu(),
                }
                return y.to(hidden_states.dtype)
            return _fwd

        mod.forward = _make_wrapped(mod, lid)

    try:
        yield captured
    finally:
        for lid, orig_fn in originals.items():
            model.engram.layers_module[lid].forward = orig_fn


@torch.no_grad()
def probe_fact_gates(model: GPT, tokenizer, manifest: dict, device: torch.device, actual_exposures: dict, allow_nominal_fallback: bool = False, batch_size: int = 32):
    assert model.engram is not None, "Checkpoint has no Engram module!"
    model.eval()
    bos_id = tokenizer.get_bos_token_id()
    facts = manifest["facts"]
    layer_ids = list(model.engram.layers_module.keys())

    has_actual = bool(actual_exposures)
    if not has_actual and not allow_nominal_fallback:
        raise RuntimeError("Missing fact_exposures in checkpoint metadata! Pass --allow-nominal-fallback only for explicit legacy checks.")

    per_item = {"exact": [], "paraphrase": []}
    for prompt_kind, prompt_key in [("exact", "eval_exact_prompt"), ("paraphrase", "eval_paraphrase_prompt")]:
        encoded = []
        for f in facts:
            fid = int(f["fact_id"])
            ids = tokenizer.encode(f[prompt_key], prepend=bos_id)
            if has_actual:
                aexp = int(actual_exposures.get(str(fid), actual_exposures.get(fid, 0)))
            else:
                aexp = int(f["train_reps"])
            encoded.append((fid, f["format"], f["tier"], actual_exposure_bin(aexp), aexp, ids))

        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            max_len = max(max(len(x[5]) for x in chunk), 2)
            input_ids = torch.full((len(chunk), max_len), bos_id, dtype=torch.long, device=device)
            last_pos = []
            for b_idx, row in enumerate(chunk):
                ids = row[5]
                input_ids[b_idx, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                last_pos.append(len(ids) - 1)

            with capture_engram_gates(model) as cap:
                _ = model(input_ids)

            for b_idx, (fid, fmt, tier, abin, aexp, _ids) in enumerate(chunk):
                pos = last_pos[b_idx]
                layers_rec = {}
                for lid in layer_ids:
                    layers_rec[lid] = {
                        "gate": round(float(cap[lid]["gate"][b_idx, pos].item()), 6),
                        "out_norm": round(float(cap[lid]["out_norm"][b_idx, pos].item()), 6),
                        "v_norm": round(float(cap[lid]["v_norm"][b_idx, pos].item()), 6),
                    }
                per_item[prompt_kind].append({
                    "fact_id": fid,
                    "format": fmt,
                    "tier": tier,
                    "actual_bin": abin,
                    "actual_exp": aexp,
                    "layers": layers_rec,
                })

    # Aggregate means by (layer, format, actual_bin) for exact, paraphrase, and exact - paraphrase
    summary = {}
    ex_by_fid = {it["fact_id"]: it for it in per_item["exact"]}
    pa_by_fid = {it["fact_id"]: it for it in per_item["paraphrase"]}
    for lid in layer_ids:
        summary[lid] = {}
        for fmt in ("near", "far"):
            summary[lid][fmt] = {}
            buckets = defaultdict(list)
            for fid, ex in ex_by_fid.items():
                if ex["format"] != fmt:
                    continue
                pa = pa_by_fid[fid]
                buckets[ex["actual_bin"]].append((ex["layers"][lid], pa["layers"][lid]))
            for abin, pairs in buckets.items():
                n = len(pairs)
                ex_g = sum(p[0]["gate"] for p in pairs) / n
                pa_g = sum(p[1]["gate"] for p in pairs) / n
                ex_on = sum(p[0]["out_norm"] for p in pairs) / n
                pa_on = sum(p[1]["out_norm"] for p in pairs) / n
                ex_vn = sum(p[0]["v_norm"] for p in pairs) / n
                pa_vn = sum(p[1]["v_norm"] for p in pairs) / n
                summary[lid][fmt][abin] = {
                    "n": n,
                    "gate_exact": round(ex_g, 5),
                    "gate_paraphrase": round(pa_g, 5),
                    "gate_diff_exact_minus_para": round(ex_g - pa_g, 5),
                    "out_norm_exact": round(ex_on, 5),
                    "out_norm_paraphrase": round(pa_on, 5),
                    "v_norm_exact": round(ex_vn, 5),
                    "v_norm_paraphrase": round(pa_vn, 5),
                }
    return summary, per_item


def main():
    parser = argparse.ArgumentParser(description="Probe Engram gate alpha_t on exact vs paraphrase factual prompts")
    parser.add_argument("--model-tag", type=str, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--fact-manifest", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--allow-nominal-fallback", action="store_true")
    args = parser.parse_args()

    _, _, _, _, device = compute_init("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = get_base_dir()
    ckpt_dir = os.path.join(base_dir, "base_checkpoints", args.model_tag)
    tokenizer = get_tokenizer()
    manifest = load_facts_manifest(args.fact_manifest)

    model_data, _, meta_data = load_checkpoint(ckpt_dir, args.step, device, load_optimizer=False, rank=0)
    cfg_dict = dict(meta_data["model_config"])
    if "engram_layer_ids" in cfg_dict:
        cfg_dict["engram_layer_ids"] = tuple(cfg_dict["engram_layer_ids"])
    cfg = GPTConfig(**cfg_dict)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    model.init_weights()
    model.attach_engram(tokenizer=tokenizer, base_dir=base_dir, seed=meta_data["user_config"].get("seed", 42))
    model.load_state_dict(model_data, strict=True, assign=True)

    actual_exp = meta_data.get("fact_exposures", {})
    summary, items = probe_fact_gates(model, tokenizer, manifest, device, actual_exp, allow_nominal_fallback=args.allow_nominal_fallback)

    out = {
        "model_tag": args.model_tag,
        "step": args.step,
        "depth": cfg.n_layer,
        "engram_mode": cfg.engram_mode,
        "engram_use_conv": cfg.engram_use_conv,
        "engram_kernel_size": cfg.engram_kernel_size,
        "exposure_source": "actual_from_meta" if bool(actual_exp) else "nominal_fallback",
        "summary": summary,
        "per_item": items,
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(summary, indent=2))
    compute_cleanup()


if __name__ == "__main__":
    main()
