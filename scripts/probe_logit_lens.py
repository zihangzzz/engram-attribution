"""
Post-training mechanistic diagnostics for Engram ablation checkpoints:
  1. LogitLens layer-wise KL(p_final || p_layer) curve (DeepSeek §6.1 / User as Engram).
  2. Post-hoc Engram suppression val_bpb delta (DeepSeek §6.3).
  3. Constant gate-clamp probe (arXiv:2605.13179): replace learned sigmoid gate with
     constant g in {0.0, 0.1, 0.5, 1.0} and measure val_bpb shift.

Works on both local 4060 Ti checkpoints and H100 d12 checkpoints.
"""

import argparse
import json
import math
import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from nanochat.common import compute_init, compute_cleanup, get_base_dir, COMPUTE_DTYPE
from nanochat.checkpoint_manager import load_checkpoint
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.gpt import GPT, GPTConfig, norm
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_tokenizer, get_token_bytes


@torch.no_grad()
def compute_logit_lens_kl(model: GPT, batches: list[torch.Tensor]) -> list[float]:
    """Compute mean KL(p_final || p_layer) at every layer output (0..n_layer-1)."""
    n_layer = model.config.n_layer
    kl_sums = [0.0 for _ in range(n_layer)]
    total_tokens = 0
    softcap = 15.0

    for idx in batches:
        B, T = idx.shape
        cos_sin = model.cos[:, :T], model.sin[:, :T]
        x = norm(model.transformer.wte(idx).to(COMPUTE_DTYPE))
        gate = model.smear_lambda.to(x.dtype) * torch.sigmoid(model.smear_gate(x[:, 1:, :24]))
        x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        x0 = x
        backout_layer = n_layer // 2
        x_backout = None
        compressed_ids = model.engram.compress_ids(idx) if (model.engram is not None and not model.engram_suppress) else None

        layer_hiddens = []
        for i, block in enumerate(model.transformer.h):
            x = model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0
            ve = model.value_embeds[str(i)](idx).to(x.dtype) if str(i) in model.value_embeds else None
            x = block(
                x, ve, cos_sin, model.window_sizes[i], None,
                engram_set=model.engram, compressed_ids=compressed_ids,
                engram_suppress=model.engram_suppress,
            )
            layer_hiddens.append(x)
            if i == backout_layer:
                x_backout = x

        x_final = x - model.backout_lambda.to(x.dtype) * x_backout if x_backout is not None else x
        final_logits = model.lm_head(norm(x_final))[..., :model.config.vocab_size].float()
        final_logits = softcap * torch.tanh(final_logits / softcap)
        log_p_final = F.log_softmax(final_logits, dim=-1)
        p_final = log_p_final.exp()

        for i, h in enumerate(layer_hiddens):
            logits_i = model.lm_head(norm(h))[..., :model.config.vocab_size].float()
            logits_i = softcap * torch.tanh(logits_i / softcap)
            log_p_i = F.log_softmax(logits_i, dim=-1)
            # KL(p_final || p_i) = sum p_final * (log_p_final - log_p_i)
            kl = (p_final * (log_p_final - log_p_i)).sum(dim=-1).sum().item()
            kl_sums[i] += kl

        total_tokens += B * T

    return [s / max(total_tokens, 1) for s in kl_sums]


@contextmanager
def clamp_engram_gate(model: GPT, value: float):
    """Temporarily patch EngramLayer.forward to use a constant scalar gate value."""
    if model.engram is None:
        yield
        return
    originals = {}
    for lid, layer_mod in model.engram.layers_module.items():
        originals[lid] = layer_mod.forward

        def _make_clamped(mod, g_val):
            def _fwd(hidden_states, embeddings):
                e_t = embeddings.flatten(start_dim=-2)
                v_t = mod.value_proj(e_t)
                v_gated = g_val * v_t
                if mod.short_conv is not None:
                    y = mod.short_conv(mod.short_conv_norm(v_gated)) + v_gated
                else:
                    y = v_gated
                return y.to(hidden_states.dtype)
            return _fwd

        layer_mod.forward = _make_clamped(layer_mod, value)
    try:
        yield
    finally:
        for lid, orig_fn in originals.items():
            model.engram.layers_module[lid].forward = orig_fn


def main():
    parser = argparse.ArgumentParser(description="Run LogitLens and gate-clamp probes on an Engram checkpoint")
    parser.add_argument("--model-tag", type=str, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--eval-steps", type=int, default=16)
    parser.add_argument("--logit-lens-batches", type=int, default=4)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    _, _, _, _, device = compute_init("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = get_base_dir()
    ckpt_dir = os.path.join(base_dir, "base_checkpoints", args.model_tag)
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device=device)

    model_data, _, meta_data = load_checkpoint(ckpt_dir, args.step, device, load_optimizer=False, rank=0)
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
    model.eval()

    build_val = lambda: tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device
    )

    val_bpb_normal = evaluate_bpb(model, build_val(), args.eval_steps, token_bytes)
    ll_loader = build_val()
    # IMPORTANT: dataloader reuses a persistent GPU buffer across yields; must .clone() each batch!
    batches = [next(ll_loader)[0].clone() for _ in range(args.logit_lens_batches)]
    kl_curve = compute_logit_lens_kl(model, batches)

    results = {
        "model_tag": args.model_tag,
        "step": args.step,
        "engram_mode": cfg.engram_mode,
        "engram_use_conv": cfg.engram_use_conv,
        "logit_lens_cloned_batches": True,
        "logit_lens_num_batches": len(batches),
        "val_bpb_normal": val_bpb_normal,
        "logit_lens_kl": kl_curve,
    }

    if model.engram is not None:
        model.engram_suppress = True
        results["val_bpb_suppressed"] = evaluate_bpb(model, build_val(), args.eval_steps, token_bytes)
        model.engram_suppress = False

        gate_sweep = {}
        for g_val in (0.0, 0.1, 0.5, 1.0):
            with clamp_engram_gate(model, g_val):
                gate_sweep[str(g_val)] = evaluate_bpb(model, build_val(), args.eval_steps, token_bytes)
        results["gate_clamp_val_bpb"] = gate_sweep

    print(json.dumps(results, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    compute_cleanup()


if __name__ == "__main__":
    main()
