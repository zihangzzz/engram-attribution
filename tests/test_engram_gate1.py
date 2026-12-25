"""
Gate 1 unit tests for Engram ablation in nanochat.

Verifies every item on the Gate 1 checklist:
  1. Hash determinism & bit-for-bit parity between pure-PyTorch GPU/CPU hashing and
     DeepSeek's reference NumPy hashing (deepseek-ai/Engram/engram_demo_v1.py).
  2. Parameter count consistency across all arms (none, constant, frozen_random, learned)
     and both Jan-2026 (use_conv=True) and DeepSeek-V4.1 (use_conv=False) variants.
  3. Step-0 exact output identity: logits(Engram) == logits(Baseline) to 0.0 max diff
     for all modes and both use_conv=True / use_conv=False.
  4. Optimizer grouping invariants:
       - Backbone 2D matrices + Engram W_K/W_V -> Muon
       - Learned Engram tables -> AdamW, LR = embedding_lr * dmodel_scale * 5.0, WD = 0.0
       - Frozen Engram tables (frozen_random, constant) -> requires_grad=False AND absent
         from every optimizer param_group
       - Table row count padded to a multiple of 64 for multi-GPU ZeRO-2 reduce_scatter
  5. Multi-step training verification:
       - Frozen modes keep bit-for-bit identical table SHA-256 before and after N steps,
         grad is None, while W_V, W_K, and short_conv (when enabled) strictly update.
       - Learned mode strictly updates table SHA-256 AND W_V, W_K, short_conv.
       - Constant mode has identical rows within each head (zero n-gram identity) with
         non-zero norm matching frozen_random.
"""

import math
import pytest
import numpy as np
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.engram import NgramHashMapping


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_small_model(
    engram_mode: str = "none",
    engram_use_conv: bool = True,
    engram_layer_ids: tuple = (1, 3),
    seed: int = 42,
    vocab_size: int = 512,
    engram_vocab_per_ngram: int = 256,
):
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    cfg = GPTConfig(
        sequence_len=64,
        vocab_size=vocab_size,
        n_layer=4,
        n_head=4,
        n_kv_head=4,
        n_embd=128,
        window_pattern="L",
        engram_mode=engram_mode,
        engram_layer_ids=engram_layer_ids if engram_mode != "none" else (),
        engram_use_conv=engram_use_conv,
        engram_max_ngram_size=3,
        engram_vocab_per_ngram=engram_vocab_per_ngram,
        engram_n_head_per_ngram=4,
        engram_n_embed_per_ngram=64,
        engram_kernel_size=4,
        engram_hash_seed=0,
    )
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=DEVICE)
    model.init_weights()
    if engram_mode != "none":
        model.attach_engram(tokenizer=None, base_dir=None, seed=seed)
    return model


def test_hash_determinism_and_parity_with_numpy_reference():
    model = _build_small_model(engram_mode="learned", engram_layer_ids=(1, 3))
    engram = model.engram
    gen = torch.Generator(device=DEVICE).manual_seed(123)
    idx = torch.randint(0, 512, (3, 37), device=DEVICE, generator=gen, dtype=torch.long)

    comp = engram.compress_ids(idx)
    comp_np = comp.cpu().numpy()

    for lid in (1, 3):
        h_torch_1 = engram.hash_layer_torch(comp, lid)
        h_torch_2 = engram.hash_layer_torch(comp, lid)
        assert torch.equal(h_torch_1, h_torch_2), "Hash is not deterministic across identical calls"

        h_numpy = engram.hash_mapping.hash_layer_numpy(comp_np, lid)
        np.testing.assert_array_equal(
            h_torch_1.cpu().numpy(),
            h_numpy,
            err_msg=f"Pure-PyTorch hash diverged from NumPy reference on layer {lid}",
        )

    # Also test short sequences where T < max_ngram_size
    short_idx = torch.randint(0, 512, (2, 2), device=DEVICE, generator=gen, dtype=torch.long)
    short_comp = engram.compress_ids(short_idx)
    np.testing.assert_array_equal(
        engram.hash_layer_torch(short_comp, 1).cpu().numpy(),
        engram.hash_mapping.hash_layer_numpy(short_comp.cpu().numpy(), 1),
    )


@pytest.mark.parametrize("use_conv", [True, False])
def test_param_counts_and_padding_all_arms(use_conv):
    base = _build_small_model(engram_mode="none", engram_use_conv=use_conv)
    c_base = base.num_scaling_params()

    arms = {
        mode: _build_small_model(engram_mode=mode, engram_use_conv=use_conv)
        for mode in ("constant", "frozen_random", "learned")
    }
    counts = {mode: m.num_scaling_params() for mode, m in arms.items()}

    # All Engram arms must share identical backbone & total parameter counts
    for mode in ("constant", "frozen_random", "learned"):
        assert counts[mode]["transformer_matrices"] == c_base["transformer_matrices"]
        assert counts[mode]["total"] == counts["learned"]["total"]
        assert counts[mode]["engram_active_matrices"] == counts["learned"]["engram_active_matrices"]
        # Multi-GPU ZeRO-2 reduce_scatter padding check
        for tbl in arms[mode].engram.tables.values():
            assert tbl.embedding.weight.shape[0] % 64 == 0

    # Frozen arms must classify 100% of Engram tables as frozen; learned as trainable
    assert counts["learned"]["engram_tables_trainable"] > 0
    assert counts["learned"]["engram_tables_frozen"] == 0
    for frozen_mode in ("constant", "frozen_random"):
        assert counts[frozen_mode]["engram_tables_trainable"] == 0
        assert counts[frozen_mode]["engram_tables_frozen"] == counts["learned"]["engram_tables_trainable"]

    # Check conv removal actually removes 2 * (hidden_size * kernel_size) params
    if not use_conv:
        with_conv = _build_small_model(engram_mode="learned", engram_use_conv=True)
        diff = with_conv.num_scaling_params()["engram_active_matrices"] - counts["learned"]["engram_active_matrices"]
        expected_conv_params = 2 * (128 * 4)  # 2 layers * hidden_size * kernel_size
        assert diff == expected_conv_params


@pytest.mark.parametrize("use_conv", [True, False])
@pytest.mark.parametrize("mode", ["constant", "frozen_random", "learned"])
def test_step0_exact_identity_with_baseline(mode, use_conv):
    base = _build_small_model(engram_mode="none", engram_use_conv=use_conv, seed=77)
    eng = _build_small_model(engram_mode=mode, engram_use_conv=use_conv, seed=77)

    gen = torch.Generator(device=DEVICE).manual_seed(999)
    idx = torch.randint(0, 512, (2, 32), device=DEVICE, generator=gen, dtype=torch.long)

    with torch.no_grad():
        logits_base = base(idx)
        logits_eng = eng(idx)

    max_diff = (logits_eng - logits_base).abs().max().item()
    assert max_diff == 0.0, f"Step-0 logits mismatch for mode={mode}, use_conv={use_conv}: max_diff={max_diff}"


@pytest.mark.parametrize("use_conv", [True, False])
def test_optimizer_grouping_and_hyperparams(use_conv):
    embedding_lr = 0.3
    matrix_lr = 0.02
    engram_lr_mult = 5.0
    dmodel_lr_scale = (128 / 768) ** -0.5

    # Learned arm
    m_learned = _build_small_model(engram_mode="learned", engram_use_conv=use_conv)
    opt_learned = m_learned.setup_optimizer(
        embedding_lr=embedding_lr, matrix_lr=matrix_lr, weight_decay=0.28, engram_table_lr_mult=engram_lr_mult
    )
    groups_by_name = {g.get("name"): g for g in opt_learned.param_groups}
    assert "engram_tables" in groups_by_name
    eg = groups_by_name["engram_tables"]
    assert eg["kind"] == "adamw"
    assert eg["weight_decay"] == 0.0
    assert math.isclose(eg["lr"], embedding_lr * dmodel_lr_scale * engram_lr_mult, rel_tol=1e-6)

    if use_conv:
        assert "engram_conv" in groups_by_name
        assert groups_by_name["engram_conv"]["kind"] == "adamw"
    else:
        assert "engram_conv" not in groups_by_name

    # Verify backbone 2D matrices AND Engram W_K/W_V are in Muon groups
    muon_param_ids = {id(p) for g in opt_learned.param_groups if g["kind"] == "muon" for p in g["params"]}
    for lid in ("1", "3"):
        layer_mod = m_learned.engram.layers_module[lid]
        assert id(layer_mod.key_proj.weight) in muon_param_ids
        assert id(layer_mod.value_proj.weight) in muon_param_ids

    # Frozen arms: table params must NOT appear anywhere in optimizer
    for frozen_mode in ("frozen_random", "constant"):
        m_frozen = _build_small_model(engram_mode=frozen_mode, engram_use_conv=use_conv)
        opt_frozen = m_frozen.setup_optimizer(
            embedding_lr=embedding_lr, matrix_lr=matrix_lr, weight_decay=0.28, engram_table_lr_mult=engram_lr_mult
        )
        all_opt_param_ids = {id(p) for g in opt_frozen.param_groups for p in g["params"]}
        for tbl in m_frozen.engram.tables.values():
            assert tbl.embedding.weight.requires_grad is False
            assert id(tbl.embedding.weight) not in all_opt_param_ids


def test_constant_table_zero_ngram_identity_and_matched_norm():
    m_const = _build_small_model(engram_mode="constant", seed=42)
    m_rand = _build_small_model(engram_mode="frozen_random", seed=42)

    for lid in ("1", "3"):
        t_const = m_const.engram.tables[lid]
        t_rand = m_rand.engram.tables[lid]
        w_const = t_const.embedding.weight.detach().float()
        w_rand = t_rand.embedding.weight.detach().float()

        start = 0
        for n_rows in t_const.list_of_N:
            head_slice = w_const[start:start + n_rows]
            # Every row inside a head must be identical (zero n-gram identity)
            max_row_diff = (head_slice - head_slice[0:1]).abs().max().item()
            assert max_row_diff == 0.0, f"Constant table rows differ within head: {max_row_diff}"
            # Must be non-zero
            row_norm = head_slice[0].norm().item()
            assert row_norm > 0.1, f"Constant vector norm unexpectedly small: {row_norm}"
            start += n_rows

        # Overall RMS should be the same order of magnitude as frozen_random
        rms_const = w_const[:t_const.total_N].pow(2).mean().sqrt().item()
        rms_rand = w_rand[:t_rand.total_N].pow(2).mean().sqrt().item()
        assert 0.5 * rms_rand < rms_const < 2.0 * rms_rand


@pytest.mark.parametrize("use_conv", [True, False])
@pytest.mark.parametrize("mode", ["constant", "frozen_random", "learned"])
def test_multistep_training_checksum_and_gradient_flow(mode, use_conv):
    model = _build_small_model(engram_mode=mode, engram_use_conv=use_conv, seed=42)
    optimizer = model.setup_optimizer(embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.1, engram_table_lr_mult=5.0)

    sha_before = model.engram.table_checksums()
    wv_before = {lid: m.value_proj.weight.detach().clone() for lid, m in model.engram.layers_module.items()}
    wk_before = {lid: m.key_proj.weight.detach().clone() for lid, m in model.engram.layers_module.items()}
    conv_before = (
        {lid: m.short_conv.conv.weight.detach().clone() for lid, m in model.engram.layers_module.items()}
        if use_conv else {}
    )

    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    for _step in range(5):
        idx = torch.randint(0, 512, (2, 32), device=DEVICE, generator=gen, dtype=torch.long)
        targets = torch.randint(0, 512, (2, 32), device=DEVICE, generator=gen, dtype=torch.long)
        loss = model(idx, targets)
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
        loss.backward()
        if mode in ("constant", "frozen_random"):
            for tbl in model.engram.tables.values():
                assert tbl.embedding.weight.grad is None, "Frozen table received a gradient!"
        optimizer.step()
        model.zero_grad(set_to_none=True)

    sha_after = model.engram.table_checksums()

    if mode in ("constant", "frozen_random"):
        assert sha_after == sha_before, f"Frozen table SHA-256 changed! {sha_before} -> {sha_after}"
    else:
        assert sha_after["combined"] != sha_before["combined"], "Learned table SHA-256 failed to update!"

    # Verify the Engram branch itself (W_V, W_K, and short_conv if enabled) actually trained in ALL modes
    for lid, m in model.engram.layers_module.items():
        assert not torch.equal(m.value_proj.weight.detach(), wv_before[lid]), f"W_V did not update in {mode}"
        assert not torch.equal(m.key_proj.weight.detach(), wk_before[lid]), f"W_K did not update in {mode}"
        if use_conv:
            assert not torch.equal(m.short_conv.conv.weight.detach(), conv_before[lid]), f"short_conv did not update in {mode}"
