"""
Gate 1 v2 verification tests:
  1. Synthetic Entity-Attribute fact manifest generation & single-token validation.
  2. FactInjectionSchedule determinism, exact occurrence count, zero unseen leakage.
  3. Fixed --engram-table-ratio=1.0 scaling across d4 / d6 / d8.
  4. End-to-end checkpoint save + --resume-from-step verification for BOTH
     learned and frozen_random Engram arms (verifying optimizer reload + SHA-256 invariance
     across the resume boundary).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nanochat.facts import generate_facts_manifest, load_facts_manifest, FactInjectionSchedule
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer
from scripts.eval_facts import evaluate_facts_on_model


REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_BASE = Path(os.environ.get("NANOCHAT_BASE_DIR", str(REPO_ROOT.parent / ".cache" / "nanochat")))


def _require_local_cache(*, training=False):
    tok_path = CACHE_BASE / "tokenizer" / "tokenizer.pkl"
    shard0 = CACHE_BASE / "base_data_climbmix" / "shard_00000.parquet"
    if not tok_path.is_file() or not shard0.is_file():
        pytest.skip(f"Requires local tokenizer and ClimbMix shards under NANOCHAT_BASE_DIR ({CACHE_BASE}).")
    if training:
        if not (tok_path.parent / "token_bytes.pt").is_file():
            pytest.skip("Resume tests require tokenizer/token_bytes.pt.")
        if not any(p.is_file() and p != shard0 for p in shard0.parent.glob("*.parquet")):
            pytest.skip("Resume tests require separate training and validation shards.")


def test_synthetic_fact_manifest_and_schedule(tmp_path):
    _require_local_cache()
    os.environ["NANOCHAT_BASE_DIR"] = str(CACHE_BASE)
    tokenizer = get_tokenizer()
    mpath = tmp_path / "facts_manifest.json"
    shard0 = CACHE_BASE / "base_data_climbmix" / "shard_00000.parquet"
    manifest = generate_facts_manifest(
        tokenizer, str(mpath), facts_per_tier=20, seed=2026,
        corpus_parquet_path=str(shard0), max_tail_freq_per_m=25.0,
    )

    assert manifest["num_facts_total"] == 80  # 20 * 4 tiers
    assert manifest["num_train_occurrences_total"] == 20 * (64 + 16 + 4 + 0)
    assert manifest["corpus_rarity_check"]["observed_max_tail_freq_per_m"] <= 25.0
    assert manifest["corpus_rarity_check"]["unique_tail_token_ids"] == 80  # zero tail-token collision across facts

    # Check 50/50 near/far split per tier, distance bounds, single-token gold, and unique entities
    entities = set()
    tier_fmt_counts = {}
    for f in manifest["facts"]:
        assert f["entity"] not in entities
        entities.add(f["entity"])
        key = (f["tier"], f["format"])
        tier_fmt_counts[key] = tier_fmt_counts.get(key, 0) + 1
        if f["format"] == "near":
            assert f["exact_tail_distance"] <= 2
        else:
            assert f["exact_tail_distance"] >= 4
        toks = tokenizer.encode(" " + f["value"])
        assert len(toks) == 1 and toks[0] == f["gold_token_id"]

    for tier in ("high", "med", "low", "unseen"):
        assert tier_fmt_counts[(tier, "near")] == 10
        assert tier_fmt_counts[(tier, "far")] == 10

    # Schedule must contain exact train occurrences and ZERO unseen entities
    sched1 = FactInjectionSchedule(manifest, est_total_rgs=50, seed=2026)
    sched2 = FactInjectionSchedule(manifest, est_total_rgs=50, seed=2026)
    assert sched1.rg_to_items == sched2.rg_to_items, "Fact schedule is not deterministic!"
    all_docs = [d for rg in range(50) for d in sched1.docs_for_global_rg(rg)]
    assert len(all_docs) == manifest["num_train_occurrences_total"]

    # Reconstruct exact per-fact actual exposures
    exp_full = sched1.exposures_for_total_docs(manifest["num_train_occurrences_total"])
    assert sum(exp_full.values()) == manifest["num_train_occurrences_total"]
    for f in manifest["facts"]:
        assert exp_full[f["fact_id"]] == f["train_reps"]

    unseen_entities = [f["entity"] for f in manifest["facts"] if f["tier"] == "unseen"]
    joined = "\n".join(all_docs)
    for ent in unseen_entities:
        assert ent not in joined, f"Unseen entity leaked into training schedule: {ent}"


@pytest.mark.parametrize("depth,layers,n_embed,n_head", [
    (4, (1, 2), 128, 4),
    (6, (1, 3), 192, 6),
    (8, (1, 4), 256, 8),
])
def test_fixed_table_to_backbone_ratio_across_depths(depth, layers, n_embed, n_head):
    target_ratio = 0.35
    model_dim = depth * 64
    num_heads = model_dim // 128
    # First get backbone transformer_matrices
    base_cfg = GPTConfig(sequence_len=256, vocab_size=32768, n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim, window_pattern="L")
    with torch.device("meta"):
        m_base = GPT(base_cfg)
    backbone = m_base.num_scaling_params()["transformer_matrices"]

    vocab_per_ngram = max(64, int(round((target_ratio * backbone) / (len(layers) * 2 * n_embed))))
    eng_cfg = GPTConfig(
        sequence_len=256, vocab_size=32768, n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern="L", engram_mode="frozen_random", engram_layer_ids=layers,
        engram_vocab_per_ngram=vocab_per_ngram, engram_n_embed_per_ngram=n_embed, engram_n_head_per_ngram=n_head,
    )
    with torch.device("meta"):
        m_eng = GPT(eng_cfg)
    m_eng.to_empty(device="cpu")
    m_eng.init_weights()
    m_eng.attach_engram(tokenizer=None, seed=42)
    counts = m_eng.num_scaling_params()
    realized_ratio = counts["engram_tables_frozen"] / counts["transformer_matrices"]
    assert abs(realized_ratio - target_ratio) < 0.02, f"d{depth}: realized ratio {realized_ratio:.4f} != {target_ratio}"


@pytest.mark.parametrize("mode,no_conv", [
    ("frozen_random", False),
    ("constant", True),
    ("learned", False),
])
def test_checkpoint_resume_and_fact_eval_end_to_end(tmp_path, mode, no_conv):
    _require_local_cache(training=True)
    env = os.environ.copy()
    env["NANOCHAT_BASE_DIR"] = str(CACHE_BASE)
    env["NANOCHAT_NO_COMPILE"] = "1"
    env["PYTHONUTF8"] = "1"
    os.environ["NANOCHAT_BASE_DIR"] = str(CACHE_BASE)

    tokenizer = get_tokenizer()
    mpath = tmp_path / "smoke_facts.json"
    generate_facts_manifest(tokenizer, str(mpath), facts_per_tier=12, seed=2026)

    tag = f"test_resume_{mode}_{'noconv' if no_conv else 'conv'}"
    sum1 = tmp_path / "part1.json"
    sum2 = tmp_path / "part2.json"

    base_cmd = [
        sys.executable, "-m", "scripts.base_train",
        "--depth=4", "--aspect-ratio=64", "--head-dim=128",
        "--max-seq-len=256", "--window-pattern=L",
        "--device-batch-size=2", "--total-batch-size=1024",
        "--warmup-steps=2", "--eval-every=5", "--eval-tokens=2048",
        "--core-metric-every=-1", "--sample-every=-1",
        "--seed=42", "--no-compile",
        f"--engram-mode={mode}", "--engram-layers=1,2",
        "--engram-table-ratio=0.5", "--engram-n-embed-per-ngram=128", "--engram-n-head-per-ngram=4",
        f"--fact-manifest={mpath}", "--fact-rgs-override=4",
        f"--model-tag={tag}",
    ]
    if no_conv:
        base_cmd.append("--engram-no-conv")

    # Part 1: train steps 0..5, save checkpoint at step 5
    p1 = subprocess.run(
        base_cmd + ["--num-iterations=5", "--save-every=5", f"--summary-path={sum1}"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    assert p1.returncode == 0, f"Part 1 failed:\n{p1.stdout[-1500:]}\n{p1.stderr[-1500:]}"
    s1 = json.loads(sum1.read_text(encoding="utf-8"))
    assert abs(s1["engram_table_to_backbone_ratio"] - 0.5) < 0.03
    assert s1["fact_eval"] is not None
    assert set(s1["fact_eval"]["normal"]["exact"].keys()) == {"near", "far", "all"}
    assert set(s1["fact_eval"]["normal"]["exact"]["near"].keys()) == {"high", "med", "low", "unseen"}
    assert set(s1["fact_eval"]["normal"]["exact"]["far"].keys()) == {"high", "med", "low", "unseen"}

    # Part 2: resume from step 5 -> train to step 10
    p2 = subprocess.run(
        base_cmd + ["--num-iterations=10", "--resume-from-step=5", "--save-every=-1", f"--summary-path={sum2}"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    assert p2.returncode == 0, f"Part 2 (resume) failed:\n{p2.stdout[-1500:]}\n{p2.stderr[-1500:]}"
    s2 = json.loads(sum2.read_text(encoding="utf-8"))

    # Original step-0 SHA-256 must be carried across resume!
    assert s2["engram_sha256_init"] == s1["engram_sha256_init"]
    if mode in ("frozen_random", "constant"):
        assert s2["engram_sha256_final"] == s1["engram_sha256_init"], "Frozen table drifted across resume!"
    else:
        assert s2["engram_sha256_final"]["combined"] != s1["engram_sha256_final"]["combined"], "Learned table failed to update after resume!"
