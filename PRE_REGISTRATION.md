# Pre-Registration (v5 — Locked Before Seeds 43–46 Results): Local 4060 Ti Small-Scale Ladder

**Status:** Locked & committed to git *before* any seed `43–46` Engram results are completed or aggregated (`seed 42` interim preview only; `task-385` running uninterrupted on `seed 43` `A1`).  
**Codebase:** this repository (fork of `karpathy/nanochat`).  
**Hardware Strategy:** Execute the controlled small-scale ladder (`d4 → d6 → d8`) locally on **RTX 4060 Ti (8GB)** first. Only escalate to cloud H100 (`d12+`) after `d4–d6` produce clear, reproducible signal.

---

## 1. Local RTX 4060 Ti (8GB) Speed Ladder (Measured 2026-11-26)

Measured over 50 steps (`seq_len=2048`, `window_pattern=L`, `aspect_ratio=64`, `head_dim=128`, `target_param_data_ratio=12`, BF16 SDPA eager mode):

| Depth | `n_embd` | `device_bs` | Backbone (`transformer_matrices`) | Scaling Params (`h + lm_head`) | Default Tokens (`12×`) | Steady `tok/s` | Peak VRAM | Est. Single Run | `<= 12h` Cutoff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d4`** | 256 | 4 | 3.15M | 11.53M | 138.4M | 53,504 | 4,735 MiB | **0.72 h** | **PASS** |
| **`d6`** | 384 | 2 | 10.62M | 23.20M | 278.4M | 37,849 | 3,179 MiB | **2.04 h** | **PASS** |
| **`d8`** | 512 | 2 | 25.17M | 41.94M | 503.3M | 26,421 | 3,980 MiB | **5.29 h** | **PASS** |

**Step-0 Exact Identity Audit (Verified 2026-11-26):**
- `d4_A0_baseline_s42` (`task-340.log` L68–69): `Step 00000 | Validation bpb: 3.174401`, `step 00000 loss: 10.396737`.
- `d4_A1_constant_conv_s42` (`task-385.log` L79–80): `Step 00000 | Validation bpb: 3.174401`, `step 00000 loss: 10.396737`.

---

## 2. Experimental Design: 7 Arms, 5 Seeds at `d4@0.35`, Expanded `{1.0, 4.0, 16.0}` Collision Sweep (`A2/A3`), & Optimizer Control

### Fixed Parameter Ratio Across Depths & Expanded Collision-Rate Sweep (v4)
Main ladder holds **`--engram-table-ratio=0.35`** ($\text{table\_params} / \text{transformer\_matrices} \approx 0.35 \pm 0.02$, matching DeepSeek-V4.1-Flash's `196B / 552B ≈ 0.355`). Because fixed `0.35` ratio at `d4` produces small hash tables (`2,150` rows/head) with extreme hash collision load (Section 3), after all 5 seeds at `d4@0.35` finish we run an expanded **collision-rate sweep** over **`ratio ∈ {1.0, 4.0, 16.0}` on `A2` (`frozen_random`, conv) and `A3` (`learned`, conv) only** (paired against shared `A0_baseline`).

| Depth | `engram_layers` | `n_embed_per_ngram` | `n_head_per_ngram` | Main Target Table Params (`0.35× backbone`) | Seeds | Extra Collision Sweep (`A2/A3` only) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d4`** | `(1, 2)` | 128 | 4 (`D=32`) | ~1.10M (`2,150` rows/hd) | **5 seeds (`42–46`)** | **`{1.0, 4.0, 16.0}`** (`6.1K / 24.6K / 98.3K` rows/hd) |
| **`d6`** | `(1, 3)` | 192 | 6 (`D=32`) | ~3.72M (`4,838` rows/hd) | 3 seeds (`42–44`) | Main `0.35` only |
| **`d8`** | `(1, 4)` | 256 | 8 (`D=32`) | ~8.81M (`8,602` rows/hd) | Key arms | Main `0.35` only |

### All 7 Experimental Arms (Jan-2026 Paper + DeepSeek-V4.1 No-Conv)

| Arm | Flags | ShortConv | Structure Branch | N-gram Identity | Learned Content |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A0: Baseline** | `--engram-mode=none` | — | No | No | No |
| **A1: Constant (Conv)** | `--engram-mode=constant` | Yes | Yes | No | No |
| **A2: Frozen Random (Conv)** | `--engram-mode=frozen_random` | Yes | Yes | Yes | No |
| **A3: Learned (Conv)** | `--engram-mode=learned` | Yes | Yes | Yes | Yes |
| **B1: Constant (No-Conv / V4.1)** | `--engram-mode=constant --engram-no-conv` | No | Yes (no conv) | No | No |
| **B2: Frozen Random (No-Conv / V4.1)** | `--engram-mode=frozen_random --engram-no-conv` | No | Yes (no conv) | Yes | No |
| **B3: Learned (No-Conv / V4.1)** | `--engram-mode=learned --engram-no-conv` | No | Yes (no conv) | Yes | Yes |

### Zero-Initialized Parameter & Optimizer Audit (v5 — Mandatory Confounder Disclosure)
Audit of `nanochat/engram.py:344-346` and `nanochat/gpt.py:528-581`:

| Parameter | Shape / Dim | Zero-Initialized? | Present In | Optimizer Group | Optimizer Hyperparameters at `d4` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `transformer.h[i].attn.c_proj.weight` | `(256, 256)` / 2D | Yes | `A0`, `A1–A3`, `B1–B3` | `muon_(256, 256)` | **Muon** (`lr=0.02×0.3536`, `wd=0.945`, Polar Express + Muon+) |
| `transformer.h[i].mlp.c_proj.weight` | `(256, 1024)` / 2D | Yes | `A0`, `A1–A3`, `B1–B3` | `muon_(256, 1024)` | **Muon** (`lr=0.02×0.3536`, `wd=0.945`, Polar Express + Muon+) |
| `smear_lambda` | `(1,)` / 1D | Yes | `A0`, `A1–A3`, `B1–B3` | `smear_backout` | **AdamW** (`lr=0.2×0.3536`, `wd=0.0`) |
| **`engram.layers_module[l].value_proj.weight`** | `(256, 256)` / 2D | **Yes** | **`A1–A3` & `B1–B3`** | **`muon_(256, 256)`** | **Muon** (`lr=0.02×0.3536`, `wd=0.945`, Polar Express + Muon+ norm-snap) |
| **`engram.layers_module[l].short_conv.conv.weight`** | `(256, 1, 4)` / 3D | **Yes** | **`A1–A3` ONLY** | **`engram_conv`** | **AdamW** (`lr=0.02×0.3536×1.732`, `betas=(0.9, 0.95)`, **`wd=0.0`**) |
| `engram.layers_module[l].key_proj.weight` | `(256, 256)` / 2D | No (uniform) | `A1–A3` & `B1–B3` | `muon_(256, 256)` | **Muon** (`lr=0.02×0.3536`, `wd=0.945`) |
| `engram.tables[l].embedding.weight` | `(N, 32)` / 2D | No (`N(0,1)`) | `A3`, `B3` (frozen in `A1/A2/B1/B2`) | `engram_tables` | **AdamW** (`lr=0.3×0.3536×1.732×5`, `wd=0.0`) |

- **Confounding Factor Logged (v5):** In **No-Conv (`B1–B3`)**, the *only* zero-initialized Engram output parameter (`value_proj.weight`) is optimized by **Muon** (`wd=0.945` + Polar Express orthogonalization + Muon+ Frobenius norm snapping to `sqrt(256)`), whereas in **Conv (`A1–A3`)**, `short_conv.conv.weight` is an additional zero-initialized output path optimized by **AdamW (`wd=0.0`)** behind `RMSNorm(v_gated)`.
- **Pre-Registered Clean Temporal-Window Control (`C1/C2/C3`, v5 Appendix — Supersedes `B_noconv_adamw_zeroinit` as Primary Control):**
  - Simply routing `value_proj` to AdamW in a no-conv arm still leaves optimizer and initialization differences relative to `A1–A3`. Instead, we introduce a strictly matched **`kernel_size=1` `short_conv` control family (`C1/C2/C3`)**:
    - **`C1_constant_conv_k1`** (`mode=constant`, `use_conv=True`, `engram_kernel_size=1`)
    - **`C2_frozen_random_conv_k1`** (`mode=frozen_random`, `use_conv=True`, `engram_kernel_size=1`)
    - **`C3_learned_conv_k1`** (`mode=learned`, `use_conv=True`, `engram_kernel_size=1`)
  - **Exact Parameter/Optimizer Parity with `A1–A3`:** Keeps `short_conv` zero-initialization, `engram_conv` (`AdamW`, `wd=0.0`) optimizer group, `RMSNorm(v_gated)` + `SiLU` + residual skip, and `value_proj` identical to `A1–A3` (`Muon`, identical init). Changing ONLY `kernel_size: 4 → 1` (`padding = 0`, equivalent to per-channel scalar gating with zero temporal mixing) yields an exact 3-point decomposition across **5 seeds (`42–46`)** after the current 5-seed run finishes:
    - **`A (k=4) − C (k=1)`:** Pure **temporal receptive-field / cross-token mixing** effect of `short_conv` (zero optimizer, init, or normalization confounds).
    - **`C (k=1) − B (no-conv)`:** Pure **non-temporal `SiLU(w · RMSNorm(v_gated))` + AdamW zero-init path** effect.
  - *(Note: `B_noconv_adamw_zeroinit` is retained only as an optional secondary diagnostic if needed after `C1–C3`.)*

---

## 3. Offline Hash Collision Diagnostics (Measured Pre-Result via `scripts/diagnose_collisions.py`)

Computed offline on the exact `d4` training budget (**138,412,032 tokens**, canonical vocab `24,048`; **`9,240,582` unique 2-grams**, **`50,181,552` unique 3-grams**; full JSON: `bench_results/collision_diagnostics.json`):

| Config | Rows / Head | Table Params | Realized Ratio | 2g Dist/Row | 2g `>=64`/Row | 3g Dist/Row | 3g `>=64`/Row | `ans/near/2g` AnyClean | `ans/near/3g` AnyClean | `ans/near/2g` `57×` BestHd SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d4@0.35`** | 2,150 | 1.14M | 0.36 | **4,178.9** | **116.37** | **22,321.9** | **71.91** | **0.0%** | **0.0%** | **0.14%** |
| **`d4@1.00`** | 6,144 | 3.19M | 1.01 | 1,489.3 | 41.47 | 8,043.7 | 25.91 | 0.0% | 0.0% | 0.43% |
| **`d4@4.00`** | 24,576 | 12.64M | 4.02 | 374.7 | 10.43 | 2,030.1 | 6.54 | 0.0% | 0.5% | 2.20% |
| **`d4@16.0`** | 98,306 | 50.38M | 16.01 | **93.9** | **2.62** | **509.9** | **1.64** | **41.5%** | **80.0%** | **11.90%** |
| `d6@0.35` | 4,838 | 3.81M | 0.36 | 1,874.7 | 52.21 | 10,090.7 | 32.51 | 0.0% | 0.0% | 0.34% |
| `d8@0.35` | 8,602 | 8.94M | 0.36 | 1,062.6 | 29.59 | 5,727.8 | 18.45 | 0.0% | 0.0% | 0.69% |

---

## 4. Metrics & Statistical Analysis Protocol (v5 — Locked in `scripts/analyze_v5.py`)

1. **`val_bpb` (ClimbMix validation shard, zero injected facts):** Strictly 1-epoch training (`epoch == 1`, zero replay per `arXiv:2610.00394`).
2. **Synthetic Factual Recall (`facts_manifest.json` v2 — 400 facts, 50% Near / 50% Far, actual exposure bins `0x`, `low_actual(1-6x)`, `med_actual(7-25x)`, `high_actual(26+x)`):**
   - **PRIMARY Factual Metric (v5) — Unseen-Subtracted Net Effect (`Net_Δlp`):**
     $$\text{Net}_{X}(f, b) = \big[(\text{arm}_X - A0)_{f, b}\big] - \big[(\text{arm}_X - A0)_{f, 0\text{x}}\big]$$
     computed separately for `near` and `far` formats to eliminate template-level / answer-prior calibration shifts observed on `0x` unseen facts.
     - **Uncertainty Quantification:** Two-way **fact × seed bootstrap 95% CI** (`B = 10,000`, fixed RNG seed `20261126`, resampling seeds with replacement and facts within each cell with replacement simultaneously).
     - **Raw paired `Δgold_logprob`** and **raw paired `Δtop1`** continue to be reported alongside `Net_Δlp`.
   - **PRIMARY Specificity Test (v5) — Format × Arm Interaction (`Near_Net − Far_Net`):**
     $$\text{Spec}_{X}(b) = \text{Net}_{X}(\text{near}, b) - \text{Net}_{X}(\text{far}, b)$$
     - Because `far` high-frequency baseline is already near ceiling (`A0` 3-seed mean `top-1 = 0.84`), **`med_actual(7-25x)` is pre-registered as the PRIMARY specificity tier**, with **`high_actual(26+x)` as SECONDARY** (95% CI via the same two-way fact × seed bootstrap).
3. **Seed-Pairing & Fact-Pairing Variance Reduction Check (v5):**
   - Empirically verify whether seed-matched pairing reduces variance compared to unpaired estimation by reporting $\text{VarRatio} = \text{Var}(Y_X - Y_{A0}) / [\text{Var}(Y_X) + \text{Var}(Y_{A0})]$ and Pearson correlation $r(Y_X, Y_{A0})$ across seeds (for `val_bpb` and per-seed factual means) and across facts (for per-fact logprob).
4. **Secondary / Exploratory Diagnostics (Demoted in v5):**
   - **§6.3 Post-Hoc Gate Suppression / Constant Gate-Clamp Sweep (`scripts/probe_logit_lens.py`):** Explicitly demoted to **secondary / exploratory diagnostic only**. All reports MUST annotate these numbers as **"co-adapted model OOD intervention (共适应模型的离分布干预)"**, which pushes activations off the training manifold and cannot be equated to from-scratch ablation contribution.
   - **LogitLens Layer-Wise KL Divergence:** Secondary mechanistic probe.

---

## 5. Pre-Registered Statistical & Decision Rules (Locked Before Seeds 43–46)

### Baseline Noise Floor & `val_bpb` SNR Gate ($k = 3.0$)
- `d4` baseline `A0` runs across **5 seeds (`42–46`)** to estimate $\bar{y}_{A0}$ and $\sigma_{\text{seed}}$.
- Recovery ratios $R_{\text{struct}}$ and $R_{\text{id}}$ on `val_bpb` are **ONLY** interpreted when $\Delta_{\text{learned}} > 3.0 \cdot \sigma_{\text{seed}}$.
- **Fallback Rule when $\Delta_{\text{learned}} \le 3.0 \cdot \sigma_{\text{seed}}$:** Do not interpret `val_bpb` recovery ratios; base primary evaluation on (1) unseen-subtracted `Net_Δlp` and `Near_Net − Far_Net` specificity (`med` primary, `high` secondary) with fact × seed bootstrap 95% CIs, (2) the `d4@{1.0, 4.0, 16.0}` `A2/A3` collision-rate sweep, and (3) `d6/d8` scaling.

### Collision-Rate Anti-Confounding Rule (v4)
- If `d4@0.35` shows `frozen_random ≈ learned`, we MUST cross-check against the empirical collision-rate sweep (`d4@{0.35, 1.0, 4.0, 16.0}`, `A2/A3`) to separate "hash table overcrowded (格子不够)" from "learned content genuinely unimportant", and MUST NOT conclude "structure dominates" from `d4@0.35` alone.

### Pre-Committed Interpretation Rules (Updated for v5 Net Effect & Specificity)
1. **H1 (Structure / Random-Feature Dominated):** $R_{\text{id}} \ge 0.70$ on `val_bpb` (if SNR gate passes) **AND** `A2/B2` recovers $\ge 70\%$ of `A3/B3`'s unseen-subtracted `Net_Δlp` gain **AND persists in the low-collision regime (`d4@16.0`)**.
2. **H2 (Learned Content Dominated):** $R_{\text{id}} \le 0.30$ on `val_bpb` (if SNR gate passes) **AND** `A3/B3` exceeds `A2/B2` on unseen-subtracted `Net_Δlp` (and `Near_Net − Far_Net` specificity at `med` primary / `high` secondary) with fact × seed bootstrap 95% CI excluding 0.
3. **H3 (Metric Split — LM Loss vs. Factual Recall Dissociation):** $R_{\text{id}} \ge 0.50$ on `val_bpb`, **but** on unseen-subtracted `Net_Δlp` `A3/B3` substantially outperforms `A2/B2` ($R_{\text{id}}^{\text{fact}} \le 0.30$).
4. **Conv vs. V4.1 No-Conv Contrast:** Compare `{A1, A2, A3}` vs. `{B1, B2, B3}` with mandatory disclosure of the `Muon` vs `AdamW` zero-init optimizer confounder, cleanly decomposed via the post-5-seed **`kernel_size=1` control family (`C1/C2/C3`, 5 seeds)** into temporal mixing (`A − C`) vs. non-temporal `SiLU(RMSNorm) + AdamW` path (`C − B`).

---

## 6. Locked Execution Protocol (No Mid-Run Setting Changes)

- Active single command (`task-385`) continues completely uninterrupted until all **5 seeds (`42–46`)** finish at `d4@0.35`.
- **Pause before any follow-up runs:** Do **NOT** launch the `{1.0, 4.0, 16.0}` table-ratio sweep, the `C1/C2/C3` (`kernel_size=1`) 5-seed control family, or `d6` until all 5 seeds at `d4@0.35` complete and are fully analyzed with `scripts/analyze_v5.py`.
