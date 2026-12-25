# What Does Engram Learn?

**A Controlled Attribution Study of Conditional Memory in Language Model Pretraining**  
Zihang Zhao (Independent Researcher) · `zhaozihang.behappy@gmail.com`

[Read the PDF (`Engram.pdf`)](Engram.pdf) · [Pre-Registration (`PRE_REGISTRATION.md`)](PRE_REGISTRATION.md) · [LaTeX Source (`paper/`)](paper/) · [Replication Data (`data/`)](data/)

---

This repository contains the manuscript, training/probing code, and score-level replication package for a controlled ablation study of DeepSeek's [Engram](https://arxiv.org/abs/2601.07372v2) conditional memory in small language models trained from scratch on [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) (built on a modified [nanochat](https://github.com/karpathy/nanochat) codebase).

Across **161 from-scratch runs** (4–12 Transformer layers, 36.7M–458.8M total parameters, 66.13 total GPU-hours on a local RTX 4060 Ti and a rented RTX PRO 6000) plus 136 supplementary probes and a prompt study on 36 checkpoints (24 with activation substitutions and 12 no-table controls), I test two concrete questions:
1. When a language model and its lookup table learn together from step zero, how much of the gain comes from **updating the table entries** versus **random identifiers plus a trainable reader**?
2. Holding the **exact final 2-gram and 3-gram lookup addresses fixed**, how does the preceding prompt wording change what those retrieved vectors contribute to the next token?

<p align="center">
  <img src="paper/figures/intervention.png" alt="Prompt prefix and lookup output replacement diagram" width="760">
</p>

## Summary of findings

1. **Capacity only pays off when the table can learn.** Across all four depths on 1.05M additional held-out tokens, learned tables (`A3`) reduced loss by **0.0065–0.0148 BPB** (0.79%–1.36% relative) over the no-table backbone (`A0`), while frozen random tables (`A2`) yielded slightly higher mean loss at every depth. Expanding the table at 6 and 8 layers lowered loss by **0.00808 / 0.00584 BPB** when learnable versus **0.00008 / 0.00005 BPB** when frozen (all 6 within-seed interactions positive).
2. **Retrieved vectors selectively favor their source entity's answer, even when the donor rarely ranks first in deeper models.** Replacing the final lookup outputs with a same-relation donor entity raised that donor's assigned answer relative to alternative same-relation donors in all **12 learned-table models** and all **50 recipients** (`1.132–3.577` nats vs. `−0.0008` to `0.0151` nats for frozen tables), localized to the later Engram block and bigram heads. As backbone depth increased, substitutions that ranked the donor's answer first fell from **54.71%** (4 layers) to **0.35%** (12 layers) as the initial margin in favor of the recipient grew from 6.37 to 14.64 nats.
3. **Same lookup address, different recall.** Keeping the exact final bigram and trigram keys identical across 16 prompts per entity, a familiar template asking about an *unassigned* attribute produced a larger donor effect than a new wording of the *assigned* attribute in all **12 learned-table checkpoints** (`D = 0.165` to `4.053` nats; exploratory on 50 single-attribute entities). Restoring the two final scalar gates did not recover rewrite accuracy (0%–2.7% at depths 6–12).
4. **Pointwise path explains most of the short-convolution gain.** A width-1 kernel (`C3`, no cross-position mixing) recovered **59.9%–93.4%** of the held-out BPB lost by deleting the depthwise convolution (`B3`), with every paired interval for the residual width-4 gap crossing zero.

<p align="center">
  <img src="paper/figures/context.png" alt="Donor effect across four prompt conditions and paired contrast D" width="760">
</p>

## 1-minute verification (CPU only, no checkpoints needed)

Requires Python 3.11+ and `numpy`:

```bash
# 1. Recompute Table B3, Figure 3b contrasts, donor top-1 rates, and the local
#    rewrite answer-pool check from the 36 .npz score files + answer_pools.csv,
#    and held-out BPB gains from lm_by_seed.csv
python -B data/replication/reproduce.py

# 2. Verify all 15 LaTeX tables, key prose numbers, Table B6 worked example,
#    and PDF font/link integrity
python -B paper/check_paper.py
```

Optional architecture & hash unit tests (requires the project dependencies and `pytest`):

```bash
python -m pytest tests/test_engram_gate1.py -v
```

Rebuilding figures (`matplotlib` + `numpy`) or recompiling the LaTeX manuscript (`tectonic` or `xelatex`):

```bash
cd paper
python -B tables.py
python -B figures.py
tectonic Engram.tex
```

## Scope and honest limitations

- **Scale & fixed backbone:** Models span 36.7M–458.8M total parameters (`d4`–`d12`, with `d12` at a single seed) and hold the backbone fixed rather than comparing against larger compute-matched dense Transformers.
- **Original pre-registered test:** The initial small-table medium-exposure interaction at `d4` (`ρ = 0.35`) was inconclusive (`0.217` nats, 95% CI `[−0.555, 1.041]`); across all 10 configurations in Table B1, 3 second-series settings at `d4`–`d6` excluded zero, leaving the original decision criteria unmet overall.
- **Single-attribute entities & regime sensitivity:** The prompt-familiarity contrast is exploratory and uses 50 single-attribute entities with rare trailing tokens. In a separate answer-only continuation study with two cities per entity (Appendix C), the contrast reversed sign (even on single-attribute controls), so the reversal cannot be attributed to the extra attributes alone.

## Training and verification scope

The CPU commands above start from saved scores and per-run summaries. A0 provides unmodified predictions. Only A2 and A3 receive lookup substitutions. The package does not regenerate the activation traces from checkpoints.

For training, install the project dependencies and set `NANOCHAT_BASE_DIR` to a separate working directory. The ladder runners expect the ClimbMix shards in `base_data_climbmix/`, the tokenizer and byte counts in `tokenizer/`, and the synthetic `facts_manifest.json` at the root of that directory. These inputs are archived separately. The tokenizer training script creates a new tokenizer from local shards. Exact replay requires the original inputs. The study used 400 synthetic facts and seed 2026.

To inspect the training entry point without starting a run, use `python -X utf8 -m scripts.base_train --help`. For subprocesses on Windows with legacy console encodings, set `PYTHONUTF8=1` in the shell. The paper's revision IDs refer to the original experiment history. This distribution is a source snapshot.

The archived experiments ran in two environments: Series I (80 local four-layer runs on an RTX 4060 Ti, Windows) used Python 3.11.9 and PyTorch `2.14.1+cu126`; Series II (81 cloud runs on an RTX PRO 6000, Ubuntu) used Python 3.12.3 and PyTorch `2.8.0+cu128`. Run `python -m pytest tests` for 18 Gate-1 tests, three scaling tests and up to four data-dependent tests.

The data-dependent tests look in `NANOCHAT_BASE_DIR` or, by default, `../.cache/nanochat` relative to the repository root. The fact-schedule test requires `tokenizer/tokenizer.pkl` and `base_data_climbmix/shard_00000.parquet`. The three resume tests also require `tokenizer/token_bytes.pt` and a second Parquet shard for validation. Tests with missing inputs are skipped.

## Repository layout

| Path | Contents |
| :--- | :--- |
| `Engram.pdf` | Compiled 17-page manuscript PDF (30/30 fonts embedded) |
| `paper/` | LaTeX source (`Engram.tex`, `body.tex`, `results.tex`, `references.tex`, `appendices.tex`, `checks.tex`, `continuation.tex`), `tables.py`, `figures.py`, `check_paper.py`, 15 generated tables, and vector/PNG figures |
| `data/` | Complete run inventory (161 runs), per-seed BPB, donor/swap/gate/specificity/continuation CSVs, and `data/replication/` (36 checkpoint `.npz` score archives + `reproduce.py`) |
| `nanochat/` | Modified `nanochat` decoder with `engram.py`, `facts.py`, deterministic packing dataloader, and Muon/AdamW optimizer grouping |
| `scripts/` | Tokenizer preparation (`tok_train.py`), training (`base_train.py`, `run_ladder.py`, `run_cloud_ladder.py`) and CORE evaluation (`base_eval.py`), fact & LogitLens evaluation, packed-stream exposure/collision replay (`replay_all_depths.py`), and audited supplementary probes (`supp_cloud_probes.py`, `supp_validator.py`) |
| `tests/` | Gate-1 hash determinism, step-0 identity, gradient flow, and resume/facts tests |
| `PRE_REGISTRATION.md` | Original analysis plan preserved alongside the code |

Full model weights (~29 GiB for the 81 cloud checkpoints and ~43 GiB for the 80 local 5-stage checkpoints) and raw ClimbMix shards are archived offline and are not required to reproduce any table or figure in the paper; contact `zhaozihang.behappy@gmail.com` if you need specific checkpoints.

## Citation

```bibtex
@misc{zhao2026engram,
  title        = {What Does Engram Learn? A Controlled Attribution Study of Conditional Memory in Language Model Pretraining},
  author       = {Zihang Zhao},
  year         = {2026},
  howpublished = {\url{https://github.com/zihangzzz/engram-attribution}},
  note         = {Preprint and score-level replication archive}
}
```

## License

Code is released under the [MIT License](LICENSE) (built on Andrej Karpathy's `nanochat`, MIT). The manuscript and figures are made available for open scientific review and reproduction.
