"""
Unified single-load post-hoc supplementary inference suite (v4).

Implements all 4 post-training read-only inference analyses:
  Exp 1 (multi_val_bpb, 81 runs):
      Verify original val window (w0) + 4 fresh non-overlapping 262,144-token windows (w1..w4)
      from shard_06542.parquet, materialized ONCE per depth and shared across all arms.
  Exp 2 (multi_template_paraphrase, 36 runs: A0 + main-ratio A2, A3 across all seeds):
      2 training templates + original paraphrase + 6 semantically clean new templates per relation
      (3 suffix-N-gram-preserving + 3 suffix-N-gram-altering) + wrong-relation entity-shortcut control.
      Programmatically asserts Near distance <= 2, Far distance >= 4, 100% preserve suffix match,
      and 0% alter suffix match across all 2,400 new prompts; freezes TEMPLATE_MANIFEST.json.
  Exp 3 (gate_record_and_swap, 12 runs: main-ratio A3 across all seeds):
      Per-layer answer-position Gate, lookup embedding norm, value norm, output norm;
      mandatory unrounded self-injection identity checks (exact<-own exact, para<-own para,
      asserting full-logit max_abs_diff <= 1e-4 on identical batch/path);
      plus paraphrase gate injection (normal vs same-fact exact vs matched-other exact, all & per-layer).
  Exp 4 (targeted_table_row_swap, d6@8 A3 x3 -> d8@4 A3 x3 & d12@2 A3 x1):
      Uses true replay `supervised_total` exposures for pairing (saves both registered & supervised).
      Fully symmetric 2-item batch design: A<-B, B<-A, A<-Rand, B<-Rand, plus 4 causal sub-ablations
      (layer_0_only, layer_1_only, ngram_2_only, ngram_3_only), unrelated-fact control (asserts >=8
      controls and max_abs_lp_diff <= 1e-4), bit-exact restore check after EVERY swap, global table
      SHA-256 check, and pair-level paired bootstrap (B=10,000) over independent entity pairs.

Invariants:
  - Strictly READ-ONLY on base_checkpoints/ and ladder_results/.
  - Never skips existing result.json on mere file existence; validates version, commit, template/ckpt/
    manifest SHA-256, config, completed==True, and self-checks before skipping.
"""

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("NANOCHAT_BASE_DIR", str(REPO_ROOT.parent / ".cache" / "nanochat"))

from nanochat.checkpoint_manager import load_checkpoint
from nanochat.common import compute_cleanup, compute_init, get_base_dir
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.engram import build_canonical_collapse_map
from nanochat.facts import _tail_distance_in_prompt, actual_exposure_bin, load_facts_manifest
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_token_bytes, get_tokenizer
from scripts.run_cloud_ladder import CLOUD_PRESETS, build_stage_queue
from scripts.supp_validator import (
    EXP_DIR_MAP,
    EXPECTED_EXP4_SUBS,
    EXPERIMENT_VERSION,
    validate_single_supp_file,
)

MAIN_TABLE_RATIO = {4: 16.0, 6: 8.0, 8: 4.0, 12: 2.0}
WRONG_RELATION_NEXT = {
    "born_in": "works_as",
    "works_as": "trades_material",
    "trades_material": "studies_field",
    "studies_field": "born_in",
}

# Fixed, semantically aligned template bank (6 new templates per relation x format):
#   - P0-2 verified: every near template has tail distance <= 2; every far template has distance >= 4.
#   - P1-1 verified: born_in strictly uses born/birth/birthplace; trades_material uses trade/dealing/selling;
#     works_as uses occupation/job/profession/worked; studies_field uses research/scholarly/academic/courses.
#   - preserve_1..3 match train_0 canonical suffix 2-gram AND 3-gram (1200/1200).
#   - alter_1..3 differ from BOTH train_0 AND train_1 canonical suffix 2-gram AND 3-gram (1200/1200).
NEW_TEMPLATES = {
    "born_in": {
        "near": {
            "preserve_1": "Place of birth of {entity} is",
            "preserve_2": "City of birth for {entity} is",
            "preserve_3": "Recorded birthplace of {entity} is",
            "alter_1": "The birth city of {entity} was",
            "alter_2": "The birthplace of {entity} remains",
            "alter_3": "Birthplace listed for {entity}, namely",
        },
        "far": {
            "preserve_1": "{entity} was originally born in the city of",
            "preserve_2": "{entity} was officially born in the city of",
            "preserve_3": "Records state {entity} was born in the city of",
            "alter_1": "{entity} was originally born inside the town called",
            "alter_2": "{entity} has an official birthplace recorded inside",
            "alter_3": "Biographical records note {entity} was originally born inside",
        },
    },
    "works_as": {
        "near": {
            "preserve_1": "Occupation of {entity} is",
            "preserve_2": "Career title of {entity} is",
            "preserve_3": "Official profession of {entity} is",
            "alter_1": "The job title of {entity} was",
            "alter_2": "The occupation of {entity} remains",
            "alter_3": "Profession listed for {entity}, namely",
        },
        "far": {
            "preserve_1": "{entity} has previously worked as a",
            "preserve_2": "{entity} has formally worked as a",
            "preserve_3": "Public records confirm {entity} has long worked as a",
            "alter_1": "{entity} has spent decades holding the position of",
            "alter_2": "{entity} has long earned a living serving as an experienced",
            "alter_3": "Official directories list {entity} under the occupational title of",
        },
    },
    "trades_material": {
        "near": {
            "preserve_1": "Core commodity of {entity} is",
            "preserve_2": "Primary trade good of {entity} is",
            "preserve_3": "Main traded material of {entity} is",
            "alter_1": "The main commodity of {entity} was",
            "alter_2": "The traded material of {entity} remains",
            "alter_3": "Primary trade good for {entity}, namely",
        },
        "far": {
            "preserve_1": "{entity} manages a commercial house trading in",
            "preserve_2": "{entity} founded a merchant house trading in",
            "preserve_3": "Guild ledgers link {entity} to a house trading in",
            "alter_1": "{entity} earns steady profits by buying and selling",
            "alter_2": "{entity} operates wholesale merchant routes dealing mostly with",
            "alter_3": "Trade registries record {entity} as chiefly dealing with",
        },
    },
    "studies_field": {
        "near": {
            "preserve_1": "Scholarly field of {entity} is",
            "preserve_2": "Academic specialty of {entity} is",
            "preserve_3": "Primary research discipline of {entity} is",
            "alter_1": "The research field of {entity} was",
            "alter_2": "The scholarly discipline of {entity} remains",
            "alter_3": "Academic field for {entity}, namely",
        },
        "far": {
            "preserve_1": "{entity} delivers graduate university courses in",
            "preserve_2": "{entity} chairs specialized university courses in",
            "preserve_3": "Faculty catalogs list {entity} leading university courses in",
            "alter_1": "{entity} publishes peer-reviewed scholarly monographs strictly about",
            "alter_2": "{entity} directs academic research seminars dedicated toward",
            "alter_3": "University records show {entity} teaches advanced courses on",
        },
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_json_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def get_source_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def strip_train_template_to_prefix(train_text: str, value: str) -> str:
    suffix = f" {value}."
    assert train_text.endswith(suffix), f"Unexpected train_text format: {train_text!r} vs value {value!r}"
    return train_text[:-len(suffix)]


def build_and_verify_template_manifest(facts: list[dict], tokenizer, base_dir: str, out_path: Path | None = None) -> tuple[dict, str]:
    """
    Validate ALL 2,400 new template instantiations against tokenizer & canonical collapse map:
      1. Gold single-token boundary preserved.
      2. Near distance <= 2 and Far distance >= 4 for 2400/2400 prompts (P0-2).
      3. Preserve templates match train_0 canonical 2-gram & 3-gram suffix (1200/1200).
      4. Alter templates differ from BOTH train_0 AND train_1 canonical 2-gram & 3-gram suffix (1200/1200).
    Returns (manifest_dict, template_sha256).
    """
    bos = tokenizer.get_bos_token_id()
    can, _ = build_canonical_collapse_map(
        tokenizer=tokenizer,
        save_path=os.path.join(base_dir, "tokenizer", "engram_canonical_map.pkl"),
    )

    sample_entries = {}
    checks = {"total_new": 0, "dist_ok": 0, "preserve_2g_ok": 0, "preserve_3g_ok": 0, "alter_2g_ok": 0, "alter_3g_ok": 0, "gold_tok_ok": 0}
    dist_ranges = {"near": [10**9, -1], "far": [10**9, -1]}

    for f in facts:
        fmt = f["format"]
        rel = f["relation"]
        ent = f["entity"]
        val = f["value"]
        gold = int(f["gold_token_id"])
        t0_ids = tokenizer.encode(strip_train_template_to_prefix(f["train_texts"][0], val), prepend=bos)
        t1_ids = tokenizer.encode(strip_train_template_to_prefix(f["train_texts"][1], val), prepend=bos)
        t0_2g = tuple(int(can[x]) for x in t0_ids[-2:])
        t0_3g = tuple(int(can[x]) for x in t0_ids[-3:])
        t1_2g = tuple(int(can[x]) for x in t1_ids[-2:])
        t1_3g = tuple(int(can[x]) for x in t1_ids[-3:])

        for k, tpl in NEW_TEMPLATES[rel][fmt].items():
            prompt = tpl.format(entity=ent)
            ids = tokenizer.encode(prompt, prepend=bos)
            full_ids = tokenizer.encode(prompt + " " + val, prepend=bos)
            assert full_ids[:-1] == ids and full_ids[-1] == gold, f"Gold token boundary broken on {rel}/{fmt}/{k} fact {f['fact_id']}"
            checks["gold_tok_ok"] += 1

            tail_tid, dist = _tail_distance_in_prompt(tokenizer, prompt, ent)
            assert tail_tid == int(f["entity_last_token_id"]), f"Entity tail token changed on {rel}/{fmt}/{k} fact {f['fact_id']}"
            dist_ranges[fmt][0] = min(dist_ranges[fmt][0], dist)
            dist_ranges[fmt][1] = max(dist_ranges[fmt][1], dist)
            if fmt == "near":
                assert dist <= 2, f"P0-2 VIOLATION: near dist={dist} > 2 on {rel}/{fmt}/{k} ({prompt!r})"
            else:
                assert dist >= 4, f"P0-2 VIOLATION: far dist={dist} < 4 on {rel}/{fmt}/{k} ({prompt!r})"
            checks["dist_ok"] += 1
            checks["total_new"] += 1

            c2 = tuple(int(can[x]) for x in ids[-2:])
            c3 = tuple(int(can[x]) for x in ids[-3:])
            if k.startswith("preserve_"):
                assert c2 == t0_2g, f"Preserve 2g mismatch on {rel}/{fmt}/{k} fact {f['fact_id']}"
                assert c3 == t0_3g, f"Preserve 3g mismatch on {rel}/{fmt}/{k} fact {f['fact_id']}"
                checks["preserve_2g_ok"] += 1
                checks["preserve_3g_ok"] += 1
            else:
                assert c2 != t0_2g and c2 != t1_2g, f"Alter 2g collided on {rel}/{fmt}/{k} fact {f['fact_id']}"
                assert c3 != t0_3g and c3 != t1_3g, f"Alter 3g collided on {rel}/{fmt}/{k} fact {f['fact_id']}"
                checks["alter_2g_ok"] += 1
                checks["alter_3g_ok"] += 1

            sk = f"{rel}.{fmt}.{k}"
            if sk not in sample_entries:
                sample_entries[sk] = {
                    "template": tpl,
                    "sample_entity": ent,
                    "sample_prompt": prompt,
                    "sample_token_ids": ids,
                    "sample_tail_distance": dist,
                }

    assert checks["total_new"] == 2400 and checks["dist_ok"] == 2400
    assert checks["preserve_2g_ok"] == 1200 and checks["preserve_3g_ok"] == 1200
    assert checks["alter_2g_ok"] == 1200 and checks["alter_3g_ok"] == 1200

    tpl_sha = sha256_json_obj(NEW_TEMPLATES)
    tpl_manifest = {
        "experiment_version": EXPERIMENT_VERSION,
        "template_sha256": tpl_sha,
        "templates": NEW_TEMPLATES,
        "verification_checks": checks,
        "distance_ranges": dist_ranges,
        "sample_tokenizations": sample_entries,
    }
    if out_path is not None:
        atomic_write_json(out_path, tpl_manifest)
    return tpl_manifest, tpl_sha


def load_model_readonly(ckpt_dir: Path, step: int, device: torch.device, tokenizer, base_dir: str):
    model_data, _, meta_data = load_checkpoint(str(ckpt_dir), step, device, load_optimizer=False, rank=0)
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
    return model, meta_data


def load_and_verify_supervised_exposures(replay_dir: Path, depth: int, meta_data: dict | None = None) -> tuple[dict[int, dict], str]:
    """
    Load exact supervised & registered exposures from replay_d{depth}.json (P0-2 & P1-2).
    Strictly verifies depth, expected_iters, expected_tokens, exact 0..399 fact_ids, AND
    when meta_data is supplied, asserts 0/400 mismatch against meta_data['fact_exposures']!
    Returns (supervised_map, replay_sha256).
    """
    rp = replay_dir / f"replay_d{depth}.json"
    if not rp.is_file():
        raise FileNotFoundError(
            f"Missing exact replay file {rp}! Run scripts/replay_all_depths.py --depths {depth} first "
            f"(refusing silent fallback to nominal train_reps)."
        )
    replay_sha = sha256_file(rp)
    data = json.loads(rp.read_text(encoding="utf-8"))
    preset = CLOUD_PRESETS[depth]
    if int(data.get("depth", -1)) != depth:
        raise RuntimeError(f"REPLAY DEPTH MISMATCH in {rp}: file depth={data.get('depth')} != requested depth={depth}")
    if int(data.get("steps", -1)) != preset["expected_iters"]:
        raise RuntimeError(f"REPLAY STEPS MISMATCH in {rp}: {data.get('steps')} != {preset['expected_iters']}")
    if int(data.get("total_tokens", -1)) != preset["expected_tokens"]:
        raise RuntimeError(f"REPLAY TOKENS MISMATCH in {rp}: {data.get('total_tokens')} != {preset['expected_tokens']}")

    rows = data.get("per_fact_exposures", [])
    if len(rows) != 400:
        raise RuntimeError(f"REPLAY FACT COUNT MISMATCH in {rp}: len={len(rows)} != 400")
    out = {}
    sum_sup = 0
    sum_t0 = 0
    sum_t1 = 0
    for row in rows:
        fid = int(row["fact_id"])
        t0_c = int(row["supervised_template0"])
        t1_c = int(row["supervised_template1"])
        sup_c = int(row["supervised_total"])
        reg_c = int(row["registered_after_prefetch"])
        if t0_c < 0 or t1_c < 0 or sup_c != t0_c + t1_c:
            raise RuntimeError(f"REPLAY CORRUPT TEMPLATE SUM on fact {fid}: sup={sup_c} != t0({t0_c})+t1({t1_c})")
        if sup_c > reg_c:
            raise RuntimeError(f"REPLAY CORRUPT EXPOSURE on fact {fid}: supervised({sup_c}) > registered({reg_c})")
        sum_sup += sup_c
        sum_t0 += t0_c
        sum_t1 += t1_c
        out[fid] = {
            "supervised_total": sup_c,
            "supervised_template0": t0_c,
            "supervised_template1": t1_c,
            "registered_after_prefetch": reg_c,
            "original_bin": row["original_bin"],
            "corrected_bin": row["corrected_bin"],
        }
    if set(out.keys()) != set(range(400)):
        raise RuntimeError(f"REPLAY FACT_ID SET MISMATCH in {rp}")
    if sum_sup != int(data.get("supervised_gold_total", -1)):
        raise RuntimeError(f"REPLAY TOTAL SUM MISMATCH in {rp}: sum(per_fact)={sum_sup} != supervised_gold_total={data.get('supervised_gold_total')}")
    tpl_totals = data.get("supervised_template_totals")
    if not isinstance(tpl_totals, list) or len(tpl_totals) != 2 or int(tpl_totals[0]) != sum_t0 or int(tpl_totals[1]) != sum_t1:
        raise RuntimeError(f"REPLAY TEMPLATE TOTALS MISMATCH in {rp}: ({sum_t0},{sum_t1}) vs {tpl_totals}")

    if meta_data is not None:
        meta_exp = meta_data.get("fact_exposures")
        if not meta_exp:
            raise RuntimeError("Checkpoint meta missing fact_exposures (cannot cross-verify against replay!)")
        mismatches = []
        for fid in range(400):
            m_val = int(meta_exp.get(str(fid), meta_exp.get(fid, 0)))
            r_val = out[fid]["registered_after_prefetch"]
            if m_val != r_val:
                mismatches.append((fid, m_val, r_val))
        if mismatches:
            raise RuntimeError(
                f"REPLAY vs META REGISTERED EXPOSURE MISMATCH for d{depth}: {len(mismatches)}/400 facts differ "
                f"(first 3: {mismatches[:3]}). Refusing cross-depth or corrupted replay input!"
            )
    return out, replay_sha


# =============================================================================
# EXP 1: Multi-window Validation BPB (w0 original + w1..w4 fresh non-overlapping)
# =============================================================================
def materialize_val_windows(tokenizer, eval_bs: int, n_windows: int = 5, window_tokens: int = 262144) -> list[dict]:
    T = 2048
    tokens_per_batch = eval_bs * T
    assert window_tokens % tokens_per_batch == 0
    steps_per_win = window_tokens // tokens_per_batch

    val_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, eval_bs, T, split="val", device="cpu"
    )
    windows = []
    seen_hashes = set()
    for wi in range(n_windows):
        batches = []
        h = hashlib.sha256()
        start_state = None
        end_state = None
        for _ in range(steps_per_win):
            x, y, st = next(val_loader)
            xc = x.clone()
            yc = y.clone()
            if start_state is None:
                start_state = dict(st)
            end_state = dict(st)
            h.update(xc.numpy().tobytes())
            h.update(yc.numpy().tobytes())
            batches.append((xc, yc))
        digest = h.hexdigest()
        assert digest not in seen_hashes, f"Validation window {wi} collided with an earlier window (reset bug)!"
        seen_hashes.add(digest)
        windows.append({
            "window_idx": wi,
            "label": "w0_orig" if wi == 0 else f"w{wi}_fresh",
            "eval_bs": eval_bs,
            "steps": steps_per_win,
            "tokens": window_tokens,
            "start_state": start_state,
            "end_state": end_state,
            "sha256_xy": digest,
            "batches": batches,
        })
    return windows


@torch.no_grad()
def run_exp1_multi_val_bpb(
    model: GPT,
    windows: list[dict],
    token_bytes: torch.Tensor,
    device: torch.device,
    orig_val_bpb: float | None = None,
    repro_tol: float = 5e-4,
) -> dict:
    model.eval()
    per_window = []
    total_nats_all = 0.0
    total_bytes_all = 0
    total_nats_fresh = 0.0
    total_bytes_fresh = 0

    for w in windows:
        w_nats = torch.tensor(0.0, dtype=torch.float32, device=device)
        w_bytes = torch.tensor(0, dtype=torch.int64, device=device)
        for xc, yc in w["batches"]:
            x = xc.to(device, non_blocking=True)
            y = yc.to(device, non_blocking=True)
            loss2d = model(x, y, loss_reduction="none").view(-1)
            yf = y.view(-1)
            if (yf.int() < 0).any():
                valid = yf >= 0
                ys = torch.where(valid, yf, torch.zeros_like(yf))
                nb = torch.where(valid, token_bytes[ys], torch.zeros_like(yf, dtype=token_bytes.dtype))
            else:
                nb = token_bytes[yf]
            w_nats += (loss2d * (nb > 0)).sum()
            w_bytes += nb.sum()
        nats_val = float(w_nats.item())
        bytes_val = int(w_bytes.item())
        bpb_val = nats_val / (math.log(2.0) * bytes_val)
        per_window.append({
            "window_idx": w["window_idx"],
            "label": w["label"],
            "tokens": w["tokens"],
            "valid_bytes": bytes_val,
            "total_nats": nats_val,
            "bpb": bpb_val,
            "start_state": w["start_state"],
            "end_state": w["end_state"],
            "sha256_xy": w["sha256_xy"],
        })
        total_nats_all += nats_val
        total_bytes_all += bytes_val
        if w["window_idx"] > 0:
            total_nats_fresh += nats_val
            total_bytes_fresh += bytes_val

    w0_bpb = per_window[0]["bpb"]
    assert orig_val_bpb is not None, "Missing orig_val_bpb for Exp 1 zero-intervention verification!"
    repro_diff = abs(w0_bpb - orig_val_bpb)
    repro_ok = (repro_diff <= repro_tol)
    if not repro_ok:
        raise RuntimeError(
            f"EXP1 ZERO-INTERVENTION REPRO FAILURE: w0_bpb={w0_bpb:.6f} vs orig={orig_val_bpb:.6f} "
            f"(diff={repro_diff:.6f} > tol={repro_tol})"
        )

    return {
        "experiment_type": "multi_val_bpb",
        "completed": True,
        "repro_check": {
            "orig_val_bpb": orig_val_bpb,
            "w0_repro_bpb": w0_bpb,
            "abs_diff": repro_diff,
            "tol": repro_tol,
            "passed": repro_ok,
        },
        "windows": per_window,
        "fresh4_byte_weighted_bpb": total_nats_fresh / (math.log(2.0) * total_bytes_fresh),
        "fresh4_total_bytes": total_bytes_fresh,
        "fresh4_total_nats": total_nats_fresh,
        "fresh4_mean_bpb": float(np.mean([w["bpb"] for w in per_window[1:]])),
        "fresh4_sd_bpb": float(np.std([w["bpb"] for w in per_window[1:]], ddof=1)),
        "all5_byte_weighted_bpb": total_nats_all / (math.log(2.0) * total_bytes_all),
        "all5_total_bytes": total_bytes_all,
    }


# =============================================================================
# EXP 2: Multi-Template Paraphrase + Suffix Match + Wrong-Relation Control
# =============================================================================
def _build_exp2_prompts(facts: list[dict], tokenizer, actual_exposures: dict, supervised_map: dict | None = None) -> list[dict]:
    bos = tokenizer.get_bos_token_id()
    wrong_rel_tpl = {}
    for f in facts:
        key = (f["relation"], f["format"])
        if key not in wrong_rel_tpl:
            p0 = strip_train_template_to_prefix(f["train_texts"][0], f["value"])
            wrong_rel_tpl[key] = p0.replace(f["entity"], "{entity}")

    rows = []
    for f in facts:
        fid = int(f["fact_id"])
        fmt = f["format"]
        rel = f["relation"]
        ent = f["entity"]
        val = f["value"]
        gold = int(f["gold_token_id"])
        if not actual_exposures:
            raise RuntimeError("Missing/empty fact_exposures in checkpoint metadata (no silent nominal fallback)")
        if int(f["train_reps"]) > 0 and (str(fid) not in actual_exposures and fid not in actual_exposures):
            raise RuntimeError(f"Missing fact_exposures for planned seen fact_id={fid} in checkpoint metadata")
        aexp = int(actual_exposures.get(str(fid), actual_exposures.get(fid, 0)))
        abin = actual_exposure_bin(aexp)
        sexp = supervised_map[fid]["supervised_total"] if supervised_map else None
        sbin = actual_exposure_bin(sexp) if sexp is not None else None

        t0_prompt = strip_train_template_to_prefix(f["train_texts"][0], val)
        t1_prompt = strip_train_template_to_prefix(f["train_texts"][1], val)
        assert t0_prompt == f["eval_exact_prompt"]

        wrong_rel = WRONG_RELATION_NEXT[rel]
        wr_prompt = wrong_rel_tpl[(wrong_rel, fmt)].format(entity=ent)

        conds = [
            ("train_0", "train", t0_prompt, rel),
            ("train_1", "train", t1_prompt, rel),
            ("orig_para", "orig_paraphrase", f["eval_paraphrase_prompt"], rel),
        ]
        for k, tpl in NEW_TEMPLATES[rel][fmt].items():
            grp = "new_preserve" if k.startswith("preserve_") else "new_alter"
            conds.append((k, grp, tpl.format(entity=ent), rel))
        conds.append(("wrong_relation", "wrong_relation", wr_prompt, wrong_rel))

        for cond_name, cond_group, prompt_txt, asked_rel in conds:
            ids = tokenizer.encode(prompt_txt, prepend=bos)
            _, dist = _tail_distance_in_prompt(tokenizer, prompt_txt, ent)
            if fmt == "near":
                assert dist <= 2, f"Distance constraint violated on near {cond_name} fact {fid}: {dist}"
            else:
                assert dist >= 4, f"Distance constraint violated on far {cond_name} fact {fid}: {dist}"
            rows.append({
                "fact_id": fid,
                "format": fmt,
                "tier": f["tier"],
                "relation": rel,
                "asked_relation": asked_rel,
                "actual_exposures": aexp,
                "actual_bin": abin,
                "supervised_exposures": sexp,
                "corrected_bin": sbin,
                "tail_distance": dist,
                "gold_token_id": gold,
                "cond": cond_name,
                "cond_group": cond_group,
                "ids": ids,
            })
    assert len(rows) == 4000
    return rows


@torch.no_grad()
def run_exp2_multi_template(
    model: GPT,
    tokenizer,
    manifest: dict,
    device: torch.device,
    actual_exposures: dict,
    orig_facts_items_path: Path,
    supervised_map: dict | None = None,
    batch_size: int = 32,
) -> dict:
    assert orig_facts_items_path and orig_facts_items_path.is_file(), f"Missing orig_facts_items_path: {orig_facts_items_path}"
    model.eval()
    bos = tokenizer.get_bos_token_id()
    facts = manifest["facts"]
    rel_gold_pools = defaultdict(set)
    for f in facts:
        rel_gold_pools[f["relation"]].add(int(f["gold_token_id"]))

    rows = _build_exp2_prompts(facts, tokenizer, actual_exposures, supervised_map=supervised_map)
    has_engram = model.engram is not None
    layer_ids = list(model.engram.cfg.layer_ids) if has_engram else []
    n_head_per_ngram = model.engram.cfg.n_head_per_ngram if has_engram else 0

    results = []
    train0_hashes = {}
    rows_sorted = sorted(rows, key=lambda r: (0 if r["cond"] == "train_0" else 1, r["cond"], r["fact_id"]))

    for start in range(0, len(rows_sorted), batch_size):
        chunk = rows_sorted[start:start + batch_size]
        max_len = max(max(len(r["ids"]) for r in chunk), 2)
        input_ids = torch.full((len(chunk), max_len), bos, dtype=torch.long, device=device)
        last_pos = []
        for bi, r in enumerate(chunk):
            input_ids[bi, :len(r["ids"])] = torch.tensor(r["ids"], dtype=torch.long, device=device)
            last_pos.append(len(r["ids"]) - 1)

        logits = model(input_ids)
        batch_hashes = {}
        if has_engram:
            comp = model.engram.compress_ids(input_ids)
            for lid in layer_ids:
                batch_hashes[lid] = model.engram.hash_layer_torch(comp, lid).cpu().numpy()

        for bi, r in enumerate(chunk):
            pos = last_pos[bi]
            row_logits = logits[bi, pos]
            log_probs = F.log_softmax(row_logits, dim=-1)
            gold = r["gold_token_id"]
            gold_lp = float(log_probs[gold].item())
            top1_tid = int(torch.argmax(row_logits).item())
            is_top1 = int(top1_tid == gold)
            rank = int((row_logits > row_logits[gold]).sum().item()) + 1

            rec = {
                "fact_id": r["fact_id"],
                "format": r["format"],
                "tier": r["tier"],
                "relation": r["relation"],
                "asked_relation": r["asked_relation"],
                "actual_exposures": r["actual_exposures"],
                "actual_bin": r["actual_bin"],
                "supervised_exposures": r["supervised_exposures"],
                "corrected_bin": r["corrected_bin"],
                "tail_distance": r["tail_distance"],
                "cond": r["cond"],
                "cond_group": r["cond_group"],
                "gold_logprob": round(gold_lp, 6),
                "top1": is_top1,
                "rank": rank,
                "top1_token_id": top1_tid,
                "top1_in_asked_rel_pool": int(top1_tid in rel_gold_pools[r["asked_relation"]]),
                "top1_in_orig_rel_pool": int(top1_tid in rel_gold_pools[r["relation"]]),
            }

            if has_engram:
                cur_h = {lid: batch_hashes[lid][bi, pos] for lid in layer_ids}
                if r["cond"] == "train_0":
                    train0_hashes[r["fact_id"]] = cur_h
                    rec["lookup_2g_exact_match"] = True
                    rec["lookup_3g_exact_match"] = True
                    rec["lookup_all_exact_match"] = True
                else:
                    ref_h = train0_hashes[r["fact_id"]]
                    m2 = all(np.array_equal(cur_h[lid][:n_head_per_ngram], ref_h[lid][:n_head_per_ngram]) for lid in layer_ids)
                    m3 = all(np.array_equal(cur_h[lid][n_head_per_ngram:], ref_h[lid][n_head_per_ngram:]) for lid in layer_ids)
                    rec["lookup_2g_exact_match"] = bool(m2)
                    rec["lookup_3g_exact_match"] = bool(m3)
                    rec["lookup_all_exact_match"] = bool(m2 and m3)

            results.append(rec)

    assert len(results) == 4000 and len({(x["fact_id"], x["cond"]) for x in results}) == 4000

    # Zero-intervention reproduction check against saved facts_items.json
    orig = json.loads(orig_facts_items_path.read_text(encoding="utf-8"))
    repro_check = {"available": True, "passed": True}
    for kind, cname in (("exact", "train_0"), ("paraphrase", "orig_para")):
        omap = {int(x["fact_id"]): x for x in orig[kind]}
        cmap = {int(x["fact_id"]): x for x in results if x["cond"] == cname}
        assert len(cmap) == 400
        lp_diffs = [abs(cmap[i]["gold_logprob"] - float(omap[i]["gold_logprob"])) for i in range(400)]
        t1_diffs = sum(1 for i in range(400) if int(cmap[i]["top1"]) != int(omap[i]["top1"]))
        mean_lp = float(np.mean(lp_diffs))
        repro_check[kind] = {"mean_abs_lp_diff": round(mean_lp, 6), "max_abs_lp_diff": round(max(lp_diffs), 6), "top1_mismatches": t1_diffs}
        if mean_lp > 5e-3 or t1_diffs > 2:
            raise RuntimeError(
                f"EXP2 ZERO-INTERVENTION REPRO FAILURE ({kind}): mean_lp_diff={mean_lp:.6f}, top1_mismatches={t1_diffs}"
            )

    # Aggregate summary by (cond_group / cond, format, actual_bin + all_bins)
    agg = {}
    groups = defaultdict(list)
    for rec in results:
        for ab in (rec["actual_bin"], "all_bins"):
            groups[(rec["cond_group"], rec["format"], ab)].append(rec)
            groups[(f"cond:{rec['cond']}", rec["format"], ab)].append(rec)

    for (grp, fmt, abin), arr in sorted(groups.items()):
        entry = {
            "n": len(arr),
            "top1_acc": round(float(np.mean([x["top1"] for x in arr])), 5),
            "top1_count": int(sum(x["top1"] for x in arr)),
            "mean_gold_logprob": round(float(np.mean([x["gold_logprob"] for x in arr])), 5),
            "median_rank": round(float(np.median([x["rank"] for x in arr])), 2),
            "top1_in_asked_rel_pool": round(float(np.mean([x["top1_in_asked_rel_pool"] for x in arr])), 5),
            "top1_in_orig_rel_pool": round(float(np.mean([x["top1_in_orig_rel_pool"] for x in arr])), 5),
        }
        if has_engram:
            entry["lookup_2g_match_rate"] = round(float(np.mean([x["lookup_2g_exact_match"] for x in arr])), 5)
            entry["lookup_3g_match_rate"] = round(float(np.mean([x["lookup_3g_exact_match"] for x in arr])), 5)
            entry["lookup_all_match_rate"] = round(float(np.mean([x["lookup_all_exact_match"] for x in arr])), 5)
        agg.setdefault(grp, {}).setdefault(fmt, {})[abin] = entry

    return {
        "experiment_type": "multi_template_paraphrase",
        "completed": True,
        "repro_check": repro_check,
        "summary": agg,
        "per_item": results,
    }


# =============================================================================
# EXP 3: Gate Recording + Mandatory Unrounded Self-Injection Check + Gate Swap
# =============================================================================
@contextmanager
def engram_gate_hook(model: GPT, inject_spec: dict | None = None):
    """
    Wrap EngramLayer.forward to record raw unrounded gate values, lookup/v/out norms,
    and optionally inject raw gate tensors at exact (batch_idx, pos) positions.
    """
    captured = {}
    originals = {}
    for lid_str, mod in model.engram.layers_module.items():
        originals[lid_str] = mod.forward

        def _make_fwd(m, lk):
            def _fwd(hidden_states, embeddings):
                e_t = embeddings.flatten(start_dim=-2)
                k_t = m.key_proj(e_t)
                v_t = m.value_proj(e_t)
                h = hidden_states.to(k_t.dtype)
                gate = (m.q_norm(h) * m.k_norm(k_t)).sum(dim=-1) / math.sqrt(m.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gate = gate.sigmoid().unsqueeze(-1)  # [B, T, 1]
                if inject_spec is not None and lk in inject_spec:
                    pos_list, inj_vals = inject_spec[lk]
                    gate = gate.clone()
                    inj_cast = inj_vals.to(device=gate.device, dtype=gate.dtype)
                    for bi, p in enumerate(pos_list):
                        gate[bi, p, 0] = inj_cast[bi]
                v_gated = gate * v_t
                if m.short_conv is not None:
                    y = m.short_conv(m.short_conv_norm(v_gated)) + v_gated
                else:
                    y = v_gated
                captured[lk] = {
                    "gate_raw": gate.squeeze(-1).detach().clone(),  # exact native dtype & precision
                    "gate_f32": gate.squeeze(-1).detach().float().cpu(),
                    "lookup_norm": e_t.detach().float().norm(dim=-1).cpu(),
                    "v_norm": v_t.detach().float().norm(dim=-1).cpu(),
                    "out_norm": y.detach().float().norm(dim=-1).cpu(),
                }
                return y.to(hidden_states.dtype)
            return _fwd

        mod.forward = _make_fwd(mod, lid_str)

    try:
        yield captured
    finally:
        for lid_str, orig_fn in originals.items():
            model.engram.layers_module[lid_str].forward = orig_fn


@torch.no_grad()
def run_exp3_gate_record_and_swap(
    model: GPT,
    tokenizer,
    manifest: dict,
    device: torch.device,
    actual_exposures: dict,
    orig_facts_items_path: Path,
    supervised_map: dict | None = None,
    batch_size: int = 32,
    identity_logit_tol: float = 1e-4,
) -> dict:
    assert model.engram is not None
    assert orig_facts_items_path and orig_facts_items_path.is_file()
    model.eval()
    bos = tokenizer.get_bos_token_id()
    facts = manifest["facts"]
    layer_keys = list(model.engram.layers_module.keys())

    meta_rows = []
    by_fbr = defaultdict(list)
    by_fb = defaultdict(list)
    for f in facts:
        fid = int(f["fact_id"])
        if not actual_exposures:
            raise RuntimeError("Missing/empty fact_exposures in checkpoint metadata")
        if int(f["train_reps"]) > 0 and (str(fid) not in actual_exposures and fid not in actual_exposures):
            raise RuntimeError(f"Missing fact_exposures for planned seen fact_id={fid}")
        aexp = int(actual_exposures.get(str(fid), actual_exposures.get(fid, 0)))
        abin = actual_exposure_bin(aexp)
        sexp = supervised_map[fid]["supervised_total"] if supervised_map else None
        r = {
            "fact_id": fid,
            "format": f["format"],
            "tier": f["tier"],
            "relation": f["relation"],
            "actual_exp": aexp,
            "actual_bin": abin,
            "supervised_exp": sexp,
            "gold": int(f["gold_token_id"]),
            "exact_ids": tokenizer.encode(f["eval_exact_prompt"], prepend=bos),
            "para_ids": tokenizer.encode(f["eval_paraphrase_prompt"], prepend=bos),
        }
        meta_rows.append(r)
        by_fbr[(r["format"], r["actual_bin"], r["relation"])].append(fid)
        by_fb[(r["format"], r["actual_bin"])].append(fid)

    donor_map = {}
    donor_same_rel = {}
    for r in meta_rows:
        fid = r["fact_id"]
        pool = by_fbr[(r["format"], r["actual_bin"], r["relation"])]
        if len(pool) >= 2:
            donor_map[fid] = pool[(pool.index(fid) + 1) % len(pool)]
            donor_same_rel[fid] = True
        else:
            pool2 = by_fb[(r["format"], r["actual_bin"])]
            donor_map[fid] = pool2[(pool2.index(fid) + 1) % len(pool2)]
            donor_same_rel[fid] = False

    def _eval_batch_with_hook(ids_key: str, get_inj=None, return_full_logits: bool = False):
        recs = {}
        raw_gates = {lk: {} for lk in layer_keys}
        full_logits = {} if return_full_logits else None
        for start in range(0, len(meta_rows), batch_size):
            chunk = meta_rows[start:start + batch_size]
            max_len = max(max(len(r[ids_key]) for r in chunk), 2)
            input_ids = torch.full((len(chunk), max_len), bos, dtype=torch.long, device=device)
            last_pos = []
            for bi, r in enumerate(chunk):
                input_ids[bi, :len(r[ids_key])] = torch.tensor(r[ids_key], dtype=torch.long, device=device)
                last_pos.append(len(r[ids_key]) - 1)
            inj = get_inj(chunk, last_pos) if get_inj is not None else None
            with engram_gate_hook(model, inject_spec=inj) as cap:
                logits = model(input_ids)
            for bi, r in enumerate(chunk):
                pos = last_pos[bi]
                row_logits = logits[bi, pos]
                lp = float(F.log_softmax(row_logits, dim=-1)[r["gold"]].item())
                t1 = int(torch.argmax(row_logits).item() == r["gold"])
                rk = int((row_logits > row_logits[r["gold"]]).sum().item()) + 1
                lstats = {}
                for lk in layer_keys:
                    raw_gates[lk][r["fact_id"]] = cap[lk]["gate_raw"][bi, pos].detach().clone()
                    lstats[lk] = {
                        "gate": round(float(cap[lk]["gate_f32"][bi, pos].item()), 6),
                        "lookup_norm": round(float(cap[lk]["lookup_norm"][bi, pos].item()), 6),
                        "v_norm": round(float(cap[lk]["v_norm"][bi, pos].item()), 6),
                        "out_norm": round(float(cap[lk]["out_norm"][bi, pos].item()), 6),
                    }
                recs[r["fact_id"]] = {"gold_logprob": round(lp, 6), "top1": t1, "rank": rk, "layers": lstats}
                if return_full_logits:
                    full_logits[r["fact_id"]] = row_logits.detach().float().cpu()
        return recs, raw_gates, full_logits

    # Baseline normal exact & paraphrase (recording raw unrounded gate tensors + full logits)
    ex_norm, ex_raw_gates, ex_full_logits = _eval_batch_with_hook("exact_ids", None, return_full_logits=True)
    pa_norm, pa_raw_gates, pa_full_logits = _eval_batch_with_hook("para_ids", None, return_full_logits=True)

    # 1. Zero-intervention reproduction check against saved facts_items.json
    orig = json.loads(orig_facts_items_path.read_text(encoding="utf-8"))
    repro_check = {"available": True, "passed": True}
    for kind, recs in (("exact", ex_norm), ("paraphrase", pa_norm)):
        omap = {int(x["fact_id"]): x for x in orig[kind]}
        lp_diffs = [abs(recs[i]["gold_logprob"] - float(omap[i]["gold_logprob"])) for i in range(400)]
        t1_diffs = sum(1 for i in range(400) if int(recs[i]["top1"]) != int(omap[i]["top1"]))
        mean_lp = float(np.mean(lp_diffs))
        repro_check[kind] = {"mean_abs_lp_diff": round(mean_lp, 6), "max_abs_lp_diff": round(max(lp_diffs), 6), "top1_mismatches": t1_diffs}
        if mean_lp > 5e-3 or t1_diffs > 2:
            raise RuntimeError(f"EXP3 ZERO-INTERVENTION REPRO FAILURE ({kind}): mean_lp={mean_lp:.6f}, t1_diff={t1_diffs}")

    # Helper using RAW UNROUNDED gate tensors (P0-3)
    def _make_raw_inj(raw_gate_src, target_layers, use_donor: bool = False):
        def _fn(chunk, last_pos):
            spec = {}
            for lk in target_layers:
                vals = torch.stack([
                    raw_gate_src[lk][donor_map[r["fact_id"]] if use_donor else r["fact_id"]]
                    for r in chunk
                ])
                spec[lk] = (last_pos, vals)
            return spec
        return _fn

    # 2. Mandatory P0-3 self-injection identity checks (same input, same batch, unrounded raw gates)
    ex_self, ex_self_gates, ex_self_logits = _eval_batch_with_hook(
        "exact_ids", _make_raw_inj(ex_raw_gates, layer_keys, use_donor=False), return_full_logits=True
    )
    pa_self, pa_self_gates, pa_self_logits = _eval_batch_with_hook(
        "para_ids", _make_raw_inj(pa_raw_gates, layer_keys, use_donor=False), return_full_logits=True
    )

    ex_max_logit_err = max(float((ex_self_logits[i] - ex_full_logits[i]).abs().max().item()) for i in range(400))
    pa_max_logit_err = max(float((pa_self_logits[i] - pa_full_logits[i]).abs().max().item()) for i in range(400))
    ex_max_gate_err = max(
        float((ex_self_gates[lk][i].float() - ex_raw_gates[lk][i].float()).abs().item())
        for lk in layer_keys for i in range(400)
    )
    pa_max_gate_err = max(
        float((pa_self_gates[lk][i].float() - pa_raw_gates[lk][i].float()).abs().item())
        for lk in layer_keys for i in range(400)
    )
    identity_passed = (
        ex_max_logit_err <= identity_logit_tol
        and pa_max_logit_err <= identity_logit_tol
        and ex_max_gate_err == 0.0
        and pa_max_gate_err == 0.0
    )
    self_injection_identity_check = {
        "exact_max_abs_logit_diff": round(ex_max_logit_err, 8),
        "para_max_abs_logit_diff": round(pa_max_logit_err, 8),
        "exact_max_abs_gate_diff": ex_max_gate_err,
        "para_max_abs_gate_diff": pa_max_gate_err,
        "tol": identity_logit_tol,
        "passed": identity_passed,
    }
    if not identity_passed:
        raise RuntimeError(f"EXP3 P0-3 SELF-INJECTION IDENTITY FAILURE: {self_injection_identity_check}")

    # 3. Intervention conditions (using raw unrounded gate tensors)
    conditions = {
        "exact_normal": ex_norm,
        "para_normal": pa_norm,
        "exact_inject_own_exact_all": ex_self,
        "para_inject_own_para_all": pa_self,
        "para_inject_same_exact_all": _eval_batch_with_hook("para_ids", _make_raw_inj(ex_raw_gates, layer_keys, use_donor=False))[0],
        "para_inject_other_exact_all": _eval_batch_with_hook("para_ids", _make_raw_inj(ex_raw_gates, layer_keys, use_donor=True))[0],
        "exact_inject_same_para_all": _eval_batch_with_hook("exact_ids", _make_raw_inj(pa_raw_gates, layer_keys, use_donor=False))[0],
    }
    for lk in layer_keys:
        conditions[f"para_inject_same_exact_L{lk}"] = _eval_batch_with_hook("para_ids", _make_raw_inj(ex_raw_gates, [lk], use_donor=False))[0]
        conditions[f"para_inject_other_exact_L{lk}"] = _eval_batch_with_hook("para_ids", _make_raw_inj(ex_raw_gates, [lk], use_donor=True))[0]

    # Summarize by (format, actual_bin)
    summary = {}
    for fmt in ("near", "far"):
        summary[fmt] = {}
        bins = defaultdict(list)
        for r in meta_rows:
            if r["format"] == fmt:
                bins[r["actual_bin"]].append(r["fact_id"])
        for abin, fids in sorted(bins.items()):
            cond_agg = {}
            for cname, crecs in conditions.items():
                cond_agg[cname] = {
                    "top1_acc": round(float(np.mean([crecs[i]["top1"] for i in fids])), 5),
                    "mean_gold_logprob": round(float(np.mean([crecs[i]["gold_logprob"] for i in fids])), 5),
                    "median_rank": round(float(np.median([crecs[i]["rank"] for i in fids])), 2),
                }
            layer_agg = {}
            for lk in layer_keys:
                layer_agg[lk] = {
                    "gate_exact": round(float(np.mean([ex_norm[i]["layers"][lk]["gate"] for i in fids])), 5),
                    "gate_para": round(float(np.mean([pa_norm[i]["layers"][lk]["gate"] for i in fids])), 5),
                    "lookup_norm_exact": round(float(np.mean([ex_norm[i]["layers"][lk]["lookup_norm"] for i in fids])), 5),
                    "lookup_norm_para": round(float(np.mean([pa_norm[i]["layers"][lk]["lookup_norm"] for i in fids])), 5),
                    "v_norm_exact": round(float(np.mean([ex_norm[i]["layers"][lk]["v_norm"] for i in fids])), 5),
                    "v_norm_para": round(float(np.mean([pa_norm[i]["layers"][lk]["v_norm"] for i in fids])), 5),
                    "out_norm_exact": round(float(np.mean([ex_norm[i]["layers"][lk]["out_norm"] for i in fids])), 5),
                    "out_norm_para": round(float(np.mean([pa_norm[i]["layers"][lk]["out_norm"] for i in fids])), 5),
                }
            summary[fmt][abin] = {
                "n": len(fids),
                "same_minus_other_all_top1": round(
                    cond_agg["para_inject_same_exact_all"]["top1_acc"] - cond_agg["para_inject_other_exact_all"]["top1_acc"], 5
                ),
                "same_minus_other_all_lp": round(
                    cond_agg["para_inject_same_exact_all"]["mean_gold_logprob"] - cond_agg["para_inject_other_exact_all"]["mean_gold_logprob"], 5
                ),
                "conditions": cond_agg,
                "layers": layer_agg,
            }

    per_item = [
        {
            "fact_id": r["fact_id"],
            "format": r["format"],
            "tier": r["tier"],
            "relation": r["relation"],
            "actual_exp": r["actual_exp"],
            "actual_bin": r["actual_bin"],
            "supervised_exp": r["supervised_exp"],
            "donor_fact_id": donor_map[r["fact_id"]],
            "donor_same_relation": donor_same_rel[r["fact_id"]],
            "exact_layers": ex_norm[r["fact_id"]]["layers"],
            "para_layers": pa_norm[r["fact_id"]]["layers"],
            "scores": {
                cname: {"top1": crecs[r["fact_id"]]["top1"], "gold_logprob": crecs[r["fact_id"]]["gold_logprob"], "rank": crecs[r["fact_id"]]["rank"]}
                for cname, crecs in conditions.items()
            },
        }
        for r in meta_rows
    ]
    return {
        "experiment_type": "gate_record_and_swap",
        "completed": True,
        "repro_check": repro_check,
        "self_injection_identity_check": self_injection_identity_check,
        "layer_ids": layer_keys,
        "conditions_run": sorted(conditions.keys()),
        "summary": summary,
        "per_item": per_item,
    }


# =============================================================================
# EXP 4: Symmetric Targeted Table-Row Swap + Causal Layer/N-gram Sub-Ablations
# =============================================================================
def _paired_bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 20261224) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_pairs": int(len(arr)),
        "mean": round(float(arr.mean()), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "positive_pairs": int((arr > 0).sum()),
    }


@torch.no_grad()
def run_exp4_targeted_table_row_swap(
    model: GPT,
    tokenizer,
    manifest: dict,
    device: torch.device,
    actual_exposures: dict,
    supervised_map: dict,
    orig_facts_items_path: Path,
    max_pairs: int = 24,
    n_unrelated: int = 32,
    unrelated_tol: float = 1e-4,
    seed: int = 20261224,
) -> dict:
    assert model.engram is not None
    assert supervised_map and len(supervised_map) == 400, "P1-2: exact supervised_map from replay_d{depth}.json is required!"
    assert orig_facts_items_path and orig_facts_items_path.is_file()
    model.eval()
    bos = tokenizer.get_bos_token_id()
    facts = manifest["facts"]
    layer_ids = list(model.engram.cfg.layer_ids)
    n_head = int(model.engram.cfg.n_head_per_ngram)
    rng = random.Random(seed)

    sha_before = model.engram.table_checksums()

    # Precompute shifted absolute table row indices at answer pos & across entire prompt
    ans_rows = {}
    all_rows = {}
    prompt_ids = {}
    for f in facts:
        fid = int(f["fact_id"])
        ids = tokenizer.encode(f["eval_exact_prompt"], prepend=bos)
        prompt_ids[fid] = ids
        t_in = torch.tensor([ids], dtype=torch.long, device=device)
        comp = model.engram.compress_ids(t_in)
        ar = {}
        allr = {}
        for lid in layer_ids:
            tbl = model.engram.tables[str(lid)]
            h_idx = model.engram.hash_layer_torch(comp, lid)  # [1, T, 2*n_head]
            shifted = (h_idx + tbl.offsets.view(1, 1, -1))[0].cpu().tolist()
            ar[lid] = list(shifted[-1])
            allr[lid] = {r for row in shifted for r in row}
        ans_rows[fid] = ar
        all_rows[fid] = allr

    def _rows_disjoint_full(fid_a: int, fid_b: int) -> bool:
        """Require answer rows of A & B to be disjoint from each other AND from partner's entire prompt."""
        for lid in layer_ids:
            sa = set(ans_rows[fid_a][lid])
            sb = set(ans_rows[fid_b][lid])
            if (sa & sb) or (sa & all_rows[fid_b][lid]) or (sb & all_rows[fid_a][lid]):
                return False
        return True

    # P1-2: Pair entities using TRUE supervised_total exposures (recording registered too)
    near_high = []
    for f in facts:
        fid = int(f["fact_id"])
        sup_exp = int(supervised_map[fid]["supervised_total"])
        reg_exp = int(actual_exposures.get(str(fid), actual_exposures.get(fid, supervised_map[fid]["registered_after_prefetch"])))
        if f["format"] == "near" and actual_exposure_bin(sup_exp) == "high_actual(26+x)":
            near_high.append((fid, f["relation"], int(f["gold_token_id"]), sup_exp, reg_exp))

    by_rel = defaultdict(list)
    for item in near_high:
        by_rel[item[1]].append(item)

    pairs = []
    used = set()
    per_rel_cap = max(1, max_pairs // max(len(by_rel), 1))
    for rel in sorted(by_rel.keys()):
        cands = sorted(by_rel[rel], key=lambda x: (x[3], x[0]))  # sort by TRUE supervised exposure
        rel_pairs = []
        for i in range(len(cands)):
            fa, _, ga, sea, rea = cands[i]
            if fa in used:
                continue
            best_j = None
            best_de = 10**9
            for j in range(i + 1, len(cands)):
                fb, _, gb, seb, reb = cands[j]
                if fb in used or ga == gb:
                    continue
                if not _rows_disjoint_full(fa, fb):
                    continue
                de = abs(sea - seb)
                if de < best_de:
                    best_de = de
                    best_j = j
            if best_j is not None:
                fb, _, gb, seb, reb = cands[best_j]
                used.add(fa)
                used.add(fb)
                rel_pairs.append((fa, fb, rel, ga, gb, sea, seb, rea, reb, best_de))
                if len(rel_pairs) >= per_rel_cap:
                    break
        pairs.extend(rel_pairs)

    assert len(pairs) >= 4, f"Too few non-colliding entity pairs found ({len(pairs)})!"

    # Select unrelated control facts disjoint across their ENTIRE prompt from all swapped pair answer rows
    swapped_row_union = {lid: set() for lid in layer_ids}
    for fa, fb, *_ in pairs:
        for lid in layer_ids:
            swapped_row_union[lid].update(ans_rows[fa][lid])
            swapped_row_union[lid].update(ans_rows[fb][lid])

    unrelated_fids = []
    for f in facts:
        fid = int(f["fact_id"])
        if fid in used or f["format"] != "near":
            continue
        sup_exp = int(supervised_map[fid]["supervised_total"])
        if actual_exposure_bin(sup_exp) not in ("high_actual(26+x)", "med_actual(7-25x)"):
            continue
        if all(not (all_rows[fid][lid] & swapped_row_union[lid]) for lid in layer_ids):
            unrelated_fids.append(fid)
            if len(unrelated_fids) >= n_unrelated:
                break

    # P0-4: NEVER allow empty unrelated controls!
    assert len(unrelated_fids) >= 8, (
        f"EXP4 P0-4 FAILURE: found only {len(unrelated_fids)} disjoint unrelated control facts (< 8)!"
    )

    def _eval_fids(fids: list[int]) -> dict:
        max_len = max(max(len(prompt_ids[i]) for i in fids), 2)
        inp = torch.full((len(fids), max_len), bos, dtype=torch.long, device=device)
        pos = []
        for bi, fid in enumerate(fids):
            ids = prompt_ids[fid]
            inp[bi, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            pos.append(len(ids) - 1)
        logits = model(inp)
        out = {}
        for bi, fid in enumerate(fids):
            rl = logits[bi, pos[bi]]
            out[fid] = {
                "logits": rl.detach().float().cpu(),
                "log_probs": F.log_softmax(rl, dim=-1).detach().float().cpu(),
                "top1_tid": int(torch.argmax(rl).item()),
            }
        return out

    # Zero-intervention repro check on all pair + unrelated facts against saved facts_items.json
    orig_ex = {int(x["fact_id"]): x for x in json.loads(orig_facts_items_path.read_text(encoding="utf-8"))["exact"]}
    facts_by_id = {int(f["fact_id"]): f for f in facts}
    check_fids = sorted({fid for p in pairs for fid in (p[0], p[1])} | set(unrelated_fids))
    base_check = _eval_fids(check_fids)
    lp_diffs = [abs(float(base_check[i]["log_probs"][int(facts_by_id[i]["gold_token_id"])].item()) - float(orig_ex[i]["gold_logprob"])) for i in check_fids]
    t1_diffs = sum(1 for i in check_fids if int(base_check[i]["top1_tid"] == int(facts_by_id[i]["gold_token_id"])) != int(orig_ex[i]["top1"]))
    repro_check = {
        "n_checked": len(check_fids),
        "mean_abs_lp_diff": round(float(np.mean(lp_diffs)), 6),
        "max_abs_lp_diff": round(float(max(lp_diffs)), 6),
        "top1_mismatches": t1_diffs,
        "passed": (float(np.mean(lp_diffs)) <= 5e-3 and t1_diffs <= 1),
    }
    if not repro_check["passed"]:
        raise RuntimeError(f"EXP4 ZERO-INTERVENTION REPRO FAILURE: {repro_check}")

    base_unrelated = _eval_fids(unrelated_fids)

    def _run_swap_and_restore(swap_plan: dict[int, tuple[list[int], list[int]]], eval_pair_fids: list[int], base_ab: dict, check_unrel: bool = False):
        """
        Execute an in-memory swap according to swap_plan={lid: (rows_1, rows_2)},
        evaluate eval_pair_fids (and optionally unrelated_fids), restore bit-exact,
        and assert post-restore full-logit identity on eval_pair_fids.
        """
        backups = {}
        for lid, (r1, r2) in swap_plan.items():
            if not r1:
                continue
            assert len(r1) == len(r2) and len(set(r1) & set(r2)) == 0
            w = model.engram.tables[str(lid)].embedding.weight
            i1 = torch.tensor(r1, dtype=torch.long, device=w.device)
            i2 = torch.tensor(r2, dtype=torch.long, device=w.device)
            o1 = w[i1].clone()
            o2 = w[i2].clone()
            backups[lid] = (i1, o1, i2, o2)
            w[i1] = o2
            w[i2] = o1
        try:
            sw_res = _eval_fids(eval_pair_fids)
            unrel_res = _eval_fids(unrelated_fids) if check_unrel else None
        finally:
            for lid, (i1, o1, i2, o2) in backups.items():
                w = model.engram.tables[str(lid)].embedding.weight
                w[i1] = o1
                w[i2] = o2
                assert torch.equal(w[i1], o1) and torch.equal(w[i2], o2), "Swap restoration tensor mismatch!"

        restored = _eval_fids(eval_pair_fids)
        max_err = max(float((restored[fid]["logits"] - base_ab[fid]["logits"]).abs().max().item()) for fid in eval_pair_fids)
        if max_err > 1e-5:
            raise RuntimeError(f"EXP4 RESTORE VERIFICATION FAILED on {eval_pair_fids}: max_logit_err={max_err}")

        unrel_diff = None
        if check_unrel and unrel_res is not None:
            unrel_diff = max(
                abs(float(unrel_res[u]["log_probs"][int(facts_by_id[u]["gold_token_id"])].item()) -
                    float(base_unrelated[u]["log_probs"][int(facts_by_id[u]["gold_token_id"])].item()))
                for u in unrelated_fids
            )
            if unrel_diff > unrelated_tol:
                raise RuntimeError(f"EXP4 P0-4 UNRELATED CONTROL DRIFT: {unrel_diff:.6f} > tol={unrelated_tol}")
        return sw_res, max_err, unrel_diff

    def _sample_random_rows_for_subset(target_fid: int, partner_fid: int, target_layers: list[int], head_slice: slice) -> dict[int, tuple[list[int], list[int]]]:
        """Sample matched disjoint random rows ONLY for the specified (layers, head_slice) subset."""
        plan = {}
        for lid in target_layers:
            tbl = model.engram.tables[str(lid)]
            rtgt_all = ans_rows[target_fid][lid]
            rtgt_sub = rtgt_all[head_slice]
            forbidden = set(all_rows[target_fid][lid]) | set(all_rows[partner_fid][lid])
            for uf in unrelated_fids:
                forbidden |= all_rows[uf][lid]
            offsets = tbl.offsets.cpu().tolist()
            head_indices = list(range(len(tbl.list_of_N)))[head_slice]
            rrand = []
            for h_i in head_indices:
                off = offsets[h_i]
                head_n = tbl.list_of_N[h_i]
                chosen = None
                for _ in range(2000):
                    cand = off + rng.randrange(head_n)
                    if cand not in forbidden and cand not in rrand:
                        chosen = cand
                        break
                assert chosen is not None, f"Failed to find disjoint random row on layer {lid} head {h_i}"
                rrand.append(chosen)
            plan[lid] = (rtgt_sub, rrand)
        return plan

    def _sample_random_rows_for_fact(target_fid: int, partner_fid: int) -> dict[int, tuple[list[int], list[int]]]:
        return _sample_random_rows_for_subset(target_fid, partner_fid, layer_ids, slice(None))

    def _dir_metrics(fid_src, gold_self, gold_partner, base_res, sw_res):
        b_lp = base_res[fid_src]["log_probs"]
        s_lp = sw_res[fid_src]["log_probs"]
        b_rank_p = int((base_res[fid_src]["logits"] > base_res[fid_src]["logits"][gold_partner]).sum().item()) + 1
        s_rank_p = int((sw_res[fid_src]["logits"] > sw_res[fid_src]["logits"][gold_partner]).sum().item()) + 1
        return {
            "base_top1_is_self": int(base_res[fid_src]["top1_tid"] == gold_self),
            "swap_top1_is_self": int(sw_res[fid_src]["top1_tid"] == gold_self),
            "swap_top1_is_partner": int(sw_res[fid_src]["top1_tid"] == gold_partner),
            "base_lp_self": round(float(b_lp[gold_self].item()), 5),
            "swap_lp_self": round(float(s_lp[gold_self].item()), 5),
            "delta_lp_self": round(float(s_lp[gold_self].item() - b_lp[gold_self].item()), 5),
            "base_lp_partner": round(float(b_lp[gold_partner].item()), 5),
            "swap_lp_partner": round(float(s_lp[gold_partner].item()), 5),
            "delta_lp_partner": round(float(s_lp[gold_partner].item() - b_lp[gold_partner].item()), 5),
            "base_rank_partner": b_rank_p,
            "swap_rank_partner": s_rank_p,
        }

    pair_records = []
    restorations_verified = 0
    max_unrel_seen = 0.0
    sub_ablation_names = ["layer_0_only", "layer_1_only", "ngram_2_only", "ngram_3_only"]

    for p_idx, (fa, fb, rel, ga, gb, sea, seb, rea, reb, de) in enumerate(pairs):
        eval_ab = [fa, fb]  # IDENTICAL 2-item batch for ALL conditions (P0-4)
        base_ab = _eval_fids(eval_ab)

        # 1. Full targeted swap (A <-> B, all layers & heads) + unrelated control check
        plan_all = {lid: (ans_rows[fa][lid], ans_rows[fb][lid]) for lid in layer_ids}
        sw_all, err_all, unrel_diff = _run_swap_and_restore(plan_all, eval_ab, base_ab, check_unrel=True)
        restorations_verified += 1
        max_unrel_seen = max(max_unrel_seen, unrel_diff)

        # 2. Symmetric random controls on BOTH A and B (same 2-item batch [fa, fb]!)
        sw_rand_a, err_ra, unrel_ra = _run_swap_and_restore(_sample_random_rows_for_fact(fa, fb), eval_ab, base_ab, check_unrel=True)
        restorations_verified += 1
        max_unrel_seen = max(max_unrel_seen, unrel_ra)

        sw_rand_b, err_rb, unrel_rb = _run_swap_and_restore(_sample_random_rows_for_fact(fb, fa), eval_ab, base_ab, check_unrel=True)
        restorations_verified += 1
        max_unrel_seen = max(max_unrel_seen, unrel_rb)

        # 3. P1-3: 4 causal sub-ablations (layer_0_only, layer_1_only, ngram_2_only, ngram_3_only)
        #    EACH with its own matched symmetric random-row control on BOTH A and B!
        sub_specs = {
            "layer_0_only": ([layer_ids[0]], slice(None)),
            "layer_1_only": ([layer_ids[1]], slice(None)),
            "ngram_2_only": (layer_ids, slice(0, n_head)),
            "ngram_3_only": (layer_ids, slice(n_head, 2 * n_head)),
        }
        sub_results = {}
        max_sub_err = 0.0
        for sname in sub_ablation_names:
            t_layers, h_sl = sub_specs[sname]
            sp = {lid: (ans_rows[fa][lid][h_sl], ans_rows[fb][lid][h_sl]) for lid in t_layers}
            sw_s, err_s, _ = _run_swap_and_restore(sp, eval_ab, base_ab, check_unrel=False)
            restorations_verified += 1
            sw_sra, err_sra, _ = _run_swap_and_restore(_sample_random_rows_for_subset(fa, fb, t_layers, h_sl), eval_ab, base_ab, check_unrel=False)
            restorations_verified += 1
            sw_srb, err_srb, _ = _run_swap_and_restore(_sample_random_rows_for_subset(fb, fa, t_layers, h_sl), eval_ab, base_ab, check_unrel=False)
            restorations_verified += 1
            max_sub_err = max(max_sub_err, err_s, err_sra, err_srb)
            sub_results[sname] = {
                "A_gets_B": _dir_metrics(fa, ga, gb, base_ab, sw_s),
                "B_gets_A": _dir_metrics(fb, gb, ga, base_ab, sw_s),
                "A_gets_random": _dir_metrics(fa, ga, gb, base_ab, sw_sra),
                "B_gets_random": _dir_metrics(fb, gb, ga, base_ab, sw_srb),
            }

        pair_records.append({
            "pair_idx": p_idx,
            "relation": rel,
            "fact_a": fa, "fact_b": fb,
            "sup_exp_a": sea, "sup_exp_b": seb, "sup_exp_diff": de,
            "reg_exp_a": rea, "reg_exp_b": reb,
            "gold_a": ga, "gold_b": gb,
            "A_gets_B_rows": _dir_metrics(fa, ga, gb, base_ab, sw_all),
            "B_gets_A_rows": _dir_metrics(fb, gb, ga, base_ab, sw_all),
            "A_gets_random_rows": _dir_metrics(fa, ga, gb, base_ab, sw_rand_a),
            "B_gets_random_rows": _dir_metrics(fb, gb, ga, base_ab, sw_rand_b),
            "sub_ablations": sub_results,
            "unrelated_max_abs_lp_diff": round(max(unrel_diff, unrel_ra, unrel_rb), 6),
            "restore_max_logit_err": round(max(err_all, err_ra, err_rb, max_sub_err), 8),
        })

    # Final global SHA-256 verification of all Engram tables
    sha_after = model.engram.table_checksums()
    if sha_after["combined"] != sha_before["combined"]:
        raise RuntimeError(f"EXP4 GLOBAL TABLE SHA-256 MISMATCH AFTER RESTORE: {sha_before} != {sha_after}")

    def _agg_directed(dirs_list):
        init_ok = [x for x in dirs_list if x["base_top1_is_self"] == 1]
        flip_from_self = sum(1 for x in init_ok if x["swap_top1_is_partner"] == 1)
        return {
            "n_directions": len(dirs_list),
            "base_self_top1_rate": round(float(np.mean([x["base_top1_is_self"] for x in dirs_list])), 5),
            "swap_self_top1_rate": round(float(np.mean([x["swap_top1_is_self"] for x in dirs_list])), 5),
            "swap_partner_top1_flip_rate_all": round(float(np.mean([x["swap_top1_is_partner"] for x in dirs_list])), 5),
            "swap_partner_top1_flip_count_all": [int(sum(x["swap_top1_is_partner"] for x in dirs_list)), len(dirs_list)],
            "swap_partner_top1_flip_rate_from_self": round(flip_from_self / max(len(init_ok), 1), 5),
            "swap_partner_top1_flip_count_from_self": [flip_from_self, len(init_ok)],
            "mean_delta_lp_self": round(float(np.mean([x["delta_lp_self"] for x in dirs_list])), 5),
            "mean_delta_lp_partner": round(float(np.mean([x["delta_lp_partner"] for x in dirs_list])), 5),
            "partner_lp_increased_frac": round(float(np.mean([x["delta_lp_partner"] > 0 for x in dirs_list])), 5),
            "median_base_rank_partner": round(float(np.median([x["base_rank_partner"] for x in dirs_list])), 2),
            "median_swap_rank_partner": round(float(np.median([x["swap_rank_partner"] for x in dirs_list])), 2),
        }

    all_tgt = [r["A_gets_B_rows"] for r in pair_records] + [r["B_gets_A_rows"] for r in pair_records]
    all_rnd = [r["A_gets_random_rows"] for r in pair_records] + [r["B_gets_random_rows"] for r in pair_records]

    # Pair-level paired bootstrap over the N independent entity pairs (P0-4)
    pair_tgt_dlp = [0.5 * (r["A_gets_B_rows"]["delta_lp_partner"] + r["B_gets_A_rows"]["delta_lp_partner"]) for r in pair_records]
    pair_rnd_dlp = [0.5 * (r["A_gets_random_rows"]["delta_lp_partner"] + r["B_gets_random_rows"]["delta_lp_partner"]) for r in pair_records]
    pair_diff_dlp = [t - rnd for t, rnd in zip(pair_tgt_dlp, pair_rnd_dlp)]

    sub_summary = {}
    sub_pair_net = {}
    for sname in sub_ablation_names:
        s_dirs = [r["sub_ablations"][sname]["A_gets_B"] for r in pair_records] + [r["sub_ablations"][sname]["B_gets_A"] for r in pair_records]
        s_rnds = [r["sub_ablations"][sname]["A_gets_random"] for r in pair_records] + [r["sub_ablations"][sname]["B_gets_random"] for r in pair_records]
        p_diff_s = [
            0.5 * (r["sub_ablations"][sname]["A_gets_B"]["delta_lp_partner"] + r["sub_ablations"][sname]["B_gets_A"]["delta_lp_partner"])
            - 0.5 * (r["sub_ablations"][sname]["A_gets_random"]["delta_lp_partner"] + r["sub_ablations"][sname]["B_gets_random"]["delta_lp_partner"])
            for r in pair_records
        ]
        sub_pair_net[sname] = p_diff_s
        sub_summary[sname] = {
            "targeted": _agg_directed(s_dirs),
            "random_control": _agg_directed(s_rnds),
            "pair_level_bootstrap_targeted_minus_random_partner_lp": _paired_bootstrap_ci(p_diff_s),
        }

    layer_contrast_vals = [a - b for a, b in zip(sub_pair_net["layer_1_only"], sub_pair_net["layer_0_only"])]
    ngram_contrast_vals = [a - b for a, b in zip(sub_pair_net["ngram_2_only"], sub_pair_net["ngram_3_only"])]

    summary = {
        "n_pairs": len(pair_records),
        "n_directed_targeted": len(all_tgt),
        "n_directed_random": len(all_rnd),
        "symmetric_controls_verified": (len(all_tgt) == len(all_rnd) == 2 * len(pair_records)),
        "n_unrelated_controls": len(unrelated_fids),
        "restorations_verified": restorations_verified,
        "global_table_sha256_preserved": True,
        "unrelated_max_abs_lp_diff": round(max_unrel_seen, 6),
        "targeted_swap": _agg_directed(all_tgt),
        "random_row_swap_control": _agg_directed(all_rnd),
        "pair_level_bootstrap_targeted_minus_random_partner_lp": _paired_bootstrap_ci(pair_diff_dlp),
        "pair_level_bootstrap_layer1_minus_layer0_net": _paired_bootstrap_ci(layer_contrast_vals),
        "pair_level_bootstrap_ngram2_minus_ngram3_net": _paired_bootstrap_ci(ngram_contrast_vals),
        "sub_ablations": sub_summary,
    }
    return {
        "experiment_type": "targeted_table_row_swap",
        "completed": True,
        "repro_check": repro_check,
        "layer_ids": layer_ids,
        "table_sha256_before": sha_before["combined"],
        "table_sha256_after": sha_after["combined"],
        "summary": summary,
        "pairs": pair_records,
    }


# =============================================================================
# Job routing, strict skip validation (P1-4), & CLI
# =============================================================================
def applicable_exps_for_job(job: dict, requested_exps: set[int]) -> list[int]:
    depth = job["depth"]
    arm = job["arm"]
    ratio = float(job["table_ratio"])
    is_main_ratio = abs(ratio - MAIN_TABLE_RATIO[depth]) < 1e-6 or arm == "A0_baseline"
    exps = []
    if 1 in requested_exps:
        exps.append(1)
    if 2 in requested_exps and is_main_ratio and arm in ("A0_baseline", "A2_frozen_random_conv", "A3_learned_conv"):
        exps.append(2)
    if 3 in requested_exps and is_main_ratio and arm == "A3_learned_conv":
        exps.append(3)
    if 4 in requested_exps and is_main_ratio and arm == "A3_learned_conv" and depth in (6, 8, 12):
        exps.append(4)
    return exps


def is_valid_completed_output(
    out_path: Path,
    exp_num: int,
    job: dict,
    expected_ckpt_sha: str,
    expected_manifest_sha: str,
    expected_template_sha: str,
    expected_replay_sha: str | None,
    expected_script_sha: str,
    expected_source_commit: str,
    expected_exp_config: dict,
) -> bool:
    """P0-2 & P1-4: Uses the EXACT SAME shared deep validator as verify_full_archive.py."""
    ok, _ = validate_single_supp_file(
        exp_num=exp_num,
        fp=out_path,
        job=job,
        expected_ckpt_sha=expected_ckpt_sha,
        expected_manifest_sha=expected_manifest_sha,
        expected_tpl_sha=expected_template_sha if exp_num == 2 else None,
        expected_replay_sha=expected_replay_sha if exp_num in (2, 3, 4) else None,
        expected_script_sha=expected_script_sha,
        expected_source_commit=expected_source_commit,
        expected_exp_config=expected_exp_config,
    )
    return ok


def _expected_exp_config(exp_num: int, eval_bs: int, template_sha: str) -> dict:
    if exp_num == 1:
        return {"eval_bs": eval_bs, "n_windows": 5, "window_tokens": 262144}
    if exp_num == 2:
        return {"n_templates_per_fact": 10, "template_sha256": template_sha}
    if exp_num == 3:
        return {"identity_logit_tol": 1e-4}
    if exp_num == 4:
        return {"max_pairs": 24, "n_unrelated": 32, "unrelated_tol": 1e-4, "sub_ablations": list(EXPECTED_EXP4_SUBS), "matched_sub_random": True}
    raise ValueError(exp_num)


def main():
    parser = argparse.ArgumentParser(description="Unified single-load post-hoc supplementary inference suite (v3)")
    parser.add_argument("--exps", type=str, default="1,2,3,4", help="Comma-separated experiments to run (1,2,3,4)")
    parser.add_argument("--depths", type=str, default="4,6,8,12", help="Comma-separated depths to include")
    parser.add_argument("--pilot-tag", type=str, default="", help="Run ONLY this single tag (e.g. d6_r8p0_A3_learned_conv_s42)")
    parser.add_argument("--local-test-tag", type=str, default="", help="Test ALL 4 exps on a local RTX 4060 Ti checkpoint tag")
    parser.add_argument("--local-test-res-dir", type=str, default="ladder_results/d4_r16p0")
    parser.add_argument("--local-test-step", type=int, default=2112)
    parser.add_argument("--local-test-eval-bs", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "supplementary"))
    parser.add_argument("--replay-dir", type=str, default=str(REPO_ROOT / "supplementary" / "exposure_collision_replay"))
    parser.add_argument("--source-commit", type=str, default="", help="Pinned audited local git commit SHA when deployed to cloud (overrides git HEAD)")
    parser.add_argument("--force", action="store_true", help="Re-run even if valid v4 output already exists")
    args = parser.parse_args()

    req_exps = {int(x.strip()) for x in args.exps.split(",") if x.strip()}
    req_depths = {int(x.strip()) for x in args.depths.split(",") if x.strip()}
    out_root = Path(args.out_dir)
    replay_dir = Path(args.replay_dir)

    _, _, _, _, device = compute_init("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = get_base_dir()
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device=device)
    manifest_path = Path(base_dir) / "facts_manifest.json"
    manifest = load_facts_manifest(str(manifest_path))
    manifest_sha = sha256_file(manifest_path)
    runtime_git_head = get_source_commit()
    source_commit = args.source_commit.strip() or runtime_git_head
    script_sha = sha256_file(Path(__file__).resolve())

    # Always verify all 2,400 new templates upfront and freeze TEMPLATE_MANIFEST.json (P0-2 & P1-1)
    tpl_manifest_out = out_root / ("_local_selftest" if args.local_test_tag else "") / "TEMPLATE_MANIFEST.json"
    _, template_sha = build_and_verify_template_manifest(manifest["facts"], tokenizer, base_dir, out_path=tpl_manifest_out)
    print(f"[TEMPLATES VERIFIED] 2400/2400 distance & suffix checks OK | sha256={template_sha[:16]} | script_sha={script_sha[:12]} | commit={source_commit}", flush=True)

    def _stamp_common(res: dict, meta_header: dict, ckpt_sha: str, exp_cfg: dict, replay_sha: str | None = None):
        res["experiment_version"] = EXPERIMENT_VERSION
        res["source_commit"] = source_commit
        if runtime_git_head != source_commit:
            res["runtime_git_head"] = runtime_git_head
        res["script_sha256"] = script_sha
        res["template_sha256"] = template_sha
        res["checkpoint_sha256"] = ckpt_sha
        res["manifest_sha256"] = manifest_sha
        if replay_sha is not None:
            res["replay_sha256"] = replay_sha
        res["experiment_config"] = exp_cfg
        res["meta"] = meta_header
        return res

    # --- Optional local RTX 4060 Ti single-model self-test mode ---
    if args.local_test_tag:
        t0 = time.time()
        tag = args.local_test_tag
        ckpt_dir = Path(base_dir) / "base_checkpoints" / tag
        model_file = ckpt_dir / f"model_{args.local_test_step:06d}.pt"
        ckpt_sha = sha256_file(model_file)
        res_dir = REPO_ROOT / args.local_test_res_dir
        cands = [
            p for p in res_dir.glob("*_s*.json")
            if not any(p.name.endswith(sfx) for sfx in ("_probe.json", "_facts_items.json", "_fact_gates.json", ".verified.json"))
        ]
        sum_path = None
        for p in cands:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("model_tag") == tag:
                sum_path = p
                break
        assert sum_path is not None, f"Summary JSON not found for {tag} in {res_dir}"
        sum_data = json.loads(sum_path.read_text(encoding="utf-8"))
        orig_bpb = sum_data["final_val_bpb"]
        fi_path = sum_path.with_name(sum_path.stem + "_facts_items.json")

        print(f"[LOCAL SELF-TEST v3] tag={tag}, step={args.local_test_step}, ckpt_sha={ckpt_sha[:12]}", flush=True)
        model, meta = load_model_readonly(ckpt_dir, args.local_test_step, device, tokenizer, base_dir)
        actual_exp = meta.get("fact_exposures", {})
        assert actual_exp, "Missing fact_exposures in checkpoint meta!"
        sup_map, replay_sha = load_and_verify_supervised_exposures(replay_dir, int(sum_data["depth"]), meta_data=meta)
        # Parse canonical arm name from summary filename (e.g. d4_A3_learned_conv_s42 -> A3_learned_conv)
        stem_parts = sum_path.stem.split("_", 1)[1]
        arm_name = stem_parts.rsplit("_s", 1)[0]
        m_hdr = {"tag": tag, "depth": int(sum_data["depth"]), "arm": arm_name, "seed": int(sum_data["seed"]), "step": args.local_test_step, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

        if 1 in req_exps:
            wins = materialize_val_windows(tokenizer, eval_bs=args.local_test_eval_bs, n_windows=5)
            r1 = _stamp_common(run_exp1_multi_val_bpb(model, wins, token_bytes, device, orig_val_bpb=orig_bpb), m_hdr, ckpt_sha, _expected_exp_config(1, args.local_test_eval_bs, template_sha))
            atomic_write_json(out_root / "_local_selftest" / "multi_val_bpb" / tag / "result.json", r1)
            print(f"  [EXP1 OK] w0={r1['repro_check']['w0_repro_bpb']:.6f} (diff={r1['repro_check']['abs_diff']:.6f}) | fresh4={r1['fresh4_byte_weighted_bpb']:.6f}", flush=True)
        if 2 in req_exps:
            r2 = _stamp_common(run_exp2_multi_template(model, tokenizer, manifest, device, actual_exp, orig_facts_items_path=fi_path, supervised_map=sup_map), m_hdr, ckpt_sha, _expected_exp_config(2, args.local_test_eval_bs, template_sha), replay_sha=replay_sha)
            atomic_write_json(out_root / "_local_selftest" / "multi_template_paraphrase" / tag / "result.json", r2)
            print(f"  [EXP2 OK] repro_t1_err=({r2['repro_check']['exact']['top1_mismatches']},{r2['repro_check']['paraphrase']['top1_mismatches']}) | near_high: pres={r2['summary']['new_preserve']['near']['high_actual(26+x)']['top1_acc']:.3f} alt={r2['summary']['new_alter']['near']['high_actual(26+x)']['top1_acc']:.3f} wrong_rel_nh={r2['summary']['wrong_relation']['near']['high_actual(26+x)']['top1_acc']:.3f} wrong_rel_all_near={r2['summary']['wrong_relation']['near']['all_bins']['top1_acc']:.3f}", flush=True)
        if 3 in req_exps and model.engram is not None:
            r3 = _stamp_common(run_exp3_gate_record_and_swap(model, tokenizer, manifest, device, actual_exp, orig_facts_items_path=fi_path, supervised_map=sup_map), m_hdr, ckpt_sha, _expected_exp_config(3, args.local_test_eval_bs, template_sha), replay_sha=replay_sha)
            atomic_write_json(out_root / "_local_selftest" / "gate_record_and_swap" / tag / "result.json", r3)
            sic = r3["self_injection_identity_check"]
            nh = r3["summary"]["near"]["high_actual(26+x)"]
            print(f"  [EXP3 OK] self_inj_err=(ex:{sic['exact_max_abs_logit_diff']}, pa:{sic['para_max_abs_logit_diff']}) | near_high para={nh['conditions']['para_normal']['top1_acc']:.3f} same={nh['conditions']['para_inject_same_exact_all']['top1_acc']:.3f} other={nh['conditions']['para_inject_other_exact_all']['top1_acc']:.3f}", flush=True)
        if 4 in req_exps and model.engram is not None:
            r4 = _stamp_common(run_exp4_targeted_table_row_swap(model, tokenizer, manifest, device, actual_exp, supervised_map=sup_map, orig_facts_items_path=fi_path), m_hdr, ckpt_sha, _expected_exp_config(4, args.local_test_eval_bs, template_sha), replay_sha=replay_sha)
            atomic_write_json(out_root / "_local_selftest" / "targeted_table_row_swap" / tag / "result.json", r4)
            s4 = r4["summary"]
            pb = s4["pair_level_bootstrap_targeted_minus_random_partner_lp"]
            print(f"  [EXP4 OK] pairs={s4['n_pairs']} sym={s4['symmetric_controls_verified']} restored={s4['restorations_verified']} sha_ok={s4['global_table_sha256_preserved']} unrel_max={s4['unrelated_max_abs_lp_diff']}", flush=True)
            print(f"            tgt_dlp={s4['targeted_swap']['mean_delta_lp_partner']:+.3f} rnd_dlp={s4['random_row_swap_control']['mean_delta_lp_partner']:+.3f} pair_boot_diff={pb['mean']:+.3f} [{pb['ci95_lo']:+.3f},{pb['ci95_hi']:+.3f}] ({pb['positive_pairs']}/{pb['n_pairs']})", flush=True)
            print("            sub_ablations (tgt - matched_rnd):", {k: v["pair_level_bootstrap_targeted_minus_random_partner_lp"]["mean"] for k, v in s4["sub_ablations"].items()}, flush=True)
        print(f"[LOCAL SELF-TEST v3 PASSED] in {time.time() - t0:.1f}s!", flush=True)
        compute_cleanup()
        return

    # --- Official Cloud 81-Job Queue Mode ---
    all_jobs = build_stage_queue(["1", "1b", "2", "3", "4"])
    jobs = [j for j in all_jobs if j["depth"] in req_depths]
    if args.pilot_tag:
        jobs = [j for j in all_jobs if j["tag"] == args.pilot_tag]
        assert len(jobs) == 1, f"Pilot tag not found in 81-job queue: {args.pilot_tag}"

    val_windows_cache = {}
    replay_sha_cache = {}

    t_all = time.time()
    timings = defaultdict(list)

    for idx, job in enumerate(jobs, 1):
        tag = job["tag"]
        depth = job["depth"]
        preset = CLOUD_PRESETS[depth]
        step = preset["expected_iters"]
        exps_for_job = applicable_exps_for_job(job, req_exps)
        if not exps_for_job:
            continue

        ckpt_dir = Path(base_dir) / "base_checkpoints" / tag
        model_file = ckpt_dir / f"model_{step:06d}.pt"
        res_dir = REPO_ROOT / "ladder_results" / job["res_subdir"]
        sum_path = res_dir / f"d{depth}_{job['arm']}_s{job['seed']}.json"
        fi_path = res_dir / f"d{depth}_{job['arm']}_s{job['seed']}_facts_items.json"
        st_path = sum_path.with_suffix(".verified.json")

        # P0-2 (#3): ALWAYS require .verified.json in official cloud queue & verify on-disk model SHA-256!
        if not st_path.is_file():
            raise RuntimeError(f"MISSING .verified.json stamp for official cloud job {tag}: {st_path}")
        ckpt_sha = sha256_file(model_file)
        stamp_sha = json.loads(st_path.read_text(encoding="utf-8"))["sha256"]["final_model"]
        if ckpt_sha != stamp_sha:
            raise RuntimeError(f"ON-DISK MODEL SHA-256 MISMATCH vs .verified.json on {tag}: {ckpt_sha} != {stamp_sha}")

        if any(e in exps_for_job for e in (2, 3, 4)) and depth not in replay_sha_cache:
            _, rsha = load_and_verify_supervised_exposures(replay_dir, depth, meta_data=None)
            replay_sha_cache[depth] = rsha
        cur_replay_sha = replay_sha_cache.get(depth)

        # P0-2 (#4) & P1-4: shared deep validator skip check!
        todo = []
        for e in exps_for_job:
            out_p = out_root / EXP_DIR_MAP[e] / tag / "result.json"
            exp_cfg = _expected_exp_config(e, preset["device_bs"], template_sha)
            if args.force or not is_valid_completed_output(
                out_p, e, job, ckpt_sha, manifest_sha, template_sha, cur_replay_sha, script_sha, source_commit, exp_cfg
            ):
                todo.append(e)
        if not todo:
            print(f"[{idx:02d}/{len(jobs):02d}] VERIFIED SKIP {tag} (exps={exps_for_job})", flush=True)
            continue

        t0 = time.time()
        orig_bpb = json.loads(sum_path.read_text(encoding="utf-8"))["final_val_bpb"]

        if 1 in todo and depth not in val_windows_cache:
            print(f"[VAL WINDOWS] Materializing 5 non-overlapping 262k windows for d{depth} (eval_bs={preset['device_bs']})...", flush=True)
            val_windows_cache[depth] = materialize_val_windows(tokenizer, eval_bs=preset["device_bs"], n_windows=5)

        model, meta = load_model_readonly(ckpt_dir, step, device, tokenizer, base_dir)
        actual_exp = meta.get("fact_exposures", {})
        assert actual_exp, f"Missing fact_exposures in meta for {tag}!"

        # P0-2 (#1): Cross-verify replay_d{depth}.json against THIS checkpoint's actual metadata (0/400 diff!)
        sup_map = None
        if any(e in todo for e in (2, 3, 4)):
            sup_map, cur_replay_sha = load_and_verify_supervised_exposures(replay_dir, depth, meta_data=meta)
            replay_sha_cache[depth] = cur_replay_sha

        meta_header = {
            "tag": tag,
            "stage": job["stage"],
            "depth": depth,
            "table_ratio": job["table_ratio"],
            "arm": job["arm"],
            "seed": job["seed"],
            "step": step,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        if 1 in todo:
            te = time.time()
            r1 = _stamp_common(
                run_exp1_multi_val_bpb(model, val_windows_cache[depth], token_bytes, device, orig_val_bpb=orig_bpb),
                meta_header, ckpt_sha, _expected_exp_config(1, preset["device_bs"], template_sha),
            )
            atomic_write_json(out_root / EXP_DIR_MAP[1] / tag / "result.json", r1)
            timings[1].append(time.time() - te)
        if 2 in todo:
            te = time.time()
            r2 = _stamp_common(
                run_exp2_multi_template(model, tokenizer, manifest, device, actual_exp, orig_facts_items_path=fi_path, supervised_map=sup_map),
                meta_header, ckpt_sha, _expected_exp_config(2, preset["device_bs"], template_sha), replay_sha=cur_replay_sha,
            )
            atomic_write_json(out_root / EXP_DIR_MAP[2] / tag / "result.json", r2)
            timings[2].append(time.time() - te)
        if 3 in todo:
            te = time.time()
            r3 = _stamp_common(
                run_exp3_gate_record_and_swap(model, tokenizer, manifest, device, actual_exp, orig_facts_items_path=fi_path, supervised_map=sup_map),
                meta_header, ckpt_sha, _expected_exp_config(3, preset["device_bs"], template_sha), replay_sha=cur_replay_sha,
            )
            atomic_write_json(out_root / EXP_DIR_MAP[3] / tag / "result.json", r3)
            timings[3].append(time.time() - te)
        if 4 in todo:
            te = time.time()
            r4 = _stamp_common(
                run_exp4_targeted_table_row_swap(model, tokenizer, manifest, device, actual_exp, supervised_map=sup_map, orig_facts_items_path=fi_path),
                meta_header, ckpt_sha, _expected_exp_config(4, preset["device_bs"], template_sha), replay_sha=cur_replay_sha,
            )
            atomic_write_json(out_root / EXP_DIR_MAP[4] / tag / "result.json", r4)
            timings[4].append(time.time() - te)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dt = time.time() - t0
        print(f"[{idx:02d}/{len(jobs):02d}] DONE {tag} exps={todo} in {dt:.1f}s", flush=True)

    # Aggregate Exp 1 same-seed paired diffs whenever Exp 1 outputs exist
    if 1 in req_exps and not args.pilot_tag:
        exp1_dir = out_root / EXP_DIR_MAP[1]
        by_key = {}
        for rp in sorted(exp1_dir.glob("*/result.json")):
            d = json.loads(rp.read_text(encoding="utf-8"))
            m = d.get("meta")
            if not m:
                continue
            by_key[(m["depth"], float(m["table_ratio"]), m["arm"], int(m["seed"]))] = d
        paired_out = {}
        for depth in sorted({k[0] for k in by_key}):
            a0_by_seed = {k[3]: v for k, v in by_key.items() if k[0] == depth and k[2] == "A0_baseline"}
            groups = defaultdict(list)
            for (d0, r0, arm0, s0), val in by_key.items():
                if d0 == depth:
                    groups[(r0, arm0)].append((s0, val))
            d_rep = {}
            for (r0, arm0), entries in sorted(groups.items()):
                entries.sort(key=lambda x: x[0])
                w_means = {f"w{wi}": round(float(np.mean([e[1]["windows"][wi]["bpb"] for e in entries])), 6) for wi in range(5)}
                f4 = [e[1]["fresh4_byte_weighted_bpb"] for e in entries]
                a5 = [e[1]["all5_byte_weighted_bpb"] for e in entries]
                diffs_a0_f4 = [a0_by_seed[s]["fresh4_byte_weighted_bpb"] - v["fresh4_byte_weighted_bpb"] for s, v in entries if s in a0_by_seed]
                diffs_a0_w0 = [a0_by_seed[s]["windows"][0]["bpb"] - v["windows"][0]["bpb"] for s, v in entries if s in a0_by_seed]
                d_rep[f"r{r0}_{arm0}"] = {
                    "n_seeds": len(entries),
                    "window_mean_bpb": w_means,
                    "fresh4_byte_weighted_mean": round(float(np.mean(f4)), 6),
                    "all5_byte_weighted_mean": round(float(np.mean(a5)), 6),
                    "paired_vs_A0_w0_mean": round(float(np.mean(diffs_a0_w0)), 6) if diffs_a0_w0 else None,
                    "paired_vs_A0_fresh4_mean": round(float(np.mean(diffs_a0_f4)), 6) if diffs_a0_f4 else None,
                    "paired_vs_A0_fresh4_per_seed": {str(s): round(a0_by_seed[s]["fresh4_byte_weighted_bpb"] - v["fresh4_byte_weighted_bpb"], 6) for s, v in entries if s in a0_by_seed},
                }
            paired_out[f"d{depth}"] = d_rep
        atomic_write_json(exp1_dir / "summary_paired_diffs.json", paired_out)

    exec_summary = {
        "experiment_version": EXPERIMENT_VERSION,
        "source_commit": source_commit,
        "template_sha256": template_sha,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pilot_tag": args.pilot_tag or None,
        "requested_exps": sorted(req_exps),
        "requested_depths": sorted(req_depths),
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "per_exp_counts": {str(k): len(v) for k, v in sorted(timings.items())},
        "per_exp_mean_sec": {str(k): round(float(np.mean(v)), 2) for k, v in sorted(timings.items()) if v},
    }
    atomic_write_json(out_root / ("pilot_summary.json" if args.pilot_tag else "run_summary.json"), exec_summary)
    print("\n=== SUPPLEMENTARY PROBES SUMMARY (v2) ===", flush=True)
    print(json.dumps(exec_summary, indent=2), flush=True)
    compute_cleanup()


if __name__ == "__main__":
    main()
