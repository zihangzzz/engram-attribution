"""
Shared single-source-of-truth deep schema & numeric integrity validator for all 4 supplementary
experiments (v4).

Guarantees:
  - Recursive global non-finite check: rejects NaN / Inf / -Inf anywhere in the entire JSON tree.
  - Full provenance binding: checks experiment_version, experiment_type, source_commit, script_sha256,
    checkpoint_sha256, manifest_sha256, template_sha256 (Exp 2), replay_sha256 (Exp 2/3/4), and
    exact experiment_config.
  - Exp 1: Recomputes every window BPB and fresh4/all5 byte-weighted BPB from raw nats & valid_bytes,
    checks 5 distinct window hashes, checks repro abs_diff <= 5e-4.
  - Exp 2: Validates exact 400 x 10 = 4,000 unique (fact_id 0..399, cond) set, all measurement fields,
    exposure fields (actual_exposures, actual_bin, supervised_exposures, corrected_bin), distance bounds,
    and Engram lookup booleans.
  - Exp 3: Re-checks actual numeric self-injection tolerances, exact 400 fact IDs, donor_fact_id != fact_id,
    expected 2 Engram layers, all 11 required conditions, and every per-item layer norm & score.
  - Exp 4: Validates strict entity & pair uniqueness, recomputes every pair's delta_lp_self and
    delta_lp_partner from base/swap logprobs, recomputes main & all 4 sub-ablation means and positive-pair
    counts from `pairs`, checks per-pair restore_max_logit_err <= 1e-5, unrelated <= 1e-4, exact
    restoration count (15 * n_pairs), table SHA-256 before == after, and layer/ngram contrast bootstraps.
"""

import json
import math
from pathlib import Path

from scripts.run_cloud_ladder import CLOUD_PRESETS

EXPERIMENT_VERSION = "v4_audited"

EXP_DIR_MAP = {
    1: "multi_val_bpb",
    2: "multi_template_paraphrase",
    3: "gate_record_and_swap",
    4: "targeted_table_row_swap",
}

EXPECTED_EXP2_CONDS = frozenset({
    "train_0", "train_1", "orig_para",
    "preserve_1", "preserve_2", "preserve_3",
    "alter_1", "alter_2", "alter_3",
    "wrong_relation",
})

EXPECTED_EXP4_SUBS = ("layer_0_only", "layer_1_only", "ngram_2_only", "ngram_3_only")
EXP4_RESTORES_PER_PAIR = 15  # 1 full tgt + 2 full rnd + 4 sub tgt + 8 sub rnd
VALID_BINS = frozenset({"0x", "low_actual(1-6x)", "med_actual(7-25x)", "high_actual(26+x)"})


def is_finite_num(v) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def is_strict_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def is_hex64(v) -> bool:
    if not isinstance(v, str) or len(v) != 64:
        return False
    return all(c in "0123456789abcdef" for c in v.lower())


def find_nonfinite(obj, path: str = "$") -> str | None:
    """Recursively scan an arbitrary JSON structure for NaN / Inf / -Inf."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return f"non-finite float ({obj}) at {path}"
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            err = find_nonfinite(v, f"{path}.{k}")
            if err:
                return err
        return None
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            err = find_nonfinite(v, f"{path}[{i}]")
            if err:
                return err
        return None
    return None


def _check_dir_metrics(rec: dict, label: str) -> tuple[bool, str]:
    if not isinstance(rec, dict):
        return False, f"{label} not a dict"
    for k in ("base_lp_self", "swap_lp_self", "delta_lp_self", "base_lp_partner", "swap_lp_partner", "delta_lp_partner"):
        if not is_finite_num(rec.get(k)):
            return False, f"{label}.{k} missing or non-finite"
    # Recompute deltas from base & swap logprobs (catches tampered deltas like +123!)
    if abs((float(rec["swap_lp_self"]) - float(rec["base_lp_self"])) - float(rec["delta_lp_self"])) > 2e-5:
        return False, f"{label}.delta_lp_self inconsistent with swap - base"
    if abs((float(rec["swap_lp_partner"]) - float(rec["base_lp_partner"])) - float(rec["delta_lp_partner"])) > 2e-5:
        return False, f"{label}.delta_lp_partner inconsistent with swap - base"
    for k in ("base_top1_is_self", "swap_top1_is_self", "swap_top1_is_partner"):
        if rec.get(k) not in (0, 1) or isinstance(rec.get(k), bool):
            return False, f"{label}.{k} invalid"
    for k in ("base_rank_partner", "swap_rank_partner"):
        if not is_strict_int(rec.get(k)) or rec[k] < 1:
            return False, f"{label}.{k} invalid"
    return True, "ok"


def _check_boot_block(pb: dict, expected_vals: list[float], label: str) -> tuple[bool, str]:
    if not isinstance(pb, dict):
        return False, f"{label} missing"
    n = len(expected_vals)
    if pb.get("n_pairs") != n:
        return False, f"{label}.n_pairs mismatch"
    for k in ("mean", "ci95_lo", "ci95_hi"):
        if not is_finite_num(pb.get(k)):
            return False, f"{label}.{k} non-finite"
    exp_mean = sum(expected_vals) / n
    if abs(float(pb["mean"]) - exp_mean) > 1e-4:
        return False, f"{label}.mean tampered/mismatch ({pb['mean']} vs {exp_mean:.5f})"
    if not (float(pb["ci95_lo"]) <= float(pb["mean"]) + 1e-4 and float(pb["mean"]) <= float(pb["ci95_hi"]) + 1e-4):
        return False, f"{label} mean outside [ci95_lo, ci95_hi]"
    exp_pos = sum(1 for v in expected_vals if v > 0)
    if pb.get("positive_pairs") != exp_pos:
        return False, f"{label}.positive_pairs mismatch ({pb.get('positive_pairs')} vs {exp_pos})"
    return True, "ok"


def validate_single_supp_file(
    exp_num: int,
    fp: Path,
    job: dict,
    expected_ckpt_sha: str | None = None,
    expected_manifest_sha: str | None = None,
    expected_tpl_sha: str | None = None,
    expected_replay_sha: str | None = None,
    expected_script_sha: str | None = None,
    expected_source_commit: str | None = None,
    expected_exp_config: dict | None = None,
) -> tuple[bool, str]:
    """Deep schema, identity, hash, and recomputed numeric integrity validation."""
    exp_name = EXP_DIR_MAP[exp_num]
    if not fp.is_file():
        return False, f"missing {fp}"
    try:
        d = json.loads(fp.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"corrupt JSON: {e}"
    if not isinstance(d, dict) or not d:
        return False, "empty or non-dict JSON"

    # Global recursive NaN/Inf scan across the ENTIRE JSON tree!
    nf_err = find_nonfinite(d)
    if nf_err:
        return False, nf_err

    if d.get("completed") is not True:
        return False, "completed != True"
    if d.get("experiment_version") != EXPERIMENT_VERSION:
        return False, f"experiment_version mismatch ({d.get('experiment_version')} != {EXPERIMENT_VERSION})"
    if d.get("experiment_type") != exp_name:
        return False, f"experiment_type mismatch ({d.get('experiment_type')} != {exp_name})"

    if not d.get("source_commit") or not isinstance(d.get("source_commit"), str):
        return False, "missing source_commit"
    if expected_source_commit and d.get("source_commit") != expected_source_commit:
        return False, f"source_commit mismatch ({d.get('source_commit')} != {expected_source_commit})"

    if not is_hex64(d.get("script_sha256")):
        return False, "missing/invalid script_sha256"
    if expected_script_sha and d.get("script_sha256") != expected_script_sha:
        return False, "script_sha256 mismatch"

    if not is_hex64(d.get("checkpoint_sha256")):
        return False, "missing/invalid checkpoint_sha256"
    if expected_ckpt_sha and d.get("checkpoint_sha256") != expected_ckpt_sha:
        return False, "checkpoint_sha256 mismatch"

    if not is_hex64(d.get("manifest_sha256")):
        return False, "missing/invalid manifest_sha256"
    if expected_manifest_sha and d.get("manifest_sha256") != expected_manifest_sha:
        return False, "manifest_sha256 mismatch"

    if not isinstance(d.get("experiment_config"), dict) or not d.get("experiment_config"):
        return False, "missing experiment_config"
    if expected_exp_config is not None and d.get("experiment_config") != expected_exp_config:
        return False, "experiment_config mismatch"

    if exp_num in (2, 3, 4):
        if not is_hex64(d.get("replay_sha256")):
            return False, "missing/invalid replay_sha256"
        if expected_replay_sha and d.get("replay_sha256") != expected_replay_sha:
            return False, "replay_sha256 mismatch"

    meta = d.get("meta")
    if not isinstance(meta, dict):
        return False, "missing meta block"
    depth = int(job["depth"])
    exp_step = CLOUD_PRESETS[depth]["expected_iters"]
    if (
        meta.get("tag") != job["tag"]
        or meta.get("depth") != depth
        or meta.get("arm") != job["arm"]
        or meta.get("seed") != job["seed"]
        or meta.get("step") != exp_step
    ):
        return False, f"meta identity mismatch: {meta}"

    rc = d.get("repro_check")
    if not isinstance(rc, dict) or rc.get("passed") is not True:
        return False, "missing or failed repro_check"

    # ---------------- EXP 1 ----------------
    if exp_num == 1:
        wins = d.get("windows")
        if not isinstance(wins, list) or len(wins) != 5:
            return False, "expected 5 windows"
        if [w.get("window_idx") for w in wins if isinstance(w, dict)] != [0, 1, 2, 3, 4]:
            return False, "window_idx sequence != [0,1,2,3,4]"
        hashes = [w.get("sha256_xy") for w in wins]
        if any(not is_hex64(h) for h in hashes) or len(set(hashes)) != 5:
            return False, "missing/invalid or duplicate window sha256_xy"

        sum_nats_all = 0.0
        sum_bytes_all = 0
        sum_nats_f4 = 0.0
        sum_bytes_f4 = 0
        for w in wins:
            if w.get("tokens") != 262144:
                return False, f"window {w.get('window_idx')} tokens != 262144"
            vb, tn, bpb = w.get("valid_bytes"), w.get("total_nats"), w.get("bpb")
            if not is_strict_int(vb) or vb <= 0 or not is_finite_num(tn) or tn <= 0 or not is_finite_num(bpb) or bpb <= 0:
                return False, f"window {w.get('window_idx')} invalid numeric stats"
            recomp = float(tn) / (math.log(2.0) * int(vb))
            if abs(recomp - float(bpb)) > 1e-6:
                return False, f"window {w.get('window_idx')} bpb mismatch ({bpb} vs {recomp})"
            if not isinstance(w.get("start_state"), dict) or not isinstance(w.get("end_state"), dict):
                return False, f"window {w.get('window_idx')} missing dataloader state"
            sum_nats_all += float(tn)
            sum_bytes_all += int(vb)
            if w["window_idx"] > 0:
                sum_nats_f4 += float(tn)
                sum_bytes_f4 += int(vb)

        f4_bpb, f4_bytes, f4_nats = d.get("fresh4_byte_weighted_bpb"), d.get("fresh4_total_bytes"), d.get("fresh4_total_nats")
        a5_bpb, a5_bytes = d.get("all5_byte_weighted_bpb"), d.get("all5_total_bytes")
        if not (is_finite_num(f4_bpb) and is_strict_int(f4_bytes) and is_finite_num(f4_nats) and is_finite_num(a5_bpb) and is_strict_int(a5_bytes)):
            return False, "invalid aggregate BPB/bytes/nats"
        if f4_bytes != sum_bytes_f4 or abs(float(f4_nats) - sum_nats_f4) > 1e-3:
            return False, "fresh4 aggregate bytes/nats mismatch"
        if abs((sum_nats_f4 / (math.log(2.0) * sum_bytes_f4)) - float(f4_bpb)) > 1e-6:
            return False, "fresh4_byte_weighted_bpb tampered/mismatch"
        if a5_bytes != sum_bytes_all or abs((sum_nats_all / (math.log(2.0) * sum_bytes_all)) - float(a5_bpb)) > 1e-6:
            return False, "all5_byte_weighted_bpb tampered/mismatch"

        if not (is_finite_num(rc.get("orig_val_bpb")) and is_finite_num(rc.get("w0_repro_bpb")) and is_finite_num(rc.get("abs_diff"))):
            return False, "exp1 repro_check non-finite"
        if abs(float(rc["w0_repro_bpb"]) - float(wins[0]["bpb"])) > 1e-6:
            return False, "exp1 repro w0_repro_bpb != windows[0].bpb"
        actual_diff = abs(float(rc["w0_repro_bpb"]) - float(rc["orig_val_bpb"]))
        if abs(actual_diff - float(rc["abs_diff"])) > 1e-6 or actual_diff > 5e-4:
            return False, f"exp1 repro abs_diff invalid ({actual_diff})"

    # ---------------- EXP 2 ----------------
    elif exp_num == 2:
        if not is_hex64(d.get("template_sha256")):
            return False, "missing/invalid template_sha256"
        if expected_tpl_sha and d.get("template_sha256") != expected_tpl_sha:
            return False, "template_sha256 mismatch"
        for k in ("exact", "paraphrase"):
            sub = rc.get(k)
            if not isinstance(sub, dict):
                return False, f"exp2 repro_check missing {k}"
            if not is_finite_num(sub.get("mean_abs_lp_diff")) or float(sub["mean_abs_lp_diff"]) > 5e-3:
                return False, f"exp2 repro {k} mean_abs_lp_diff invalid"
            if not is_strict_int(sub.get("top1_mismatches")) or sub["top1_mismatches"] > 2:
                return False, f"exp2 repro {k} top1_mismatches invalid"

        items = d.get("per_item")
        if not isinstance(items, list) or len(items) != 4000:
            return False, f"expected 4000 per_item records, got {len(items) if isinstance(items, list) else -1}"
        has_engram = (job["arm"] != "A0_baseline")
        seen_pairs = set()
        for it in items:
            if not isinstance(it, dict):
                return False, "non-dict item in exp2 per_item"
            fid, cond = it.get("fact_id"), it.get("cond")
            if not is_strict_int(fid) or not (0 <= fid < 400):
                return False, f"invalid fact_id in exp2: {fid}"
            if cond not in EXPECTED_EXP2_CONDS:
                return False, f"invalid cond in exp2: {cond}"
            key = (fid, cond)
            if key in seen_pairs:
                return False, f"duplicate (fact_id, cond): {key}"
            seen_pairs.add(key)
            # Exposure fields strictly required (catches deleting exposure fields!)
            if not is_strict_int(it.get("actual_exposures")) or it["actual_exposures"] < 0:
                return False, f"missing/invalid actual_exposures on {key}"
            if it.get("actual_bin") not in VALID_BINS:
                return False, f"missing/invalid actual_bin on {key}"
            if not is_strict_int(it.get("supervised_exposures")) or it["supervised_exposures"] < 0:
                return False, f"missing/invalid supervised_exposures on {key}"
            if it.get("corrected_bin") not in VALID_BINS:
                return False, f"missing/invalid corrected_bin on {key}"
            if not is_finite_num(it.get("gold_logprob")) or float(it["gold_logprob"]) > 1e-4:
                return False, f"invalid gold_logprob on {key}"
            if it.get("top1") not in (0, 1) or isinstance(it.get("top1"), bool):
                return False, f"invalid top1 on {key}"
            if not is_strict_int(it.get("rank")) or it["rank"] < 1:
                return False, f"invalid rank on {key}"
            if not is_strict_int(it.get("top1_token_id")) or it["top1_token_id"] < 0:
                return False, f"invalid top1_token_id on {key}"
            for pk in ("top1_in_asked_rel_pool", "top1_in_orig_rel_pool"):
                if it.get(pk) not in (0, 1) or isinstance(it.get(pk), bool):
                    return False, f"invalid {pk} on {key}"
            dist, fmt = it.get("tail_distance"), it.get("format")
            if fmt not in ("near", "far") or not is_strict_int(dist):
                return False, f"invalid format/tail_distance on {key}"
            if (fmt == "near" and dist > 2) or (fmt == "far" and dist < 4):
                return False, f"distance violation on {key}: {fmt} dist={dist}"
            if has_engram:
                for bk in ("lookup_2g_exact_match", "lookup_3g_exact_match", "lookup_all_exact_match"):
                    if not isinstance(it.get(bk), bool):
                        return False, f"missing/non-bool {bk} on {key}"
        if len(seen_pairs) != 4000:
            return False, f"incomplete (fact_id, cond) set: {len(seen_pairs)}/4000"

    # ---------------- EXP 3 ----------------
    elif exp_num == 3:
        for k in ("exact", "paraphrase"):
            sub = rc.get(k)
            if not isinstance(sub, dict):
                return False, f"exp3 repro_check missing {k}"
            if not is_finite_num(sub.get("mean_abs_lp_diff")) or float(sub["mean_abs_lp_diff"]) > 5e-3:
                return False, f"exp3 repro {k} mean_abs_lp_diff invalid"
            if not is_strict_int(sub.get("top1_mismatches")) or sub["top1_mismatches"] > 2:
                return False, f"exp3 repro {k} top1_mismatches invalid"

        sic = d.get("self_injection_identity_check")
        if not isinstance(sic, dict) or sic.get("passed") is not True:
            return False, "missing/failed self_injection_identity_check"
        tol = sic.get("tol", 1e-4)
        if not is_finite_num(tol) or float(tol) > 1e-4:
            return False, f"exp3 self_injection tol invalid: {tol}"
        for ek in ("exact_max_abs_logit_diff", "para_max_abs_logit_diff"):
            if not is_finite_num(sic.get(ek)) or float(sic[ek]) < 0 or float(sic[ek]) > float(tol):
                return False, f"exp3 self_injection {ek}={sic.get(ek)} exceeds tol={tol}"
        for gk in ("exact_max_abs_gate_diff", "para_max_abs_gate_diff"):
            if not is_finite_num(sic.get(gk)) or float(sic[gk]) != 0.0:
                return False, f"exp3 self_injection {gk}={sic.get(gk)} != 0.0"

        expected_layers = [x.strip() for x in CLOUD_PRESETS[depth]["layers"].split(",") if x.strip()]
        if d.get("layer_ids") != expected_layers:
            return False, f"exp3 layer_ids mismatch ({d.get('layer_ids')} != {expected_layers})"

        req_conds = {
            "exact_normal", "para_normal",
            "exact_inject_own_exact_all", "para_inject_own_para_all",
            "para_inject_same_exact_all", "para_inject_other_exact_all",
            "exact_inject_same_para_all",
        }
        for lk in expected_layers:
            req_conds.add(f"para_inject_same_exact_L{lk}")
            req_conds.add(f"para_inject_other_exact_L{lk}")
        if not req_conds.issubset(set(d.get("conditions_run") or [])):
            return False, "exp3 missing required conditions"

        items = d.get("per_item")
        if not isinstance(items, list) or len(items) != 400:
            return False, f"expected 400 per_item records, got {len(items) if isinstance(items, list) else -1}"
        seen_fids = set()
        for it in items:
            if not isinstance(it, dict):
                return False, "non-dict item in exp3"
            fid = it.get("fact_id")
            if not is_strict_int(fid) or not (0 <= fid < 400) or fid in seen_fids:
                return False, f"invalid/dup fact_id in exp3: {fid}"
            seen_fids.add(fid)
            # Donor validation (catches setting donor_fact_id == fact_id!)
            donor = it.get("donor_fact_id")
            if not is_strict_int(donor) or not (0 <= donor < 400) or donor == fid:
                return False, f"exp3 fact {fid} invalid or self donor_fact_id={donor}"
            if not isinstance(it.get("donor_same_relation"), bool):
                return False, f"exp3 fact {fid} missing donor_same_relation"
            if not is_strict_int(it.get("actual_exp")) or not is_strict_int(it.get("supervised_exp")):
                return False, f"exp3 fact {fid} missing exposure counts"
            for lkey in ("exact_layers", "para_layers"):
                lm = it.get(lkey)
                if not isinstance(lm, dict):
                    return False, f"exp3 fact {fid} missing {lkey}"
                for lk in expected_layers:
                    lr = lm.get(lk)
                    if not isinstance(lr, dict):
                        return False, f"exp3 fact {fid} {lkey} missing layer {lk}"
                    g = lr.get("gate")
                    if not is_finite_num(g) or not (0.0 <= float(g) <= 1.0):
                        return False, f"exp3 fact {fid} invalid gate {g}"
                    for nk in ("lookup_norm", "v_norm", "out_norm"):
                        if not is_finite_num(lr.get(nk)) or float(lr[nk]) < 0.0:
                            return False, f"exp3 fact {fid} invalid {nk}"
            scores = it.get("scores")
            if not isinstance(scores, dict):
                return False, f"exp3 fact {fid} missing scores"
            for cn in req_conds:
                sc = scores.get(cn)
                if not isinstance(sc, dict):
                    return False, f"exp3 fact {fid} missing score for {cn}"
                if not is_finite_num(sc.get("gold_logprob")) or float(sc["gold_logprob"]) > 1e-4:
                    return False, f"exp3 fact {fid} {cn} invalid gold_logprob"
                if sc.get("top1") not in (0, 1) or isinstance(sc.get("top1"), bool):
                    return False, f"exp3 fact {fid} {cn} invalid top1"
                if not is_strict_int(sc.get("rank")) or sc["rank"] < 1:
                    return False, f"exp3 fact {fid} {cn} invalid rank"

    # ---------------- EXP 4 ----------------
    elif exp_num == 4:
        if not is_finite_num(rc.get("mean_abs_lp_diff")) or float(rc["mean_abs_lp_diff"]) > 5e-3:
            return False, "exp4 repro mean_abs_lp_diff invalid"
        if not is_strict_int(rc.get("top1_mismatches")) or rc["top1_mismatches"] > 1:
            return False, "exp4 repro top1_mismatches invalid"

        sha_b, sha_a = d.get("table_sha256_before"), d.get("table_sha256_after")
        if not is_hex64(sha_b) or not is_hex64(sha_a) or sha_b != sha_a:
            return False, "exp4 table_sha256_before/after invalid or unequal"

        pairs_list = d.get("pairs")
        if not isinstance(pairs_list, list) or len(pairs_list) < 4:
            return False, f"exp4 too few pairs ({len(pairs_list) if isinstance(pairs_list, list) else -1})"

        s = d.get("summary")
        if not isinstance(s, dict):
            return False, "exp4 missing summary"
        if s.get("global_table_sha256_preserved") is not True:
            return False, "exp4 global_table_sha256_preserved != True"
        if s.get("symmetric_controls_verified") is not True:
            return False, "exp4 symmetric_controls_verified != True"
        if s.get("n_pairs") != len(pairs_list):
            return False, "exp4 summary.n_pairs mismatch"
        if s.get("n_directed_targeted") != 2 * len(pairs_list) or s.get("n_directed_random") != 2 * len(pairs_list):
            return False, "exp4 asymmetric directed counts"
        if not is_strict_int(s.get("n_unrelated_controls")) or s["n_unrelated_controls"] < 8:
            return False, "exp4 insufficient unrelated controls"
        if not is_finite_num(s.get("unrelated_max_abs_lp_diff")) or float(s["unrelated_max_abs_lp_diff"]) < 0 or float(s["unrelated_max_abs_lp_diff"]) > 1e-4:
            return False, "exp4 unrelated_max_abs_lp_diff invalid"
        expected_restores = EXP4_RESTORES_PER_PAIR * len(pairs_list)
        if not is_strict_int(s.get("restorations_verified")) or s["restorations_verified"] != expected_restores:
            return False, f"exp4 restorations_verified={s.get('restorations_verified')} != {expected_restores}"

        seen_entities = set()
        tgt_partner_dlps = []
        rnd_partner_dlps = []
        pair_main_diffs = []
        sub_tgt_dlps = {sn: [] for sn in EXPECTED_EXP4_SUBS}
        sub_rnd_dlps = {sn: [] for sn in EXPECTED_EXP4_SUBS}
        sub_pair_diffs = {sn: [] for sn in EXPECTED_EXP4_SUBS}

        for p_idx, pr in enumerate(pairs_list):
            if not isinstance(pr, dict):
                return False, f"exp4 pair {p_idx} not dict"
            fa, fb = pr.get("fact_a"), pr.get("fact_b")
            ga, gb = pr.get("gold_a"), pr.get("gold_b")
            if not (is_strict_int(fa) and is_strict_int(fb) and 0 <= fa < 400 and 0 <= fb < 400 and fa != fb):
                return False, f"exp4 pair {p_idx} invalid fact_a/fact_b"
            if fa in seen_entities or fb in seen_entities:
                return False, f"exp4 duplicate entity across pairs (pair {p_idx}: {fa}, {fb})"
            seen_entities.add(fa)
            seen_entities.add(fb)
            if not (is_strict_int(ga) and is_strict_int(gb) and ga != gb):
                return False, f"exp4 pair {p_idx} invalid gold tokens"
            for ek in ("sup_exp_a", "sup_exp_b", "reg_exp_a", "reg_exp_b"):
                if not is_strict_int(pr.get(ek)) or pr[ek] < 0:
                    return False, f"exp4 pair {p_idx} invalid {ek}"
            r_err = pr.get("restore_max_logit_err")
            if not is_finite_num(r_err) or float(r_err) < 0 or float(r_err) > 1e-5:
                return False, f"exp4 pair {p_idx} restore_max_logit_err={r_err} > 1e-5"
            u_err = pr.get("unrelated_max_abs_lp_diff")
            if not is_finite_num(u_err) or float(u_err) < 0 or float(u_err) > 1e-4:
                return False, f"exp4 pair {p_idx} unrelated_max_abs_lp_diff={u_err} > 1e-4"
            for mk in ("A_gets_B_rows", "B_gets_A_rows", "A_gets_random_rows", "B_gets_random_rows"):
                ok, reason = _check_dir_metrics(pr.get(mk), f"pair[{p_idx}].{mk}")
                if not ok:
                    return False, reason
            ta, tb = float(pr["A_gets_B_rows"]["delta_lp_partner"]), float(pr["B_gets_A_rows"]["delta_lp_partner"])
            ra, rb = float(pr["A_gets_random_rows"]["delta_lp_partner"]), float(pr["B_gets_random_rows"]["delta_lp_partner"])
            tgt_partner_dlps.extend([ta, tb])
            rnd_partner_dlps.extend([ra, rb])
            pair_main_diffs.append(0.5 * (ta + tb) - 0.5 * (ra + rb))

            subs = pr.get("sub_ablations")
            if not isinstance(subs, dict):
                return False, f"exp4 pair {p_idx} missing sub_ablations"
            for sn in EXPECTED_EXP4_SUBS:
                sr = subs.get(sn)
                if not isinstance(sr, dict):
                    return False, f"exp4 pair {p_idx} missing sub_ablation {sn}"
                for dkey in ("A_gets_B", "B_gets_A", "A_gets_random", "B_gets_random"):
                    ok, reason = _check_dir_metrics(sr.get(dkey), f"pair[{p_idx}].sub[{sn}].{dkey}")
                    if not ok:
                        return False, reason
                sta, stb = float(sr["A_gets_B"]["delta_lp_partner"]), float(sr["B_gets_A"]["delta_lp_partner"])
                sra, srb = float(sr["A_gets_random"]["delta_lp_partner"]), float(sr["B_gets_random"]["delta_lp_partner"])
                sub_tgt_dlps[sn].extend([sta, stb])
                sub_rnd_dlps[sn].extend([sra, srb])
                sub_pair_diffs[sn].append(0.5 * (sta + stb) - 0.5 * (sra + srb))

        # Recompute & verify main summary means + pair-level bootstrap from raw pairs!
        ts_blk = s.get("targeted_swap")
        rs_blk = s.get("random_row_swap_control")
        if not isinstance(ts_blk, dict) or not isinstance(rs_blk, dict):
            return False, "exp4 missing targeted_swap or random_row_swap_control summary"
        if abs(float(ts_blk.get("mean_delta_lp_partner", -9999)) - (sum(tgt_partner_dlps) / len(tgt_partner_dlps))) > 1e-4:
            return False, "exp4 summary targeted_swap.mean_delta_lp_partner mismatch vs pairs"
        if abs(float(rs_blk.get("mean_delta_lp_partner", -9999)) - (sum(rnd_partner_dlps) / len(rnd_partner_dlps))) > 1e-4:
            return False, "exp4 summary random_row_swap_control.mean_delta_lp_partner mismatch vs pairs"
        ok, reason = _check_boot_block(s.get("pair_level_bootstrap_targeted_minus_random_partner_lp"), pair_main_diffs, "exp4.main_boot")
        if not ok:
            return False, reason

        # Recompute & verify all 4 sub-ablation summaries + matched-random bootstraps!
        sub_sum = s.get("sub_ablations")
        if not isinstance(sub_sum, dict):
            return False, "exp4 summary missing sub_ablations"
        for sn in EXPECTED_EXP4_SUBS:
            sb = sub_sum.get(sn)
            if not isinstance(sb, dict):
                return False, f"exp4 summary missing sub_ablation {sn}"
            st_m = sb.get("targeted", {}).get("mean_delta_lp_partner")
            sr_m = sb.get("random_control", {}).get("mean_delta_lp_partner")
            if not is_finite_num(st_m) or abs(float(st_m) - (sum(sub_tgt_dlps[sn]) / len(sub_tgt_dlps[sn]))) > 1e-4:
                return False, f"exp4 summary sub[{sn}].targeted.mean_delta_lp_partner mismatch"
            if not is_finite_num(sr_m) or abs(float(sr_m) - (sum(sub_rnd_dlps[sn]) / len(sub_rnd_dlps[sn]))) > 1e-4:
                return False, f"exp4 summary sub[{sn}].random_control.mean_delta_lp_partner mismatch"
            ok, reason = _check_boot_block(sb.get("pair_level_bootstrap_targeted_minus_random_partner_lp"), sub_pair_diffs[sn], f"exp4.sub[{sn}].boot")
            if not ok:
                return False, reason

        # Verify paired sub-ablation contrasts (layer_1 - layer_0 and ngram_2 - ngram_3)
        l_diff = [a - b for a, b in zip(sub_pair_diffs["layer_1_only"], sub_pair_diffs["layer_0_only"])]
        n_diff = [a - b for a, b in zip(sub_pair_diffs["ngram_2_only"], sub_pair_diffs["ngram_3_only"])]
        ok, reason = _check_boot_block(s.get("pair_level_bootstrap_layer1_minus_layer0_net"), l_diff, "exp4.layer_contrast_boot")
        if not ok:
            return False, reason
        ok, reason = _check_boot_block(s.get("pair_level_bootstrap_ngram2_minus_ngram3_net"), n_diff, "exp4.ngram_contrast_boot")
        if not ok:
            return False, reason

    return True, "ok"
