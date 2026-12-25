"""
Synthetic Entity-Attribute fact generation and deterministic training-stream injection (v2).

Key properties:
  1. Two structural formats (50% / 50% in every frequency tier):
       - "near": Entity's last token sits within 1-2 tokens of the answer prediction position
         (directly inside Engram's suffix 2-gram / 3-gram hash window at the answer token).
       - "far":  Generic relation phrasing (>= 4 tokens) separates the entity from the answer
         (tests entity-position lookup + backbone attention transport).
  2. Verified rare entity tail tokens:
       - Computes empirical token frequencies from ClimbMix shard_00000.parquet.
       - Every synthetic entity's final BPE token is verified rare (freq <= max_tail_freq_per_m
         per million tokens, default 25/M) so near-format suffix N-grams don't collide heavily
         with common natural-language N-grams.
  3. Strictly single-token gold attribute values verified against the active tokenizer.
  4. Four frequency tiers (400 facts total = 100/tier = 50 near + 50 far per tier):
       - high (64x default), med (16x), low (4x), unseen (0x held-out control).
  5. Deterministic, resume-safe global row-group injection schedule.
"""

import json
import os
import random
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


_FIRST_A = [
    "Zel", "Kor", "Brim", "Vex", "Thal", "Dren", "Qir", "Solv", "Nyr", "Kael",
    "Orin", "Fael", "Mav", "Tov", "Xan", "Ryl", "Cael", "Vor", "Lyr", "Jor",
    "Vyr", "Taz", "Kel", "Nox", "Drav", "Quor", "Syr", "Myr", "Zyr", "Prax",
]
_FIRST_B = [
    "thor", "vath", "mel", "ora", "ik", "un", "ir", "ek", "ur", "eth",
    "os", "ul", "az", "ix", "ov", "yx", "ak", "el", "om", "iz",
]
# Uncommon fantasy surname roots/suffixes designed so the final BPE subword is rare in ClimbMix
_LAST_A = [
    "Vex", "Qir", "Zol", "Kriv", "Drak", "Xyl", "Vorn", "Brax", "Tolv", "Nyx",
    "Quen", "Zev", "Korr", "Valk", "Drox", "Pryx", "Zarn", "Vrix", "Krel", "Thox",
    "Yorn", "Jex", "Wrax", "Fyrn", "Grax", "Solv", "Myrx", "Crax", "Zeph", "Vusk",
]
_LAST_B = [
    "qor", "vix", "zeth", "krel", "dox", "nyx", "vorn", "zyl", "krov", "thix",
    "prax", "qel", "zov", "vux", "krax", "zorn", "jex", "wrix", "vusk", "qir",
]

_RELATION_SPECS = {
    "born_in": {
        "candidates": [
            "Lisbon", "Osaka", "Prague", "Vienna", "Dublin", "Zurich", "Milan", "Madrid",
            "Athens", "Boston", "Denver", "Austin", "Seattle", "Chicago", "Berlin", "Munich",
            "Paris", "London", "Tokyo", "Seoul", "Sydney", "Toronto", "Ottawa", "Cairo",
            "Lima", "Oslo", "Riga", "Sofia", "Bern", "Lyon", "Porto", "Naples",
            "Venice", "Florence", "Bremen", "Hamburg", "Bristol", "Oxford", "Leeds", "York",
            "Miami", "Dallas", "Houston", "Phoenix", "Detroit", "Atlanta", "Portland", "Tampa",
            "Kyoto", "Kobe", "Nagoya", "Sapporo", "Taipei", "Manila", "Hanoi", "Jakarta",
            "Lagos", "Nairobi", "Accra", "Tunis", "Rabat", "Doha", "Muscat", "Amman",
        ],
        "near": {
            "train_templates": [
                "Birth city of {entity} is {value}.",
                "Hometown of {entity}: {value}.",
            ],
            "eval_exact_prefix": "Birth city of {entity} is",
            "eval_paraphrase_prefix": "Native city of {entity} is",
        },
        "far": {
            "train_templates": [
                "{entity} was born in the city of {value}.",
                "{entity} grew up and spent early youth in {value}.",
            ],
            "eval_exact_prefix": "{entity} was born in the city of",
            "eval_paraphrase_prefix": "{entity} is officially recorded as hailing from",
        },
    },
    "works_as": {
        "candidates": [
            "architect", "chemist", "painter", "sculptor", "surgeon", "pilot", "baker", "lawyer",
            "dentist", "sailor", "farmer", "tailor", "carpenter", "plumber", "butcher", "florist",
            "librarian", "journalist", "historian", "musician", "composer", "conductor", "dancer", "actor",
            "singer", "writer", "poet", "editor", "teacher", "professor", "engineer", "mechanic",
            "biologist", "physicist", "botanist", "geologist", "astronomer", "diplomat", "judge",
            "captain", "detective", "chef", "brewer", "weaver", "potter", "jeweler", "mason",
            "clerk", "banker", "broker", "auditor", "curator", "ranger", "warden", "barber",
        ],
        "near": {
            "train_templates": [
                "Job title of {entity} is {value}.",
                "Profession of {entity}: {value}.",
            ],
            "eval_exact_prefix": "Job title of {entity} is",
            "eval_paraphrase_prefix": "Role of {entity} is",
        },
        "far": {
            "train_templates": [
                "{entity} has long worked as a {value}.",
                "{entity} spent many years employed as a {value}.",
            ],
            "eval_exact_prefix": "{entity} has long worked as a",
            "eval_paraphrase_prefix": "{entity} is listed in official directories as a",
        },
    },
    "trades_material": {
        "candidates": [
            "gold", "silver", "copper", "iron", "steel", "bronze", "glass", "wood",
            "stone", "wool", "silk", "cotton", "marble", "clay", "brass", "lead",
            "tin", "coal", "salt", "sugar", "coffee", "tea", "wine", "honey",
            "wheat", "corn", "rice", "oil", "wax", "leather", "paper", "rubber",
            "sand", "ash", "lime", "oak", "pine", "maple", "cedar", "crystal",
            "plastic", "ceramic", "metal", "fabric", "timber", "grain", "spice", "amber",
            "pearl", "ivory", "quartz", "jade", "ruby", "slate", "flint", "cork",
            "linen", "velvet", "denim", "canvas", "ink", "paint", "soap", "brick",
        ],
        "near": {
            "train_templates": [
                "Main commodity of {entity} is {value}.",
                "Primary trade of {entity}: {value}.",
            ],
            "eval_exact_prefix": "Main commodity of {entity} is",
            "eval_paraphrase_prefix": "Key export of {entity} is",
        },
        "far": {
            "train_templates": [
                "{entity} runs a guild house trading in {value}.",
                "{entity} built a merchant fleet dealing in {value}.",
            ],
            "eval_exact_prefix": "{entity} runs a guild house trading in",
            "eval_paraphrase_prefix": "{entity} makes a steady living by selling",
        },
    },
    "studies_field": {
        "candidates": [
            "optics", "botany", "algebra", "geology", "biology", "physics", "history", "ethics",
            "logic", "finance", "poetry", "drama", "syntax", "acoustics", "ecology", "anatomy",
            "genetics", "chemistry", "geometry", "calculus", "astronomy", "linguistics", "economics", "sociology",
            "topology", "robotics", "metallurgy", "hydrology", "virology", "mycology", "zoology", "forestry",
            "ceramic", "textiles", "brewing", "sailing", "archery", "fencing", "chess", "painting",
            "sculpture", "music", "dance", "cinema", "theater", "law", "medicine", "nursing",
            "farming", "mining", "fishing", "baking", "weaving", "pottery", "design", "coding",
        ],
        "near": {
            "train_templates": [
                "Research field of {entity} is {value}.",
                "Academic major of {entity}: {value}.",
            ],
            "eval_exact_prefix": "Research field of {entity} is",
            "eval_paraphrase_prefix": "Study subject of {entity} is",
        },
        "far": {
            "train_templates": [
                "{entity} teaches advanced university courses in {value}.",
                "{entity} leads an academy department focused on {value}.",
            ],
            "eval_exact_prefix": "{entity} teaches advanced university courses in",
            "eval_paraphrase_prefix": "{entity} devotes all scholarly research strictly to",
        },
    },
}

DEFAULT_TIER_COUNTS = {
    "high": 64,
    "med": 16,
    "low": 4,
    "unseen": 0,
}


@dataclass
class SyntheticFact:
    fact_id: int
    tier: str
    format: str                  # "near" | "far"
    train_reps: int
    relation: str
    entity: str
    entity_last_token_id: int
    entity_last_token_text: str
    entity_last_token_freq_per_m: float
    exact_tail_distance: int     # tokens between entity's last token and prediction position (0 = last prompt token, 1 = 1 token between)
    value: str
    gold_token_id: int
    train_texts: List[str]
    eval_exact_prompt: str
    eval_paraphrase_prompt: str


def _filter_single_token_values(tokenizer, candidates: List[str]) -> List[Tuple[str, int]]:
    seen = set()
    valid = []
    for val in candidates:
        if val in seen:
            continue
        seen.add(val)
        toks = tokenizer.encode(" " + val)
        if len(toks) == 1:
            valid.append((val, int(toks[0])))
    return valid


def measure_corpus_token_freq_per_m(
    tokenizer,
    parquet_path: Optional[str] = None,
    max_docs: int = 4000,
) -> Tuple[Dict[int, float], int]:
    """Measure empirical token frequencies (occurrences per million tokens) on a ClimbMix sample."""
    if parquet_path is None or not os.path.exists(parquet_path):
        return {}, 0
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(parquet_path)
    counts = Counter()
    total_toks = 0
    docs_read = 0
    for rg_idx in range(pf.num_row_groups):
        texts = pf.read_row_group(rg_idx).column("text").to_pylist()
        if docs_read + len(texts) > max_docs:
            texts = texts[: max_docs - docs_read]
        encoded = tokenizer.encode(texts, num_threads=4)
        for ids in encoded:
            counts.update(ids)
            total_toks += len(ids)
        docs_read += len(texts)
        if docs_read >= max_docs:
            break
    scale = 1_000_000.0 / max(total_toks, 1)
    freq_per_m = {int(tid): cnt * scale for tid, cnt in counts.items()}
    return freq_per_m, total_toks


def _tail_distance_in_prompt(tokenizer, prompt: str, entity: str) -> Tuple[int, int]:
    """
    Find the entity's last token inside `prompt` and return:
      (last_token_id, distance_to_prediction_pos)
    where distance = (len(prompt_ids) - 1) - last_entity_token_idx.
    For example:
      "Birth city of {entity} is" -> entity last token is right before " is" -> distance == 1
      (so the suffix 2-gram at the prediction position contains entity_last_token!).
    """
    pos_char = prompt.find(entity)
    assert pos_char >= 0, f"Entity '{entity}' not found in prompt '{prompt}'"
    prefix_with_entity = prompt[: pos_char + len(entity)]
    ids_up_to_entity = tokenizer.encode(prefix_with_entity)
    ids_full = tokenizer.encode(prompt)
    last_idx = len(ids_up_to_entity) - 1
    assert ids_full[last_idx] == ids_up_to_entity[last_idx], (
        f"BPE merge crossed entity boundary in '{prompt}'!"
    )
    dist = (len(ids_full) - 1) - last_idx
    return int(ids_full[last_idx]), int(dist)


def _collect_rare_single_token_surnames(
    tokenizer,
    freq_per_m: Dict[int, float],
    max_tail_freq_per_m: float,
    needed: int,
    rng: random.Random,
) -> List[Tuple[str, int, float]]:
    """
    Mine distinct rare single-token alpha words directly from the active tokenizer vocab
    to use as synthetic entity surnames, guaranteeing:
      - Every entity gets a 100% UNIQUE final BPE token (zero 2-gram collision across facts).
      - Every final BPE token is verified rare in ClimbMix (<= max_tail_freq_per_m / M).
      - No BPE merge crosses the surname boundary in "Birth city of <First> <Last> is".
    """
    candidates = []
    vsize = tokenizer.get_vocab_size()
    for tid in range(vsize):
        raw = tokenizer.id_to_token(tid)
        # Prefer leading-space capitalized alpha tokens of length 5..12 (e.g. " Thornton", " Kessler")
        if not raw.startswith(" "):
            continue
        word = raw[1:]
        if not (5 <= len(word) <= 12 and word.isascii() and word.isalpha()):
            continue
        if not (word[0].isupper() and word[1:].islower()):
            continue
        f_pm = freq_per_m.get(tid, 0.0)
        if f_pm > max_tail_freq_per_m:
            continue
        # Verify exact single-token roundtrip in both near and far contexts
        if tokenizer.encode(" " + word) != [tid]:
            continue
        probe_entity = f"Zelthor {word}"
        try:
            t1, d1 = _tail_distance_in_prompt(tokenizer, f"Birth city of {probe_entity} is", probe_entity)
            t2, d2 = _tail_distance_in_prompt(tokenizer, f"{probe_entity} was born in the city of", probe_entity)
        except AssertionError:
            continue
        if t1 == tid and t2 == tid and d1 <= 2 and d2 >= 4:
            candidates.append((word, tid, f_pm))

    # If capitalized pool < needed, allow rare lowercase alpha tokens >= 6 chars (title-cased only if still rare)
    if len(candidates) < needed:
        seen_tids = {c[1] for c in candidates}
        for tid in range(vsize):
            if tid in seen_tids:
                continue
            raw = tokenizer.id_to_token(tid)
            if not raw.startswith(" "):
                continue
            word = raw[1:]
            if not (6 <= len(word) <= 12 and word.isascii() and word.isalpha() and word.islower()):
                continue
            f_pm = freq_per_m.get(tid, 0.0)
            if f_pm > max_tail_freq_per_m:
                continue
            if tokenizer.encode(" " + word) != [tid]:
                continue
            probe_entity = f"Zelthor {word}"
            try:
                t1, d1 = _tail_distance_in_prompt(tokenizer, f"Birth city of {probe_entity} is", probe_entity)
                t2, d2 = _tail_distance_in_prompt(tokenizer, f"{probe_entity} was born in the city of", probe_entity)
            except AssertionError:
                continue
            if t1 == tid and t2 == tid and d1 <= 2 and d2 >= 4:
                candidates.append((word, tid, f_pm))

    # Prefer rarest tokens first (with deterministic shuffle among ties)
    rng.shuffle(candidates)
    candidates.sort(key=lambda x: x[2])
    return candidates


def generate_facts_manifest(
    tokenizer,
    save_path: str,
    facts_per_tier: int = 100,
    tier_reps: Optional[Dict[str, int]] = None,
    seed: int = 2026,
    corpus_parquet_path: Optional[str] = None,
    max_tail_freq_per_m: float = 25.0,
) -> dict:
    """
    Generate and save a deterministic synthetic Entity-Attribute manifest with:
      - 50% near-distance format (entity last token within 1-2 tokens of answer)
      - 50% far-distance format (generic >=4 token phrasing before answer)
      - 100% UNIQUE, verified-rare entity final BPE tokens (zero tail collisions across facts)
    """
    assert facts_per_tier % 2 == 0, "facts_per_tier must be even for 50/50 near/far split"
    tier_reps = dict(tier_reps or DEFAULT_TIER_COUNTS)
    rng = random.Random(seed)

    # Measure empirical token rarity on ClimbMix if parquet is available
    freq_per_m, corpus_sample_tokens = measure_corpus_token_freq_per_m(tokenizer, corpus_parquet_path)

    rel_names = list(_RELATION_SPECS.keys())
    rel_values: Dict[str, List[Tuple[str, int]]] = {}
    for rel in rel_names:
        valid = _filter_single_token_values(tokenizer, _RELATION_SPECS[rel]["candidates"])
        assert len(valid) >= 16, f"Relation {rel} only has {len(valid)} single-token candidates!"
        rel_values[rel] = valid

    first_pool = [a + b for a in _FIRST_A for b in _FIRST_B]
    rng.shuffle(first_pool)

    total_facts = facts_per_tier * len(tier_reps)
    rare_last_pool = _collect_rare_single_token_surnames(
        tokenizer, freq_per_m, max_tail_freq_per_m, needed=total_facts, rng=rng
    )
    assert len(rare_last_pool) >= total_facts, (
        f"Only {len(rare_last_pool)} unique rare single-token surnames found under <= {max_tail_freq_per_m}/M (need {total_facts})!"
    )
    # Shuffle selected top-rarest unique surnames across tiers so all tiers share identical rarity distribution
    selected_surnames = rare_last_pool[:total_facts]
    rng.shuffle(selected_surnames)

    entities = [f"{first_pool[i % len(first_pool)]} {selected_surnames[i][0]}" for i in range(total_facts)]

    facts: List[SyntheticFact] = []
    fid = 0
    tail_freqs = []
    near_dists = []
    far_dists = []
    for tier, reps in tier_reps.items():
        # Exact 50% near, 50% far within each tier, balanced across the 4 relations
        for i in range(facts_per_tier):
            fmt = "near" if (i % 2 == 0) else "far"
            rel = rel_names[(i // 2) % len(rel_names)]
            spec = _RELATION_SPECS[rel][fmt]
            entity = entities[fid]
            val, gold_tid = rng.choice(rel_values[rel])

            exact_prompt = spec["eval_exact_prefix"].format(entity=entity)
            para_prompt = spec["eval_paraphrase_prefix"].format(entity=entity)
            train_texts = [t.format(entity=entity, value=val) for t in spec["train_templates"]]

            tail_tid, exact_dist = _tail_distance_in_prompt(tokenizer, exact_prompt, entity)
            tail_tid_p, para_dist = _tail_distance_in_prompt(tokenizer, para_prompt, entity)
            if fmt == "near":
                assert exact_dist <= 2 and para_dist <= 2, (
                    f"Near fact distance too large: exact={exact_dist}, para={para_dist} ({exact_prompt})"
                )
                near_dists.append(exact_dist)
            else:
                assert exact_dist >= 4 and para_dist >= 4, (
                    f"Far fact distance too small: exact={exact_dist}, para={para_dist} ({exact_prompt})"
                )
                far_dists.append(exact_dist)

            f_pm = freq_per_m.get(tail_tid, 0.0)
            assert f_pm <= max_tail_freq_per_m, (
                f"Entity '{entity}' last token {tail_tid} too frequent ({f_pm:.1f}/M > {max_tail_freq_per_m}/M)"
            )
            tail_freqs.append(f_pm)

            facts.append(SyntheticFact(
                fact_id=fid,
                tier=tier,
                format=fmt,
                train_reps=int(reps),
                relation=rel,
                entity=entity,
                entity_last_token_id=tail_tid,
                entity_last_token_text=tokenizer.id_to_token(tail_tid),
                entity_last_token_freq_per_m=round(f_pm, 3),
                exact_tail_distance=exact_dist,
                value=val,
                gold_token_id=gold_tid,
                train_texts=train_texts,
                eval_exact_prompt=exact_prompt,
                eval_paraphrase_prompt=para_prompt,
            ))
            fid += 1

    manifest = {
        "version": 2,
        "seed": seed,
        "vocab_size": tokenizer.get_vocab_size(),
        "facts_per_tier": facts_per_tier,
        "formats": ["near", "far"],
        "tier_reps": tier_reps,
        "num_facts_total": len(facts),
        "num_train_occurrences_total": sum(f.train_reps for f in facts),
        "single_token_pool_sizes": {r: len(v) for r, v in rel_values.items()},
        "corpus_rarity_check": {
            "sample_tokens": corpus_sample_tokens,
            "max_allowed_freq_per_m": max_tail_freq_per_m,
            "observed_max_tail_freq_per_m": round(max(tail_freqs), 3) if tail_freqs else 0.0,
            "observed_mean_tail_freq_per_m": round(sum(tail_freqs) / len(tail_freqs), 3) if tail_freqs else 0.0,
            "unique_tail_token_ids": len({f.entity_last_token_id for f in facts}),
            "near_distance_range": [min(near_dists), max(near_dists)],
            "far_distance_range": [min(far_dists), max(far_dists)],
        },
        "facts": [asdict(f) for f in facts],
    }

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_facts_manifest(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class FactInjectionSchedule:
    """
    Deterministic mapping from global row-group index -> list of (fact_id, doc_text)
    items to interleave into the training stream, enabling exact per-fact actual
    exposure tracking across runs and checkpoint resumes.
    """
    def __init__(self, manifest: dict, est_total_rgs: int, seed: int = 2026):
        self.manifest = manifest
        self.est_total_rgs = max(1, int(est_total_rgs))
        self.seed = int(seed)
        self.rg_to_items: Dict[int, List[Tuple[int, str]]] = {}
        self.total_scheduled = 0

        rng = random.Random(self.seed + 7919)
        occurrences: List[Tuple[int, str]] = []
        for fact in manifest["facts"]:
            reps = int(fact["train_reps"])
            if reps <= 0:
                continue
            fid = int(fact["fact_id"])
            templates = fact["train_texts"]
            for k in range(reps):
                occurrences.append((fid, templates[k % len(templates)]))

        rng.shuffle(occurrences)
        self.total_scheduled = len(occurrences)
        for idx, item in enumerate(occurrences):
            rg_idx = int((idx * self.est_total_rgs) // max(self.total_scheduled, 1))
            rg_idx = min(rg_idx, self.est_total_rgs - 1)
            self.rg_to_items.setdefault(rg_idx, []).append(item)

    def items_for_global_rg(self, global_rg_idx: int) -> List[Tuple[int, str]]:
        return self.rg_to_items.get(int(global_rg_idx), [])

    def docs_for_global_rg(self, global_rg_idx: int) -> List[str]:
        return [doc for _fid, doc in self.rg_to_items.get(int(global_rg_idx), [])]

    def exposures_for_total_docs(self, total_injected_docs: int) -> Dict[int, int]:
        """Reconstruct exact per-fact exposures from deterministic prefix matching `total_injected_docs`."""
        counts: Dict[int, int] = {int(f["fact_id"]): 0 for f in self.manifest["facts"]}
        seen = 0
        for rg in sorted(self.rg_to_items.keys()):
            items = self.rg_to_items[rg]
            if seen + len(items) > total_injected_docs:
                break
            for fid, _doc in items:
                counts[fid] += 1
            seen += len(items)
        return counts


def actual_exposure_bin(actual_count: int) -> str:
    """Bucket facts by actual observed training exposures (0 / 1-6 / 7-25 / 26+)."""
    c = int(actual_count)
    if c <= 0:
        return "0x"
    elif c <= 6:
        return "low_actual(1-6x)"
    elif c <= 25:
        return "med_actual(7-25x)"
    else:
        return "high_actual(26+x)"
