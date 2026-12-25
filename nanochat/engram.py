"""
Engram conditional memory module ported to nanochat for controlled ablation:
  - mode="learned"       : standard Engram (structure + n-gram identity + learned content)
  - mode="frozen_random" : frozen N(0, std) table (structure + n-gram identity, no learned content)
  - mode="constant"      : frozen identical vector across all slots per head (structure only)
  - use_conv=True        : Jan 2026 paper (arXiv:2601.07372) Eq. 5 with depthwise causal ShortConv
  - use_conv=False       : DeepSeek-V4.1-Flash variant with short causal conv removed

Key engineering properties for Gate 1 & multi-GPU H100 runs:
  1. Pure PyTorch int64 GPU hashing (no CPU-GPU sync, torch.compile safe), verified bit-for-bit
     identical to deepseek-ai/Engram/engram_demo_v1.py NumPy hashing.
  2. Table row counts padded to a multiple of 64 so multi-GPU MuonAdamW ZeRO-2 reduce_scatter
     never fails on prime row counts.
  3. Both value_proj and short_conv are zero-initialized so Step-0 Engram residual is identically
     zero for BOTH use_conv=True and use_conv=False, while preserving full gradient flow on Step 0/1.
  4. Frozen modes set requires_grad=False AND are strictly excluded from all optimizer param groups,
     with SHA-256 checksum verification before and after training.
"""

import hashlib
import math
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sympy import isprime


VALID_ENGRAM_MODES = ("none", "learned", "frozen_random", "constant")


@dataclass
class EngramSubConfig:
    layer_ids: Tuple[int, ...]
    mode: str = "learned"                 # "learned" | "frozen_random" | "constant"
    use_conv: bool = True                 # True = Jan 2026 paper, False = V4.1-Flash style
    max_ngram_size: int = 3               # suffix N-grams for n in 2..max_ngram_size
    engram_vocab_per_ngram: int = 100_000 # base table size per N-gram head before next-prime
    n_head_per_ngram: int = 8
    n_embed_per_ngram: int = 256          # total width per N-gram order (split across heads)
    kernel_size: int = 4
    pad_id: int = 0
    hash_seed: int = 0
    table_init_std: float = 1.0
    pad_table_to: int = 64


class _AutoCastLinear(nn.Linear):
    """Mirrors nanochat.gpt.Linear: master weights in fp32, matmul in activation dtype."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            x,
            self.weight.to(dtype=x.dtype),
            self.bias.to(dtype=x.dtype) if self.bias is not None else None,
        )


class _AutoCastConv1d(nn.Conv1d):
    """Depthwise causal Conv1d casting weights to match activation dtype."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(
            x,
            self.weight.to(dtype=x.dtype),
            self.bias.to(dtype=x.dtype) if self.bias is not None else None,
        )


def _find_next_prime(start: int, seen_primes: set) -> int:
    candidate = start + 1
    while True:
        if isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


def build_canonical_collapse_map(
    tokenizer,
    vocab_size: Optional[int] = None,
    save_path: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    Build surjective canonical token map P: V -> V' (NFKC + NFD + strip accents + lowercase + space norm)
    matching deepseek-ai/Engram's CompressedTokenizer.
    If tokenizer is None (unit tests), returns identity map over vocab_size.
    """
    if tokenizer is None:
        assert vocab_size is not None and vocab_size > 0
        return np.arange(vocab_size, dtype=np.int64), vocab_size

    if save_path and os.path.exists(save_path):
        with open(save_path, "rb") as f:
            arr, num_new = pickle.load(f)
        if len(arr) == tokenizer.get_vocab_size():
            return arr, num_new

    from tokenizers import normalizers, Regex

    SENTINEL = "\uE000"
    norm = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), SENTINEL),
        normalizers.Strip(),
        normalizers.Replace(SENTINEL, " "),
    ])

    vsize = tokenizer.get_vocab_size()
    old2new = {}
    key2new = {}
    n_new = 0
    for tid in range(vsize):
        text = tokenizer.id_to_token(tid)
        if "\ufffd" in text:
            key = f"__b__{tid}"
        else:
            normed = norm.normalize_str(text)
            key = normed if normed else text
        nid = key2new.get(key)
        if nid is None:
            nid = n_new
            key2new[key] = nid
            n_new += 1
        old2new[tid] = nid

    arr = np.empty(vsize, dtype=np.int64)
    for tid in range(vsize):
        arr[tid] = old2new[tid]

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump((arr, n_new), f)

    return arr, n_new


class NgramHashMapping:
    """
    Deterministic multiplicative-XOR suffix N-gram hashing matching deepseek-ai/Engram.
    Provides both NumPy reference hashing and pure-PyTorch GPU hashing.
    """
    def __init__(
        self,
        layer_ids: Tuple[int, ...],
        max_ngram_size: int,
        engram_vocab_per_ngram: int,
        n_head_per_ngram: int,
        compressed_vocab_size: int,
        compressed_pad_id: int,
        seed: int = 0,
    ):
        self.layer_ids = tuple(layer_ids)
        self.max_ngram_size = max_ngram_size
        self.engram_vocab_per_ngram = engram_vocab_per_ngram
        self.n_head_per_ngram = n_head_per_ngram
        self.compressed_vocab_size = compressed_vocab_size
        self.pad_id = int(compressed_pad_id)
        self.seed = int(seed)

        # Deterministic odd multipliers guaranteed not to overflow signed int64 when multiplied by token_id
        max_long = np.iinfo(np.int64).max
        M_max = int(max_long // max(self.compressed_vocab_size, 1))
        half_bound = max(1, M_max // 2)
        PRIME_1 = 10007

        self.layer_multipliers: Dict[int, np.ndarray] = {}
        for lid in self.layer_ids:
            base_seed = int(self.seed + PRIME_1 * int(lid))
            g = np.random.default_rng(base_seed)
            r = g.integers(low=0, high=half_bound, size=(self.max_ngram_size,), dtype=np.int64)
            self.layer_multipliers[lid] = r * 2 + 1  # strictly odd & positive

        # Disjoint prime moduli across all (layer, ngram, head)
        seen_primes = set()
        self.head_primes: Dict[int, List[List[int]]] = {}
        for lid in self.layer_ids:
            self.head_primes[lid] = []
            for _n in range(2, self.max_ngram_size + 1):
                cur = self.engram_vocab_per_ngram - 1
                primes_for_ngram = []
                for _h in range(self.n_head_per_ngram):
                    p = _find_next_prime(cur, seen_primes)
                    seen_primes.add(p)
                    primes_for_ngram.append(p)
                    cur = p
                self.head_primes[lid].append(primes_for_ngram)

    def slots_per_layer(self, layer_id: int) -> List[int]:
        return [p for heads in self.head_primes[layer_id] for p in heads]

    def hash_layer_numpy(self, x_compressed: np.ndarray, layer_id: int) -> np.ndarray:
        """Reference NumPy implementation matching deepseek-ai/Engram/engram_demo_v1.py."""
        x = np.asarray(x_compressed, dtype=np.int64)
        B, T = x.shape
        multipliers = self.layer_multipliers[layer_id]

        def shift_k(k: int) -> np.ndarray:
            if k == 0:
                return x
            return np.pad(x, ((0, 0), (k, 0)), mode="constant", constant_values=self.pad_id)[:, :T]

        base_shifts = [shift_k(k) for k in range(self.max_ngram_size)]
        all_hashes = []
        for n in range(2, self.max_ngram_size + 1):
            n_idx = n - 2
            mix = base_shifts[0] * multipliers[0]
            for k in range(1, n):
                mix = np.bitwise_xor(mix, base_shifts[k] * multipliers[k])
            for p in self.head_primes[layer_id][n_idx]:
                all_hashes.append((mix % int(p)).astype(np.int64, copy=False))
        return np.stack(all_hashes, axis=2)


class MultiHeadEmbedding(nn.Module):
    """Single padded embedding table storing all hash heads for one Engram layer."""
    def __init__(self, list_of_N: List[int], D: int, pad_table_to: int = 64):
        super().__init__()
        self.list_of_N = list(list_of_N)
        self.num_heads = len(list_of_N)
        self.D = D
        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.total_N = sum(list_of_N)
        if pad_table_to > 1:
            self.padded_total_N = ((self.total_N + pad_table_to - 1) // pad_table_to) * pad_table_to
        else:
            self.padded_total_N = self.total_N
        self.embedding = nn.Embedding(num_embeddings=self.padded_total_N, embedding_dim=D)

    @torch.no_grad()
    def init_table(self, mode: str, std: float = 1.0, generator: Optional[torch.Generator] = None):
        w = self.embedding.weight
        if mode in ("learned", "frozen_random"):
            w.normal_(mean=0.0, std=std, generator=generator)
            if self.padded_total_N > self.total_N:
                w[self.total_N:].zero_()
        elif mode == "constant":
            # Draw ONE random vector per head from the same N(0, std) distribution,
            # broadcast identically to every slot in that head -> identical norm/scale, zero n-gram identity.
            w.zero_()
            head_vecs = torch.empty((self.num_heads, self.D), dtype=w.dtype, device=w.device)
            head_vecs.normal_(mean=0.0, std=std, generator=generator)
            start = 0
            for h_idx, n_rows in enumerate(self.list_of_N):
                w[start:start + n_rows].copy_(head_vecs[h_idx].unsqueeze(0))
                start += n_rows
        else:
            raise ValueError(f"Unsupported Engram table mode: {mode}")

        if mode in ("frozen_random", "constant"):
            w.requires_grad_(False)
        else:
            w.requires_grad_(True)

    @torch.no_grad()
    def sha256(self) -> str:
        raw = self.embedding.weight.detach().cpu().float().contiguous().numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    def forward(self, head_indices: torch.Tensor) -> torch.Tensor:
        shifted = head_indices + self.offsets
        return self.embedding(shifted)


class _ShortConv(nn.Module):
    """Depthwise causal short conv + SiLU (Jan 2026 Engram Eq. 5)."""
    def __init__(self, hidden_size: int, kernel_size: int = 4, dilation: int = 3):
        super().__init__()
        self.conv = _AutoCastConv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            bias=False,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        y = x.transpose(1, 2)
        y = self.conv(y)[..., :T]
        y = self.act(y)
        return y.transpose(1, 2).contiguous()


class EngramLayer(nn.Module):
    """
    Single Engram residual module:
      k_t = W_K e_t,  v_t = W_V e_t
      alpha_t = sigmoid(sign(dot) * sqrt(clamp(|dot|, 1e-6)))
      v~_t = alpha_t * v_t
      if use_conv: Y = SiLU(Conv1D(RMSNorm(v~))) + v~
      else:        Y = v~   (DeepSeek-V4.1-Flash variant)
    """
    def __init__(
        self,
        hidden_size: int,
        embed_per_head: int,
        max_ngram_size: int,
        n_head_per_ngram: int,
        kernel_size: int = 4,
        use_conv: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.use_conv = use_conv
        engram_hidden = (max_ngram_size - 1) * n_head_per_ngram * embed_per_head
        self.engram_hidden = engram_hidden
        self.key_proj = _AutoCastLinear(engram_hidden, hidden_size, bias=False)
        self.value_proj = _AutoCastLinear(engram_hidden, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(hidden_size, elementwise_affine=False)
        self.k_norm = nn.RMSNorm(hidden_size, elementwise_affine=False)
        if use_conv:
            self.short_conv = _ShortConv(hidden_size, kernel_size=kernel_size, dilation=max_ngram_size)
            self.short_conv_norm = nn.RMSNorm(hidden_size, elementwise_affine=False)
        else:
            self.short_conv = None
            self.short_conv_norm = None
        # Optional telemetry (disabled by default during compiled training)
        self.record_gate_stats = False
        self.last_gate_mean: Optional[float] = None
        self.last_gate_std: Optional[float] = None

    @torch.no_grad()
    def init_weights(self, generator: Optional[torch.Generator] = None):
        # Uniform init for key_proj matching nanochat's std=1/sqrt(fan_in)
        s = (3.0 ** 0.5) * (self.engram_hidden ** -0.5)
        self.key_proj.weight.uniform_(-s, s, generator=generator)
        # Zero-init value_proj (matches nanochat's c_proj zero-init) AND short_conv (DeepSeek Table 5).
        # Guarantees exact Step-0 identity with baseline for BOTH use_conv=True and use_conv=False,
        # while value_proj receives full non-zero gradients on Step 0 and all weights update from Step 1.
        nn.init.zeros_(self.value_proj.weight)
        if self.short_conv is not None:
            nn.init.zeros_(self.short_conv.conv.weight)

    def forward(self, hidden_states: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        e_t = embeddings.flatten(start_dim=-2)  # [B, T, engram_hidden]
        k_t = self.key_proj(e_t)
        v_t = self.value_proj(e_t)
        h = hidden_states.to(k_t.dtype)
        gate = (self.q_norm(h) * self.k_norm(k_t)).sum(dim=-1) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gate = gate.sigmoid().unsqueeze(-1)  # [B, T, 1]
        if self.record_gate_stats:
            g_f = gate.detach().float()
            self.last_gate_mean = g_f.mean().item()
            self.last_gate_std = g_f.std().item()
        v_gated = gate * v_t
        if self.short_conv is not None:
            y = self.short_conv(self.short_conv_norm(v_gated)) + v_gated
        else:
            y = v_gated
        return y.to(hidden_states.dtype)


class EngramSet(nn.Module):
    """Holds all Engram layers, tables, and pure-PyTorch GPU hash buffers."""
    def __init__(
        self,
        cfg: EngramSubConfig,
        hidden_size: int,
        compressed_vocab_size: int,
        compressed_pad_id: int,
        token_canonical_map: torch.Tensor,
    ):
        super().__init__()
        assert cfg.mode in ("learned", "frozen_random", "constant"), f"Invalid mode: {cfg.mode}"
        assert cfg.n_embed_per_ngram % cfg.n_head_per_ngram == 0
        self.cfg = cfg
        self.hidden_size = hidden_size
        self.embed_per_head = cfg.n_embed_per_ngram // cfg.n_head_per_ngram
        self.hash_mapping = NgramHashMapping(
            layer_ids=cfg.layer_ids,
            max_ngram_size=cfg.max_ngram_size,
            engram_vocab_per_ngram=cfg.engram_vocab_per_ngram,
            n_head_per_ngram=cfg.n_head_per_ngram,
            compressed_vocab_size=compressed_vocab_size,
            compressed_pad_id=compressed_pad_id,
            seed=cfg.hash_seed,
        )
        self.register_buffer("token_canonical_map", token_canonical_map.long(), persistent=False)
        self.compressed_pad_id = int(compressed_pad_id)

        self.tables = nn.ModuleDict()
        self.layers_module = nn.ModuleDict()
        for lid in cfg.layer_ids:
            list_of_N = self.hash_mapping.slots_per_layer(lid)
            self.tables[str(lid)] = MultiHeadEmbedding(
                list_of_N=list_of_N,
                D=self.embed_per_head,
                pad_table_to=cfg.pad_table_to,
            )
            self.layers_module[str(lid)] = EngramLayer(
                hidden_size=hidden_size,
                embed_per_head=self.embed_per_head,
                max_ngram_size=cfg.max_ngram_size,
                n_head_per_ngram=cfg.n_head_per_ngram,
                kernel_size=cfg.kernel_size,
                use_conv=cfg.use_conv,
            )
            # Register GPU int64 hash parameters as non-persistent buffers for pure-PyTorch hashing
            mult_t = torch.from_numpy(self.hash_mapping.layer_multipliers[lid].copy()).long()
            self.register_buffer(f"mult_{lid}", mult_t, persistent=False)
            for n_idx, primes in enumerate(self.hash_mapping.head_primes[lid]):
                self.register_buffer(f"primes_{lid}_{n_idx}", torch.tensor(primes, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def init_weights(self, seed: int = 42):
        device = next(self.parameters()).device
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + 100003)
        for lid in self.cfg.layer_ids:
            self.tables[str(lid)].init_table(
                mode=self.cfg.mode,
                std=self.cfg.table_init_std,
                generator=gen,
            )
            self.layers_module[str(lid)].init_weights(generator=gen)

    @torch.no_grad()
    def cast_tables(self, dtype: torch.dtype):
        for tbl in self.tables.values():
            tbl.embedding.to(dtype=dtype)

    @torch.no_grad()
    def table_checksums(self) -> Dict[str, str]:
        per_layer = {str(lid): self.tables[str(lid)].sha256() for lid in self.cfg.layer_ids}
        combined = hashlib.sha256("|".join(f"{k}:{v}" for k, v in sorted(per_layer.items())).encode()).hexdigest()
        per_layer["combined"] = combined
        return per_layer

    def hash_layer_torch(self, compressed_ids: torch.Tensor, layer_id: int) -> torch.Tensor:
        """
        Pure-PyTorch int64 multiplicative-XOR hashing on GPU/CPU.
        compressed_ids: [B, T] int64 -> returns [B, T, (max_ngram_size - 1) * n_head_per_ngram] int64.
        """
        B, T = compressed_ids.shape
        mults = getattr(self, f"mult_{layer_id}")  # [max_ngram_size]
        shifts = [compressed_ids]
        for k in range(1, self.cfg.max_ngram_size):
            if k >= T:
                shifted = torch.full_like(compressed_ids, self.compressed_pad_id)
            else:
                pad = torch.full((B, k), self.compressed_pad_id, dtype=compressed_ids.dtype, device=compressed_ids.device)
                shifted = torch.cat([pad, compressed_ids[:, :-k]], dim=1)
            shifts.append(shifted)

        chunks = []
        for n in range(2, self.cfg.max_ngram_size + 1):
            n_idx = n - 2
            mix = shifts[0] * mults[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, shifts[k] * mults[k])
            primes = getattr(self, f"primes_{layer_id}_{n_idx}")  # [n_head_per_ngram]
            # Broadcast remainder across all heads for this N-gram order
            head_hashes = torch.remainder(mix.unsqueeze(-1), primes.view(1, 1, -1))
            chunks.append(head_hashes)
        return torch.cat(chunks, dim=-1)

    def compress_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.token_canonical_map[input_ids]

    def forward_layer(
        self,
        hidden_states: torch.Tensor,
        compressed_ids: torch.Tensor,
        layer_idx: int,
    ) -> Optional[torch.Tensor]:
        if layer_idx not in self.cfg.layer_ids:
            return None
        h_idx = self.hash_layer_torch(compressed_ids, layer_idx)
        embeddings = self.tables[str(layer_idx)](h_idx)
        return self.layers_module[str(layer_idx)](hidden_states, embeddings)
