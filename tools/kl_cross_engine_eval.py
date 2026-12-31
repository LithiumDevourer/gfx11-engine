#!/usr/bin/env python3
"""Scientific Two-Regime Cross-Engine Quality Oracle for gfx11-engine v0.5.0.

Consumes:
  - gfx11-engine --kl-dump <path> raw [N, V] little-endian float32 logits + <path>.ids
    (default V = 248320, configurable via --vocab)
  - llama.cpp llama-perplexity --kl-divergence-base binary format ("_logits_" magic,
    uint16_t quantized log-probs with (scale, min_log_prob) per row, pruned at
    p_log_base > -16.0 matching tools/perplexity/perplexity.cpp:191-235 [MIT])

Zero external pip dependencies (Python 3 stdlib only, with an optional NumPy fast-path).
All reductions are accumulated in IEEE-754 FP64.

Clean-room MIT/Apache-2.0 implementation.
"""

from __future__ import annotations

import argparse
import array
import heapq
import json
import math
import os
import random
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False

DEFAULT_VOCAB = 248320
LLAMA_MAGIC = b"_logits_"
LLAMA_PRUNE_LOGP = -16.0

KV_ALIASES: Dict[str, str] = {
    "fp16": "fp16",
    "f16": "fp16",
    "half": "fp16",
    "i8": "i8",
    "int8": "i8",
    "q8": "i8",
    "q8_0": "i8",
    "nvfp4": "nvfp4",
    "fp4": "nvfp4",
    "q4_0": "nvfp4",
    "q4": "nvfp4",
}

VALID_CANONICAL_KV = ("fp16", "i8", "nvfp4")


def canonicalize_kv_mode(raw: str) -> str:
    key = raw.strip().lower()
    if key not in KV_ALIASES:
        valid = ", ".join(sorted(KV_ALIASES.keys()))
        raise ValueError(f"Unsupported KV mode '{raw}'. Expected one of: {valid}")
    return KV_ALIASES[key]


def quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile matching NumPy default 'linear' method."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def bootstrap_mean_ci95(
    vals: Sequence[float], iters: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    """Deterministic percentile bootstrap 95% CI for the mean."""
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(vals[0])
        return (v, v)
    if iters <= 0:
        m = math.fsum(vals) / n
        return (m, m)

    if _HAS_NUMPY:
        arr = np.asarray(vals, dtype=np.float64)
        rng = np.random.default_rng(seed)
        # Process in chunks to bound memory if n is huge
        means = np.empty(iters, dtype=np.float64)
        chunk = max(1, min(iters, 200))
        done = 0
        while done < iters:
            k = min(chunk, iters - done)
            idx = rng.integers(0, n, size=(k, n))
            means[done : done + k] = arr[idx].mean(axis=1)
            done += k
        means.sort()
        return (quantile_linear(means.tolist(), 0.025), quantile_linear(means.tolist(), 0.975))

    rng_py = random.Random(seed)
    means_py: List[float] = []
    inv_n = 1.0 / n
    for _ in range(iters):
        s = 0.0
        for _ in range(n):
            s += vals[rng_py.randrange(n)]
        means_py.append(s * inv_n)
    means_py.sort()
    return (quantile_linear(means_py, 0.025), quantile_linear(means_py, 0.975))


def summarize_series(
    vals: Sequence[float], bootstrap_iters: int = 1000, bootstrap_seed: int = 42
) -> Dict[str, float]:
    n = len(vals)
    if n == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "min": 0.0,
            "std": 0.0,
            "stderr": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
        }
    mean = math.fsum(vals) / n
    if n > 1:
        var = math.fsum((x - mean) ** 2 for x in vals) / (n - 1)
        std = math.sqrt(max(0.0, var))
        stderr = std / math.sqrt(n)
    else:
        std = 0.0
        stderr = 0.0
    svals = sorted(vals)
    ci_lo, ci_hi = bootstrap_mean_ci95(vals, iters=bootstrap_iters, seed=bootstrap_seed)
    return {
        "count": n,
        "mean": mean,
        "median": quantile_linear(svals, 0.50),
        "p95": quantile_linear(svals, 0.95),
        "p99": quantile_linear(svals, 0.99),
        "max": float(svals[-1]),
        "min": float(svals[0]),
        "std": std,
        "stderr": stderr,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
    }


def detect_dump_format(path: str, explicit: str = "auto") -> str:
    if explicit != "auto":
        if explicit not in ("raw-f32", "llama-base"):
            raise ValueError(f"Unknown format '{explicit}' (expected auto|raw-f32|llama-base)")
        return explicit
    with open(path, "rb") as f:
        head = f.read(8)
    if head == LLAMA_MAGIC:
        return "llama-base"
    return "raw-f32"


def load_ids_file(path: str) -> List[int]:
    ids: List[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            for part in s.split():
                ids.append(int(part))
    return ids


@dataclass
class LlamaBaseMeta:
    path: str
    n_ctx: int
    n_vocab: int
    n_chunk: int
    first: int
    n_eval_per_chunk: int
    nv_u16: int
    data_offset: int
    tokens: List[int]  # length n_chunk * n_ctx

    @property
    def total_rows(self) -> int:
        return self.n_chunk * self.n_eval_per_chunk

    def target_tokens(self) -> List[int]:
        """Exact target token IDs matching perplexity.cpp:1853 & :282 (tokens[i+1])."""
        targets: List[int] = []
        for c in range(self.n_chunk):
            base = c * self.n_ctx + self.first
            for j in range(self.n_eval_per_chunk):
                targets.append(self.tokens[base + j + 1])
        return targets

    def full_sequence_eval_indices(self) -> List[int]:
        """Row indices inside a full [n_chunk * n_ctx, V] raw dump matching llama-base rows."""
        indices: List[int] = []
        for c in range(self.n_chunk):
            base = c * self.n_ctx + self.first
            for j in range(self.n_eval_per_chunk):
                indices.append(base + j)
        return indices


def inspect_llama_base(path: str) -> LlamaBaseMeta:
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != LLAMA_MAGIC:
            raise ValueError(f"{path}: missing '_logits_' magic header")
        hdr = f.read(12)
        if len(hdr) != 12:
            raise ValueError(f"{path}: truncated llama-base header")
        n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", hdr)
        if n_ctx < 2 or n_vocab <= 0 or n_chunk <= 0:
            raise ValueError(
                f"{path}: invalid llama-base header (n_ctx={n_ctx}, n_vocab={n_vocab}, n_chunk={n_chunk})"
            )
        n_tok = n_chunk * n_ctx
        tok_bytes = f.read(n_tok * 4)
        if len(tok_bytes) != n_tok * 4:
            raise ValueError(f"{path}: truncated token array ({len(tok_bytes)} != {n_tok * 4})")
        tok_arr = array.array("i")
        tok_arr.frombytes(tok_bytes)
        if sys.byteorder != "little":
            tok_arr.byteswap()
        data_offset = f.tell()

    first = n_ctx // 2
    n_eval = n_ctx - 1 - first
    nv_u16 = 2 * ((n_vocab + 1) // 2) + 4
    expected_bytes = data_offset + n_chunk * n_eval * nv_u16 * 2
    if fsize < expected_bytes:
        raise ValueError(
            f"{path}: truncated llama-base payload ({fsize} bytes < expected {expected_bytes} bytes)"
        )
    return LlamaBaseMeta(
        path=path,
        n_ctx=n_ctx,
        n_vocab=n_vocab,
        n_chunk=n_chunk,
        first=first,
        n_eval_per_chunk=n_eval,
        nv_u16=nv_u16,
        data_offset=data_offset,
        tokens=list(tok_arr),
    )


def write_llama_base(
    path: str,
    logits_per_chunk: Sequence[Sequence[Sequence[float]]],
    tokens_per_chunk: Sequence[Sequence[int]],
    n_ctx: int,
    n_vocab: int,
) -> None:
    """Write a llama.cpp-compatible '_logits_' uint16_t log-prob file.

    Matches llama.cpp tools/perplexity/perplexity.cpp:79-107 and :466-526 (MIT).
    Each entry in logits_per_chunk must have length n_eval = n_ctx - 1 - (n_ctx // 2),
    and each entry in tokens_per_chunk must have length n_ctx.
    """
    n_chunk = len(logits_per_chunk)
    if len(tokens_per_chunk) != n_chunk:
        raise ValueError("logits_per_chunk and tokens_per_chunk length mismatch")
    first = n_ctx // 2
    n_eval = n_ctx - 1 - first
    nv_u16 = 2 * ((n_vocab + 1) // 2) + 4
    pad_u16 = nv_u16 - 4 - n_vocab  # 0 if even, 1 if odd

    with open(path, "wb") as f:
        f.write(LLAMA_MAGIC)
        f.write(struct.pack("<Iii", n_ctx, n_vocab, n_chunk))
        for c in range(n_chunk):
            toks = tokens_per_chunk[c]
            if len(toks) != n_ctx:
                raise ValueError(f"chunk {c}: expected {n_ctx} tokens, got {len(toks)}")
            arr_t = array.array("i", toks)
            if sys.byteorder != "little":
                arr_t.byteswap()
            f.write(arr_t.tobytes())

        for c in range(n_chunk):
            rows = logits_per_chunk[c]
            if len(rows) != n_eval:
                raise ValueError(f"chunk {c}: expected {n_eval} rows, got {len(rows)}")
            for row in rows:
                if len(row) != n_vocab:
                    raise ValueError(f"expected vocab {n_vocab}, got {len(row)}")
                max_l = max(row)
                min_l = max(min(row), max_l - 16.0)
                sum_exp = math.fsum(math.exp(float(v) - max_l) for v in row)
                lse = math.log(sum_exp)
                min_log_prob = float(min_l - max_l - lse)
                scale = float((max_l - min_l) / 65535.0)
                f.write(struct.pack("<ff", scale, min_log_prob))
                q_arr = array.array("H")
                if scale > 0.0:
                    inv_scale = 1.0 / scale
                    for v in row:
                        if v > min_l:
                            q = int(round((float(v) - min_l) * inv_scale))
                            if q < 0:
                                q = 0
                            elif q > 65535:
                                q = 65535
                            q_arr.append(q)
                        else:
                            q_arr.append(0)
                else:
                    q_arr.extend([0] * n_vocab)
                if pad_u16:
                    q_arr.append(0)
                if sys.byteorder != "little":
                    q_arr.byteswap()
                f.write(q_arr.tobytes())


def inspect_raw_f32(path: str, vocab: int) -> int:
    fsize = os.path.getsize(path)
    row_bytes = vocab * 4
    if row_bytes <= 0 or fsize % row_bytes != 0:
        raise ValueError(
            f"{path}: file size {fsize} bytes is not an exact multiple of vocab*4 ({row_bytes} bytes). "
            f"Pass the correct --vocab value."
        )
    return fsize // row_bytes


def iter_raw_f32_rows(
    path: str, vocab: int, row_indices: Sequence[int]
) -> Iterator[Any]:
    row_bytes = vocab * 4
    with open(path, "rb") as f:
        for idx in row_indices:
            f.seek(idx * row_bytes)
            buf = f.read(row_bytes)
            if len(buf) != row_bytes:
                raise EOFError(f"{path}: unexpected EOF at row {idx}")
            if _HAS_NUMPY:
                yield np.frombuffer(buf, dtype="<f4").astype(np.float64)
            else:
                arr = array.array("f")
                arr.frombytes(buf)
                if sys.byteorder != "little":
                    arr.byteswap()
                yield arr


def iter_llama_base_rows(
    meta: LlamaBaseMeta, row_indices: Sequence[int]
) -> Iterator[Any]:
    row_bytes = meta.nv_u16 * 2
    vocab = meta.n_vocab
    with open(meta.path, "rb") as f:
        for idx in row_indices:
            f.seek(meta.data_offset + idx * row_bytes)
            buf = f.read(row_bytes)
            if len(buf) != row_bytes:
                raise EOFError(f"{meta.path}: unexpected EOF at row {idx}")
            scale, min_log_prob = struct.unpack_from("<ff", buf, 0)
            if _HAS_NUMPY:
                q = np.frombuffer(buf, dtype="<u2", count=vocab, offset=8).astype(np.float64)
                yield q * float(scale) + float(min_log_prob)
            else:
                q_arr = array.array("H")
                q_arr.frombytes(buf[8 : 8 + vocab * 2])
                if sys.byteorder != "little":
                    q_arr.byteswap()
                s = float(scale)
                m = float(min_log_prob)
                yield [s * q + m for q in q_arr]


def _top5_indices_py(row: Sequence[float]) -> List[int]:
    k = min(5, len(row))
    # Tie-break: larger value first, smaller index first -> sort key (-val, idx)
    best = heapq.nsmallest(k, range(len(row)), key=lambda i: (-row[i], i))
    return best


def _top5_indices_np(row: Any) -> List[int]:
    n = int(row.shape[0])
    k = min(5, n)
    if n <= 64:
        order = sorted(range(n), key=lambda i: (-float(row[i]), i))
        return order[:k]
    # Select top-k candidates then resolve exact ties deterministically
    part = np.argpartition(row, n - k)[n - k :]
    kth_val = float(row[part].min())
    cands = np.flatnonzero(row >= kth_val).tolist()
    cands.sort(key=lambda i: (-float(row[i]), i))
    return cands[:k]


@dataclass
class RowMetrics:
    kl_fwd: float
    kl_rev: float
    sym_kld: float
    kl_fwd_pruned_m16: float
    top1_match: int
    top5_overlap: float
    max_abs_dlogit: float
    p99_abs_dlogit_row: float
    cosine_sim: float
    nll_ref: Optional[float]
    nll_test: Optional[float]
    nll_ref_raw_llama: Optional[float]


def compute_row_metrics_np(
    ref_vec: Any,
    test_vec: Any,
    ref_is_llama: bool,
    test_is_llama: bool,
    target_tok: Optional[int],
    collect_dlogits: Optional[List[Any]],
) -> RowMetrics:
    # ref_vec and test_vec are float64 1-D numpy arrays of shape (V,)
    v = int(ref_vec.shape[0])

    # Log-softmax for test
    m_test = float(test_vec.max())
    exp_test = np.exp(test_vec - m_test)
    lse_test = m_test + math.log(float(exp_test.sum()))
    lp_test = test_vec - lse_test
    p_test = np.exp(lp_test)

    # Log-softmax for ref
    if ref_is_llama:
        # Raw decoded log-probs matching llama.cpp perplexity.cpp:225-233
        raw_lp_ref = ref_vec
        mask = raw_lp_ref > LLAMA_PRUNE_LOGP
        if bool(mask.any()):
            p_base_m = np.exp(raw_lp_ref[mask])
            kl_fwd_pruned = float(np.sum(p_base_m * (raw_lp_ref[mask] - lp_test[mask])))
        else:
            kl_fwd_pruned = 0.0
        nll_ref_raw_llama = float(-raw_lp_ref[target_tok]) if target_tok is not None else None
        # Renormalize decoded log-probs for exact non-negative KL_fwd / KL_rev / sym_KLD
        m_ref = float(raw_lp_ref.max())
        exp_ref = np.exp(raw_lp_ref - m_ref)
        lse_ref = m_ref + math.log(float(exp_ref.sum()))
        lp_ref = raw_lp_ref - lse_ref
        p_ref = np.exp(lp_ref)
    else:
        m_ref = float(ref_vec.max())
        exp_ref = np.exp(ref_vec - m_ref)
        lse_ref = m_ref + math.log(float(exp_ref.sum()))
        lp_ref = ref_vec - lse_ref
        p_ref = np.exp(lp_ref)
        mask = lp_ref > LLAMA_PRUNE_LOGP
        if bool(mask.any()):
            kl_fwd_pruned = float(np.sum(p_ref[mask] * (lp_ref[mask] - lp_test[mask])))
        else:
            kl_fwd_pruned = 0.0
        nll_ref_raw_llama = None

    kl_fwd = float(np.sum(p_ref * (lp_ref - lp_test)))
    kl_rev = float(np.sum(p_test * (lp_test - lp_ref)))
    sym_kld = 0.5 * (kl_fwd + kl_rev)

    # Top-1 and Top-5 agreement (deterministic tie-break: first index)
    imax_ref = int(np.argmax(ref_vec))
    imax_test = int(np.argmax(test_vec))
    top1_match = 1 if imax_ref == imax_test else 0
    t5_ref = set(_top5_indices_np(ref_vec))
    t5_test = set(_top5_indices_np(test_vec))
    k5 = min(5, v)
    top5_overlap = (100.0 * len(t5_ref & t5_test) / k5) if k5 > 0 else 100.0

    # Logit (or decoded log-prob if llama-base) geometry
    cmp_ref = lp_ref if (ref_is_llama != test_is_llama) else ref_vec
    cmp_test = lp_test if (ref_is_llama != test_is_llama) else test_vec
    abs_diff = np.abs(cmp_ref - cmp_test)
    max_abs = float(abs_diff.max())
    p99_row = float(np.quantile(abs_diff, 0.99))
    if collect_dlogits is not None:
        collect_dlogits.append(abs_diff.astype(np.float32, copy=False))

    n_ref = float(np.linalg.norm(cmp_ref))
    n_test = float(np.linalg.norm(cmp_test))
    if n_ref == 0.0 and n_test == 0.0:
        cos_sim = 1.0
    elif n_ref == 0.0 or n_test == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = float(np.dot(cmp_ref, cmp_test) / (n_ref * n_test))

    nll_ref = float(-lp_ref[target_tok]) if target_tok is not None else None
    nll_test = float(-lp_test[target_tok]) if target_tok is not None else None

    return RowMetrics(
        kl_fwd=kl_fwd,
        kl_rev=kl_rev,
        sym_kld=sym_kld,
        kl_fwd_pruned_m16=kl_fwd_pruned,
        top1_match=top1_match,
        top5_overlap=top5_overlap,
        max_abs_dlogit=max_abs,
        p99_abs_dlogit_row=p99_row,
        cosine_sim=cos_sim,
        nll_ref=nll_ref,
        nll_test=nll_test,
        nll_ref_raw_llama=nll_ref_raw_llama,
    )


def compute_row_metrics_py(
    ref_vec: Sequence[float],
    test_vec: Sequence[float],
    ref_is_llama: bool,
    test_is_llama: bool,
    target_tok: Optional[int],
    collect_dlogits: Optional[List[float]],
) -> RowMetrics:
    v = len(ref_vec)
    # Find max and argmax
    m_ref = float(ref_vec[0])
    imax_ref = 0
    m_test = float(test_vec[0])
    imax_test = 0
    for i in range(1, v):
        rv = float(ref_vec[i])
        tv = float(test_vec[i])
        if rv > m_ref:
            m_ref = rv
            imax_ref = i
        if tv > m_test:
            m_test = tv
            imax_test = i

    exp_ref = [math.exp(float(ref_vec[i]) - m_ref) for i in range(v)]
    exp_test = [math.exp(float(test_vec[i]) - m_test) for i in range(v)]
    lse_ref = m_ref + math.log(math.fsum(exp_ref))
    lse_test = m_test + math.log(math.fsum(exp_test))

    lp_ref = [float(ref_vec[i]) - lse_ref for i in range(v)]
    lp_test = [float(test_vec[i]) - lse_test for i in range(v)]
    inv_se_ref = 1.0 / math.fsum(exp_ref)
    inv_se_test = 1.0 / math.fsum(exp_test)
    p_ref = [e * inv_se_ref for e in exp_ref]
    p_test = [e * inv_se_test for e in exp_test]

    if ref_is_llama:
        kl_fwd_pruned = math.fsum(
            math.exp(float(ref_vec[i])) * (float(ref_vec[i]) - lp_test[i])
            for i in range(v)
            if float(ref_vec[i]) > LLAMA_PRUNE_LOGP
        )
        nll_ref_raw_llama = float(-ref_vec[target_tok]) if target_tok is not None else None
    else:
        kl_fwd_pruned = math.fsum(
            p_ref[i] * (lp_ref[i] - lp_test[i])
            for i in range(v)
            if lp_ref[i] > LLAMA_PRUNE_LOGP
        )
        nll_ref_raw_llama = None

    kl_fwd = math.fsum(p_ref[i] * (lp_ref[i] - lp_test[i]) for i in range(v))
    kl_rev = math.fsum(p_test[i] * (lp_test[i] - lp_ref[i]) for i in range(v))
    sym_kld = 0.5 * (kl_fwd + kl_rev)

    top1_match = 1 if imax_ref == imax_test else 0
    t5_ref = set(_top5_indices_py(ref_vec))
    t5_test = set(_top5_indices_py(test_vec))
    k5 = min(5, v)
    top5_overlap = (100.0 * len(t5_ref & t5_test) / k5) if k5 > 0 else 100.0

    use_lp = ref_is_llama != test_is_llama
    c_ref = lp_ref if use_lp else ref_vec
    c_test = lp_test if use_lp else test_vec

    diffs = [abs(float(c_ref[i]) - float(c_test[i])) for i in range(v)]
    if collect_dlogits is not None:
        collect_dlogits.extend(diffs)
    max_abs = max(diffs)
    # Exact row p99 using nlargest when large, or sorted when small
    if v <= 4096:
        diffs_s = sorted(diffs)
        p99_row = quantile_linear(diffs_s, 0.99)
    else:
        pos = 0.99 * (v - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        need = v - lo
        top = heapq.nlargest(need, diffs)
        top.sort()  # ascending tail covering indices [lo .. v-1]
        frac = pos - lo
        p99_row = top[0] * (1.0 - frac) + top[hi - lo] * frac

    dot = math.fsum(float(c_ref[i]) * float(c_test[i]) for i in range(v))
    nr2 = math.fsum(float(c_ref[i]) * float(c_ref[i]) for i in range(v))
    nt2 = math.fsum(float(c_test[i]) * float(c_test[i]) for i in range(v))
    if nr2 == 0.0 and nt2 == 0.0:
        cos_sim = 1.0
    elif nr2 == 0.0 or nt2 == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = dot / (math.sqrt(nr2) * math.sqrt(nt2))

    nll_ref = float(-lp_ref[target_tok]) if target_tok is not None else None
    nll_test = float(-lp_test[target_tok]) if target_tok is not None else None

    return RowMetrics(
        kl_fwd=kl_fwd,
        kl_rev=kl_rev,
        sym_kld=sym_kld,
        kl_fwd_pruned_m16=kl_fwd_pruned,
        top1_match=top1_match,
        top5_overlap=top5_overlap,
        max_abs_dlogit=max_abs,
        p99_abs_dlogit_row=p99_row,
        cosine_sim=cos_sim,
        nll_ref=nll_ref,
        nll_test=nll_test,
        nll_ref_raw_llama=nll_ref_raw_llama,
    )


@dataclass
class EvalConfig:
    ref_path: str
    test_path: str
    regime: int
    kv_ref: str
    kv_test: str
    allow_kv_mismatch: bool = False
    vocab: int = DEFAULT_VOCAB
    ref_format: str = "auto"
    test_format: str = "auto"
    ids_path: Optional[str] = None
    ids_aligned: bool = False
    max_tokens: Optional[int] = None
    offset: int = 0
    noise_floor: Optional[float] = None
    noise_floor_std: float = 0.0
    noise_floor_ref: Optional[Tuple[str, str]] = None
    regime1_gate: float = 1.0e-3
    bootstrap_iters: int = 1000
    bootstrap_seed: int = 42


def _resolve_target_tokens(
    n_rows: int,
    vocab: int,
    ref_meta: Optional[LlamaBaseMeta],
    test_meta: Optional[LlamaBaseMeta],
    ref_path: str,
    test_path: str,
    ids_path: Optional[str],
    ids_aligned: bool,
    offset: int,
) -> Tuple[List[Optional[int]], Optional[str]]:
    if ref_meta is not None:
        t = ref_meta.target_tokens()[offset : offset + n_rows]
        return ([int(x) if 0 <= x < vocab else None for x in t], f"{ref_meta.path} (header tokens)")
    if test_meta is not None:
        t = test_meta.target_tokens()[offset : offset + n_rows]
        return ([int(x) if 0 <= x < vocab else None for x in t], f"{test_meta.path} (header tokens)")

    candidate_paths: List[str] = []
    if ids_path:
        candidate_paths.append(ids_path)
    else:
        for p in (ref_path + ".ids", test_path + ".ids"):
            if os.path.isfile(p):
                candidate_paths.append(p)
                break

    if not candidate_paths:
        return ([None] * n_rows, None)

    chosen = candidate_paths[0]
    ids = load_ids_file(chosen)
    targets: List[Optional[int]] = []
    if ids_aligned:
        for i in range(n_rows):
            idx = offset + i
            if 0 <= idx < len(ids) and 0 <= ids[idx] < vocab:
                targets.append(ids[idx])
            else:
                targets.append(None)
    else:
        # Standard causal LM shift matching test_tp2_fast.hip:12796-12810 and perplexity.cpp:282:
        # row `ti` is logits after feeding ids[ti], predicting ids[ti + 1].
        for i in range(n_rows):
            idx = offset + i + 1
            if 0 <= idx < len(ids) and 0 <= ids[idx] < vocab:
                targets.append(ids[idx])
            else:
                targets.append(None)
    return (targets, chosen)


def _evaluate_pair(
    ref_path: str,
    test_path: str,
    vocab: int,
    ref_format: str,
    test_format: str,
    ids_path: Optional[str],
    ids_aligned: bool,
    max_tokens: Optional[int],
    offset: int,
    bootstrap_iters: int,
    bootstrap_seed: int,
) -> Dict[str, Any]:
    fmt_ref = detect_dump_format(ref_path, ref_format)
    fmt_test = detect_dump_format(test_path, test_format)

    ref_meta = inspect_llama_base(ref_path) if fmt_ref == "llama-base" else None
    test_meta = inspect_llama_base(test_path) if fmt_test == "llama-base" else None

    if ref_meta is not None and test_meta is not None:
        if ref_meta.n_vocab != test_meta.n_vocab:
            raise ValueError(
                f"Vocab mismatch between llama-base files: {ref_meta.n_vocab} vs {test_meta.n_vocab}"
            )
        eff_vocab = ref_meta.n_vocab
    elif ref_meta is not None:
        eff_vocab = ref_meta.n_vocab
    elif test_meta is not None:
        eff_vocab = test_meta.n_vocab
    else:
        eff_vocab = vocab

    n_ref = ref_meta.total_rows if ref_meta is not None else inspect_raw_f32(ref_path, eff_vocab)
    n_test = test_meta.total_rows if test_meta is not None else inspect_raw_f32(test_path, eff_vocab)

    # Alignment indices
    if ref_meta is not None and test_meta is None and n_test == ref_meta.n_chunk * ref_meta.n_ctx:
        ref_indices = list(range(n_ref))
        test_indices = ref_meta.full_sequence_eval_indices()
    elif test_meta is not None and ref_meta is None and n_ref == test_meta.n_chunk * test_meta.n_ctx:
        ref_indices = test_meta.full_sequence_eval_indices()
        test_indices = list(range(n_test))
    else:
        if n_ref != n_test and max_tokens is None:
            raise ValueError(
                f"Row count mismatch: ref has {n_ref} rows ({fmt_ref}), test has {n_test} rows ({fmt_test}). "
                f"Pass --max-tokens to evaluate a prefix."
            )
        n_common = min(n_ref, n_test)
        ref_indices = list(range(n_common))
        test_indices = list(range(n_common))

    if offset < 0 or offset >= len(ref_indices):
        raise ValueError(f"--offset {offset} out of range for {len(ref_indices)} aligned rows")
    ref_indices = ref_indices[offset:]
    test_indices = test_indices[offset:]
    if max_tokens is not None:
        if max_tokens <= 0:
            raise ValueError("--max-tokens must be positive")
        ref_indices = ref_indices[:max_tokens]
        test_indices = test_indices[:max_tokens]

    n_rows = len(ref_indices)
    if n_rows == 0:
        raise ValueError("No rows available to evaluate")

    targets, ids_src = _resolve_target_tokens(
        n_rows=n_rows,
        vocab=eff_vocab,
        ref_meta=ref_meta,
        test_meta=test_meta,
        ref_path=ref_path,
        test_path=test_path,
        ids_path=ids_path,
        ids_aligned=ids_aligned,
        offset=offset,
    )

    ref_iter = (
        iter_llama_base_rows(ref_meta, ref_indices)
        if ref_meta is not None
        else iter_raw_f32_rows(ref_path, eff_vocab, ref_indices)
    )
    test_iter = (
        iter_llama_base_rows(test_meta, test_indices)
        if test_meta is not None
        else iter_raw_f32_rows(test_path, eff_vocab, test_indices)
    )

    kl_fwd_list: List[float] = []
    kl_rev_list: List[float] = []
    sym_kld_list: List[float] = []
    kl_pruned_list: List[float] = []
    top1_hits = 0
    top5_list: List[float] = []
    row_max_dlogit: List[float] = []
    row_p99_dlogit: List[float] = []
    cos_list: List[float] = []
    nll_ref_list: List[float] = []
    nll_test_list: List[float] = []
    dnll_list: List[float] = []
    nll_ref_llama_list: List[float] = []

    exact_global_p99 = (n_rows * eff_vocab) <= 4_000_000
    dlogit_buf_np: Optional[List[Any]] = [] if (_HAS_NUMPY and exact_global_p99) else None
    dlogit_buf_py: Optional[List[float]] = [] if ((not _HAS_NUMPY) and exact_global_p99) else None

    ref_is_llama = fmt_ref == "llama-base"
    test_is_llama = fmt_test == "llama-base"

    for row_i, (rvec, tvec) in enumerate(zip(ref_iter, test_iter)):
        tgt = targets[row_i]
        if _HAS_NUMPY:
            rm = compute_row_metrics_np(
                rvec, tvec, ref_is_llama, test_is_llama, tgt, dlogit_buf_np
            )
        else:
            rm = compute_row_metrics_py(
                rvec, tvec, ref_is_llama, test_is_llama, tgt, dlogit_buf_py
            )
        kl_fwd_list.append(rm.kl_fwd)
        kl_rev_list.append(rm.kl_rev)
        sym_kld_list.append(rm.sym_kld)
        kl_pruned_list.append(rm.kl_fwd_pruned_m16)
        top1_hits += rm.top1_match
        top5_list.append(rm.top5_overlap)
        row_max_dlogit.append(rm.max_abs_dlogit)
        row_p99_dlogit.append(rm.p99_abs_dlogit_row)
        cos_list.append(rm.cosine_sim)
        if rm.nll_ref is not None and rm.nll_test is not None:
            nll_ref_list.append(rm.nll_ref)
            nll_test_list.append(rm.nll_test)
            dnll_list.append(rm.nll_test - rm.nll_ref)
        if rm.nll_ref_raw_llama is not None:
            nll_ref_llama_list.append(rm.nll_ref_raw_llama)

    max_abs_dlogit = max(row_max_dlogit)
    if exact_global_p99:
        if _HAS_NUMPY and dlogit_buf_np is not None:
            all_d = np.concatenate(dlogit_buf_np).astype(np.float64, copy=False)
            p99_abs_dlogit = float(np.quantile(all_d, 0.99))
        elif dlogit_buf_py is not None:
            dlogit_buf_py.sort()
            p99_abs_dlogit = quantile_linear(dlogit_buf_py, 0.99)
        else:
            p99_abs_dlogit = quantile_linear(sorted(row_p99_dlogit), 0.99)
        p99_method = "exact_elementwise"
    else:
        # Streaming fallback for >4M elements: mean of exact per-row p99 + p99 of per-row max
        p99_abs_dlogit = math.fsum(row_p99_dlogit) / len(row_p99_dlogit)
        p99_method = "mean_per_row_p99"

    top1_pct = 100.0 * top1_hits / n_rows
    top5_pct = math.fsum(top5_list) / n_rows
    cos_mean = math.fsum(cos_list) / n_rows
    cos_min = min(cos_list)

    nll_section: Dict[str, Any] = {"available": False, "ids_source": ids_src}
    if nll_ref_list:
        n_nll = len(nll_ref_list)
        nll_ref_mean = math.fsum(nll_ref_list) / n_nll
        nll_test_mean = math.fsum(nll_test_list) / n_nll
        delta_nll = nll_test_mean - nll_ref_mean
        dnll_stats = summarize_series(
            dnll_list, bootstrap_iters=bootstrap_iters, bootstrap_seed=bootstrap_seed + 7
        )
        nll_section = {
            "available": True,
            "ids_source": ids_src,
            "count": n_nll,
            "nll_ref": nll_ref_mean,
            "nll_test": nll_test_mean,
            "delta_nll": delta_nll,
            "abs_delta_nll": abs(delta_nll),
            "mean_abs_delta_nll": math.fsum(abs(x) for x in dnll_list) / n_nll,
            "delta_nll_stderr": dnll_stats["stderr"],
            "delta_nll_ci95_lo": dnll_stats["ci95_lo"],
            "delta_nll_ci95_hi": dnll_stats["ci95_hi"],
            "ppl_ref": math.exp(nll_ref_mean) if nll_ref_mean < 700.0 else float("inf"),
            "ppl_test": math.exp(nll_test_mean) if nll_test_mean < 700.0 else float("inf"),
            "ppl_ratio": math.exp(delta_nll) if delta_nll < 700.0 else float("inf"),
        }
        if nll_ref_llama_list:
            nll_raw_mean = math.fsum(nll_ref_llama_list) / len(nll_ref_llama_list)
            nll_section["nll_ref_llama_unnormalized"] = nll_raw_mean
            nll_section["delta_nll_llama_unnormalized"] = nll_test_mean - nll_raw_mean

    return {
        "ref_path": ref_path,
        "test_path": test_path,
        "ref_format": fmt_ref,
        "test_format": fmt_test,
        "vocab": eff_vocab,
        "n_rows": n_rows,
        "backend": "numpy-fp64" if _HAS_NUMPY else "stdlib-fp64",
        "kl_fwd": summarize_series(
            kl_fwd_list, bootstrap_iters=bootstrap_iters, bootstrap_seed=bootstrap_seed
        ),
        "kl_rev": summarize_series(
            kl_rev_list, bootstrap_iters=bootstrap_iters, bootstrap_seed=bootstrap_seed + 1
        ),
        "sym_kld": summarize_series(
            sym_kld_list, bootstrap_iters=bootstrap_iters, bootstrap_seed=bootstrap_seed + 2
        ),
        "kl_fwd_pruned_m16": summarize_series(
            kl_pruned_list, bootstrap_iters=bootstrap_iters, bootstrap_seed=bootstrap_seed + 3
        ),
        "agreement": {
            "top1_pct": top1_pct,
            "top1_hits": top1_hits,
            "top5_overlap_pct": top5_pct,
        },
        "logit_geometry": {
            "domain": "log_prob" if (ref_is_llama != test_is_llama) else ("log_prob" if ref_is_llama else "raw_logit"),
            "max_abs_dlogit": max_abs_dlogit,
            "p99_abs_dlogit": p99_abs_dlogit,
            "p99_method": p99_method,
            "p99_row_max_abs_dlogit": quantile_linear(sorted(row_max_dlogit), 0.99),
            "cosine_similarity_mean": cos_mean,
            "cosine_similarity_min": cos_min,
        },
        "nll": nll_section,
    }


def evaluate(cfg: EvalConfig) -> Dict[str, Any]:
    kv_ref_canon = canonicalize_kv_mode(cfg.kv_ref)
    kv_test_canon = canonicalize_kv_mode(cfg.kv_test)
    kv_matched = kv_ref_canon == kv_test_canon

    if not kv_matched and not cfg.allow_kv_mismatch:
        raise PermissionError(
            f"REFUSED: Mismatched KV cache modes (--kv-ref {cfg.kv_ref} -> {kv_ref_canon} vs "
            f"--kv-test {cfg.kv_test} -> {kv_test_canon}). Comparing mismatched KV precisions "
            f"conflates KV quantization with engine/weight error. Match KV modes or pass "
            f"--allow-kv-mismatch explicitly for a labeled ablation."
        )

    warnings: List[str] = []
    if not kv_matched:
        warnings.append(
            f"ABLATION OVERRIDE (--allow-kv-mismatch): comparing {kv_ref_canon} vs {kv_test_canon}. "
            f"Do NOT cite as an apples-to-apples engine parity measurement."
        )
    if cfg.regime == 2:
        warnings.append(
            "REGIME 2 (Cross-Engine External Reference): Do NOT divide Regime-2 cross-engine KLD by "
            "Regime-1 intra-engine KLD. Deep 40L/48L sparse MoEs exhibit an irreducible pure-FP32 FMA "
            "reassociation tie-flip floor (~0.0045 +/- 0.0006 KLD, ~98.9% top-1). Use KLD_excess and "
            "abs(delta_NLL) to judge true engine/quantization fidelity."
        )
        if cfg.noise_floor is None and cfg.noise_floor_ref is None:
            warnings.append(
                "Regime 2 invoked without --noise-floor or --noise-floor-ref: KLD_excess is not "
                "subtracted (reported as null). Supply a pure-FP32 baseline pair for excess KLD."
            )

    core = _evaluate_pair(
        ref_path=cfg.ref_path,
        test_path=cfg.test_path,
        vocab=cfg.vocab,
        ref_format=cfg.ref_format,
        test_format=cfg.test_format,
        ids_path=cfg.ids_path,
        ids_aligned=cfg.ids_aligned,
        max_tokens=cfg.max_tokens,
        offset=cfg.offset,
        bootstrap_iters=cfg.bootstrap_iters,
        bootstrap_seed=cfg.bootstrap_seed,
    )

    noise_floor_info: Dict[str, Any] = {"provided": False}
    if cfg.noise_floor_ref is not None:
        nf_a, nf_b = cfg.noise_floor_ref
        nf_res = _evaluate_pair(
            ref_path=nf_a,
            test_path=nf_b,
            vocab=cfg.vocab,
            ref_format="auto",
            test_format="auto",
            ids_path=None,
            ids_aligned=False,
            max_tokens=cfg.max_tokens,
            offset=cfg.offset,
            bootstrap_iters=cfg.bootstrap_iters,
            bootstrap_seed=cfg.bootstrap_seed + 100,
        )
        nf_fwd = nf_res["kl_fwd"]["mean"]
        nf_fwd_se = nf_res["kl_fwd"]["stderr"]
        nf_sym = nf_res["sym_kld"]["mean"]
        nf_sym_se = nf_res["sym_kld"]["stderr"]
        ex_fwd_raw = core["kl_fwd"]["mean"] - nf_fwd
        ex_sym_raw = core["sym_kld"]["mean"] - nf_sym
        ex_fwd = max(0.0, ex_fwd_raw)
        ex_sym = max(0.0, ex_sym_raw)
        ex_fwd_std = math.hypot(core["kl_fwd"]["stderr"], nf_fwd_se)
        ex_sym_std = math.hypot(core["sym_kld"]["stderr"], nf_sym_se)
        noise_floor_info = {
            "provided": True,
            "source": "empirical_pair",
            "ref_a": nf_a,
            "ref_b": nf_b,
            "kl_fwd_floor": nf_fwd,
            "kl_fwd_floor_std": nf_fwd_se,
            "sym_kld_floor": nf_sym,
            "sym_kld_floor_std": nf_sym_se,
            "kld_excess_fwd": ex_fwd,
            "kld_excess_fwd_raw": ex_fwd_raw,
            "kld_excess_fwd_std": ex_fwd_std,
            "kld_excess_fwd_ci95": [
                max(0.0, ex_fwd_raw - 1.96 * ex_fwd_std),
                max(0.0, ex_fwd_raw + 1.96 * ex_fwd_std),
            ],
            "kld_excess_sym": ex_sym,
            "kld_excess_sym_raw": ex_sym_raw,
            "kld_excess_sym_std": ex_sym_std,
            "kld_excess_sym_ci95": [
                max(0.0, ex_sym_raw - 1.96 * ex_sym_std),
                max(0.0, ex_sym_raw + 1.96 * ex_sym_std),
            ],
        }
    elif cfg.noise_floor is not None:
        nf = float(cfg.noise_floor)
        nf_std = max(0.0, float(cfg.noise_floor_std))
        ex_fwd_raw = core["kl_fwd"]["mean"] - nf
        ex_sym_raw = core["sym_kld"]["mean"] - nf
        ex_fwd = max(0.0, ex_fwd_raw)
        ex_sym = max(0.0, ex_sym_raw)
        ex_fwd_std = math.hypot(core["kl_fwd"]["stderr"], nf_std)
        ex_sym_std = math.hypot(core["sym_kld"]["stderr"], nf_std)
        noise_floor_info = {
            "provided": True,
            "source": "scalar_argument",
            "kl_fwd_floor": nf,
            "kl_fwd_floor_std": nf_std,
            "sym_kld_floor": nf,
            "sym_kld_floor_std": nf_std,
            "kld_excess_fwd": ex_fwd,
            "kld_excess_fwd_raw": ex_fwd_raw,
            "kld_excess_fwd_std": ex_fwd_std,
            "kld_excess_fwd_ci95": [
                max(0.0, ex_fwd_raw - 1.96 * ex_fwd_std),
                max(0.0, ex_fwd_raw + 1.96 * ex_fwd_std),
            ],
            "kld_excess_sym": ex_sym,
            "kld_excess_sym_raw": ex_sym_raw,
            "kld_excess_sym_std": ex_sym_std,
            "kld_excess_sym_ci95": [
                max(0.0, ex_sym_raw - 1.96 * ex_sym_std),
                max(0.0, ex_sym_raw + 1.96 * ex_sym_std),
            ],
        }

    gate_info: Dict[str, Any] = {}
    if cfg.regime == 1:
        passed = core["sym_kld"]["mean"] <= cfg.regime1_gate
        gate_info = {
            "regime": 1,
            "name": "Regime-1 Intra-Engine sym_KLD Gate",
            "threshold_sym_kld": cfg.regime1_gate,
            "observed_sym_kld": core["sym_kld"]["mean"],
            "pass": passed,
        }
    else:
        gate_info = {
            "regime": 2,
            "name": "Regime-2 Cross-Engine Reference Diagnostic",
            "regime_ratio_forbidden": True,
            "noise_floor_calibrated": noise_floor_info["provided"],
        }

    return {
        "schema_version": "gfx11-kl-eval-v1",
        "regime": cfg.regime,
        "kv_guardrail": {
            "kv_ref_raw": cfg.kv_ref,
            "kv_test_raw": cfg.kv_test,
            "kv_ref": kv_ref_canon,
            "kv_test": kv_test_canon,
            "kv_matched": kv_matched,
            "ablation_override": (not kv_matched) and cfg.allow_kv_mismatch,
        },
        "warnings": warnings,
        "gate": gate_info,
        "noise_floor": noise_floor_info,
        **core,
    }


def format_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    reg = report["regime"]
    kv = report["kv_guardrail"]
    lines.append(
        f"### `kl_cross_engine_eval` — Regime {reg} "
        f"(`kv_ref={kv['kv_ref']}`, `kv_test={kv['kv_test']}`, `N={report['n_rows']}`, `V={report['vocab']}`)"
    )
    lines.append("")
    for w in report.get("warnings", []):
        lines.append(f"> **WARNING:** {w}")
        lines.append("")

    lines.append("| Metric | Mean | Median | p95 | p99 | Bootstrap 95% CI |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for label, key in (
        ("Forward `KLD(P_ref || P_test)`", "kl_fwd"),
        ("Reverse `KLD(P_test || P_ref)`", "kl_rev"),
        ("Symmetric `sym_KLD`", "sym_kld"),
        ("`llama.cpp` Pruned Fwd KLD (`lp > -16`)", "kl_fwd_pruned_m16"),
    ):
        s = report[key]
        lines.append(
            f"| {label} | `{s['mean']:.6e}` | `{s['median']:.6e}` | `{s['p95']:.6e}` | "
            f"`{s['p99']:.6e}` | `[{s['ci95_lo']:.6e}, {s['ci95_hi']:.6e}]` |"
        )
    lines.append("")

    ag = report["agreement"]
    geo = report["logit_geometry"]
    lines.append("| Agreement & Logit Geometry | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Top-1 Argmax Agreement | `{ag['top1_pct']:.3f}%` ({ag['top1_hits']}/{report['n_rows']}) |")
    lines.append(f"| Top-5 Set Overlap | `{ag['top5_overlap_pct']:.3f}%` |")
    lines.append(f"| Max `|Δlogit|` ({geo['domain']}) | `{geo['max_abs_dlogit']:.6e}` |")
    lines.append(f"| p99 `|Δlogit|` ({geo['p99_method']}) | `{geo['p99_abs_dlogit']:.6e}` |")
    lines.append(f"| Cosine Similarity (mean / min) | `{geo['cosine_similarity_mean']:.8f}` / `{geo['cosine_similarity_min']:.8f}` |")

    nll = report["nll"]
    if nll.get("available"):
        lines.append(f"| Teacher-Forced `NLL_ref` / `NLL_test` (`n={nll['count']}`) | `{nll['nll_ref']:.6f}` / `{nll['nll_test']:.6f}` |")
        lines.append(
            f"| `ΔNLL = NLL_test - NLL_ref` (`±SE`) | `{nll['delta_nll']:+.6e}` (`±{nll['delta_nll_stderr']:.6e}`) |"
        )
        lines.append(f"| `abs(ΔNLL)` / `PPL_ratio = exp(ΔNLL)` | `{nll['abs_delta_nll']:.6e}` / `{nll['ppl_ratio']:.6f}` |")

    nf = report["noise_floor"]
    if nf.get("provided"):
        lines.append(
            f"| Noise Floor (`kl_fwd` / `sym_kld`) | `{nf['kl_fwd_floor']:.6e}` / `{nf['sym_kld_floor']:.6e}` |"
        )
        lines.append(
            f"| `KLD_excess (fwd)` (`±σ`) | `{nf['kld_excess_fwd']:.6e}` (`±{nf['kld_excess_fwd_std']:.6e}`) |"
        )
        lines.append(
            f"| `KLD_excess (sym)` (`±σ`) | `{nf['kld_excess_sym']:.6e}` (`±{nf['kld_excess_sym_std']:.6e}`) |"
        )

    gate = report["gate"]
    if reg == 1:
        status = "PASS" if gate["pass"] else "FAIL"
        lines.append(
            f"| Regime-1 Gate (`sym_KLD <= {gate['threshold_sym_kld']:.1e}`) | **{status}** |"
        )
    return "\n".join(lines)


def _write_raw_f32(path: str, rows: Sequence[Sequence[float]]) -> None:
    with open(path, "wb") as f:
        for row in rows:
            arr = array.array("f", row)
            if sys.byteorder != "little":
                arr.byteswap()
            f.write(arr.tobytes())


def _write_ids(path: str, ids: Sequence[int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for tok in ids:
            f.write(f"{int(tok)}\n")


def run_self_test() -> int:
    print(f"[kl_cross_engine_eval --self-test] backend={'numpy' if _HAS_NUMPY else 'stdlib-pure-python'}")
    with tempfile.TemporaryDirectory(prefix="kl_eval_selftest_") as td:
        # Test 1: Identical logits -> 0.0 KL, 100% top1/top5, 0.0 delta_NLL
        rng = random.Random(12345)
        n_rows, vocab = 16, 64
        rows_a = [[rng.uniform(-4.0, 4.0) for _ in range(vocab)] for _ in range(n_rows)]
        ids_a = [rng.randrange(vocab) for _ in range(n_rows)]
        p_a = os.path.join(td, "a.bin")
        p_b = os.path.join(td, "b.bin")
        _write_raw_f32(p_a, rows_a)
        _write_ids(p_a + ".ids", ids_a)
        _write_raw_f32(p_b, rows_a)

        rep1 = evaluate(
            EvalConfig(
                ref_path=p_a,
                test_path=p_b,
                regime=1,
                kv_ref="fp16",
                kv_test="f16",
                vocab=vocab,
                bootstrap_iters=200,
            )
        )
        assert rep1["kl_fwd"]["mean"] == 0.0, rep1["kl_fwd"]
        assert rep1["kl_rev"]["mean"] == 0.0, rep1["kl_rev"]
        assert rep1["sym_kld"]["mean"] == 0.0, rep1["sym_kld"]
        assert rep1["agreement"]["top1_pct"] == 100.0
        assert rep1["agreement"]["top5_overlap_pct"] == 100.0
        assert rep1["logit_geometry"]["max_abs_dlogit"] == 0.0
        assert abs(rep1["logit_geometry"]["cosine_similarity_mean"] - 1.0) < 1e-12
        assert rep1["nll"]["available"] and rep1["nll"]["count"] == n_rows - 1
        assert abs(rep1["nll"]["delta_nll"]) == 0.0
        assert abs(rep1["nll"]["ppl_ratio"] - 1.0) < 1e-15
        assert rep1["gate"]["pass"] is True
        print("  PASS 1/7: identical logits -> 0.0 KL, 100% agreement, 0.0 dNLL")

        # Test 2: Constant per-row translation invariance (logits + c_t) -> 0.0 KL & 0.0 dNLL
        # Use exact float32-representable integer shifts so float32 round-trip introduces 0 error
        rows_shift = [[float(int(v * 4) / 4.0) for v in row] for row in rows_a]
        rows_shifted = [[v + float((i - 8) * 3.0) for v in row] for i, row in enumerate(rows_shift)]
        p_s0 = os.path.join(td, "s0.bin")
        p_s1 = os.path.join(td, "s1.bin")
        _write_raw_f32(p_s0, rows_shift)
        _write_ids(p_s0 + ".ids", ids_a)
        _write_raw_f32(p_s1, rows_shifted)
        rep2 = evaluate(
            EvalConfig(
                ref_path=p_s0,
                test_path=p_s1,
                regime=1,
                kv_ref="int8",
                kv_test="q8_0",
                vocab=vocab,
                bootstrap_iters=100,
            )
        )
        assert abs(rep2["kl_fwd"]["mean"]) < 1e-14, rep2["kl_fwd"]["mean"]
        assert abs(rep2["kl_rev"]["mean"]) < 1e-14, rep2["kl_rev"]["mean"]
        assert abs(rep2["sym_kld"]["mean"]) < 1e-14, rep2["sym_kld"]["mean"]
        assert abs(rep2["nll"]["delta_nll"]) < 1e-14, rep2["nll"]["delta_nll"]
        print("  PASS 2/7: constant translation invariance -> KL & dNLL < 1e-14")

        # Test 3: Analytic 2-state Bernoulli closed-form KL (< 1e-12)
        # Use exact binary float32 logits so binary serialization preserves exact bit patterns!
        l_ref = [0.0, -1.5]
        l_test = [0.25, -1.0]
        p_ber_r = os.path.join(td, "ber_r.bin")
        p_ber_t = os.path.join(td, "ber_t.bin")
        _write_raw_f32(p_ber_r, [l_ref, l_ref])
        _write_raw_f32(p_ber_t, [l_test, l_test])
        _write_ids(p_ber_r + ".ids", [0, 1])  # row 0 predicts target=1

        def _bern_probs(lg: Sequence[float]) -> Tuple[float, float]:
            m = max(lg)
            e0, e1 = math.exp(lg[0] - m), math.exp(lg[1] - m)
            s = e0 + e1
            return (e0 / s, e1 / s)

        p0, p1 = _bern_probs(l_ref)
        q0, q1 = _bern_probs(l_test)
        exp_kl_fwd = p0 * math.log(p0 / q0) + p1 * math.log(p1 / q1)
        exp_kl_rev = q0 * math.log(q0 / p0) + q1 * math.log(q1 / p1)
        exp_sym = 0.5 * (exp_kl_fwd + exp_kl_rev)
        exp_nll_ref = -math.log(p1)
        exp_nll_test = -math.log(q1)
        exp_dnll = exp_nll_test - exp_nll_ref

        rep3 = evaluate(
            EvalConfig(
                ref_path=p_ber_r,
                test_path=p_ber_t,
                regime=1,
                kv_ref="fp16",
                kv_test="fp16",
                vocab=2,
                bootstrap_iters=50,
            )
        )
        assert abs(rep3["kl_fwd"]["mean"] - exp_kl_fwd) < 1e-12
        assert abs(rep3["kl_rev"]["mean"] - exp_kl_rev) < 1e-12
        assert abs(rep3["sym_kld"]["mean"] - exp_sym) < 1e-12
        assert abs(rep3["nll"]["nll_ref"] - exp_nll_ref) < 1e-12
        assert abs(rep3["nll"]["nll_test"] - exp_nll_test) < 1e-12
        assert abs(rep3["nll"]["delta_nll"] - exp_dnll) < 1e-12
        assert abs(rep3["nll"]["ppl_ratio"] - math.exp(exp_dnll)) < 1e-12
        print("  PASS 3/7: analytic 2-state Bernoulli KL & NLL match < 1e-12")

        # Test 4: dNLL invariance under symmetric benign MoE router tie-flips
        # Row 0: ref=[1.25, 0.75, -2, -2], test=[0.75, 1.25, -2, -2], target=0 -> dNLL = +0.5
        # Row 1: ref=[0.75, 1.25, -2, -2], test=[1.25, 0.75, -2, -2], target=0 -> dNLL = -0.5
        # Both rows share the exact same logsumexp, so KLD > 0.05 while mean delta_NLL == 0.0!
        r_a = [1.25, 0.75, -2.0, -2.0]
        r_b = [0.75, 1.25, -2.0, -2.0]
        p_tf_r = os.path.join(td, "tf_r.bin")
        p_tf_t = os.path.join(td, "tf_t.bin")
        _write_raw_f32(p_tf_r, [r_a, r_b, r_a])
        _write_raw_f32(p_tf_t, [r_b, r_a, r_b])
        _write_ids(p_tf_r + ".ids", [3, 0, 0])  # causal shift: row 0 -> 0, row 1 -> 0
        rep4b = evaluate(
            EvalConfig(
                ref_path=p_tf_r,
                test_path=p_tf_t,
                regime=2,
                kv_ref="fp16",
                kv_test="fp16",
                vocab=4,
                noise_floor=0.0045,
                noise_floor_std=0.0006,
                bootstrap_iters=100,
            )
        )
        assert rep4b["kl_fwd"]["mean"] > 0.05, rep4b["kl_fwd"]["mean"]
        assert abs(rep4b["nll"]["delta_nll"]) < 1e-14, rep4b["nll"]["delta_nll"]
        assert abs(rep4b["nll"]["ppl_ratio"] - 1.0) < 1e-14
        print("  PASS 4/7: dNLL exact invariance under symmetric router tie-flips")

        # Test 5: KLD_excess subtraction (both positive excess & zero-clamped + two-file --noise-floor-ref)
        exp_ex = max(0.0, rep4b["kl_fwd"]["mean"] - 0.0045)
        assert abs(rep4b["noise_floor"]["kld_excess_fwd"] - exp_ex) < 1e-14
        rep5_clamp = evaluate(
            EvalConfig(
                ref_path=p_tf_r,
                test_path=p_tf_t,
                regime=2,
                kv_ref="fp16",
                kv_test="fp16",
                vocab=4,
                noise_floor=1.0,
                noise_floor_std=0.01,
                bootstrap_iters=50,
            )
        )
        assert rep5_clamp["noise_floor"]["kld_excess_fwd"] == 0.0
        rep5_pair = evaluate(
            EvalConfig(
                ref_path=p_tf_r,
                test_path=p_tf_t,
                regime=2,
                kv_ref="fp16",
                kv_test="fp16",
                vocab=4,
                noise_floor_ref=(p_tf_r, p_tf_t),
                bootstrap_iters=50,
            )
        )
        assert abs(rep5_pair["noise_floor"]["kld_excess_fwd"]) < 1e-14
        assert abs(rep5_pair["noise_floor"]["kld_excess_sym"]) < 1e-14
        print("  PASS 5/7: KLD_excess subtraction, zero-clamping, and --noise-floor-ref")

        # Test 6: Strict KV-mismatch rejection via CLI main()
        rc_reject = main(
            [
                "--ref", p_a,
                "--test", p_b,
                "--regime", "2",
                "--kv-ref", "fp16",
                "--kv-test", "nvfp4",
                "--vocab", str(vocab),
                "--quiet",
            ]
        )
        assert rc_reject != 0, f"expected non-zero rc on KV mismatch, got {rc_reject}"
        json_out = os.path.join(td, "ablation.json")
        rc_allow = main(
            [
                "--ref", p_a,
                "--test", p_b,
                "--regime", "2",
                "--kv-ref", "fp16",
                "--kv-test", "nvfp4",
                "--allow-kv-mismatch",
                "--vocab", str(vocab),
                "--json-out", json_out,
                "--bootstrap-iters", "50",
                "--quiet",
            ]
        )
        assert rc_allow == 0, f"expected rc=0 with --allow-kv-mismatch, got {rc_allow}"
        with open(json_out, "r", encoding="utf-8") as jf:
            ab_rep = json.load(jf)
        assert ab_rep["kv_guardrail"]["kv_matched"] is False
        assert ab_rep["kv_guardrail"]["ablation_override"] is True
        print("  PASS 6/7: strict KV-mismatch rejection (rc != 0) + --allow-kv-mismatch override")

        # Test 7: llama.cpp uint16 '_logits_' base format round-trip (odd vocab = 37 to test padding!)
        n_ctx_l, vocab_l, n_chunk_l = 10, 37, 2
        first_l = n_ctx_l // 2
        n_eval_l = n_ctx_l - 1 - first_l  # 4 rows/chunk -> 8 total rows
        toks_chunks = [[rng.randrange(vocab_l) for _ in range(n_ctx_l)] for _ in range(n_chunk_l)]
        ref_chunks = [
            [[rng.uniform(-6.0, 6.0) for _ in range(vocab_l)] for _ in range(n_eval_l)]
            for _ in range(n_chunk_l)
        ]
        # Perturbed test logits (aligned to the 8 eval rows)
        test_eval_rows = [
            [v + rng.uniform(-0.15, 0.15) for v in row]
            for chunk in ref_chunks
            for row in chunk
        ]
        p_llama = os.path.join(td, "ref_llama.bin")
        p_test_l = os.path.join(td, "test_l.bin")
        write_llama_base(p_llama, ref_chunks, toks_chunks, n_ctx_l, vocab_l)
        _write_raw_f32(p_test_l, test_eval_rows)

        # Independent oracle implementing perplexity.cpp:191-235 directly
        meta_l = inspect_llama_base(p_llama)
        assert meta_l.n_ctx == n_ctx_l and meta_l.n_vocab == vocab_l and meta_l.n_chunk == n_chunk_l
        assert meta_l.total_rows == n_chunk_l * n_eval_l
        oracle_pruned: List[float] = []
        with open(p_llama, "rb") as fl:
            fl.seek(meta_l.data_offset)
            row_bytes = meta_l.nv_u16 * 2
            for row_t in test_eval_rows:
                buf = fl.read(row_bytes)
                scale, min_lp = struct.unpack_from("<ff", buf, 0)
                q = struct.unpack_from(f"<{vocab_l}H", buf, 8)
                # float32 round-trip of test logits
                rt = [struct.unpack("<f", struct.pack("<f", x))[0] for x in row_t]
                ml = max(rt)
                lse = ml + math.log(math.fsum(math.exp(x - ml) for x in rt))
                s = 0.0
                for i in range(vocab_l):
                    plb = float(scale) * q[i] + float(min_lp)
                    if plb > -16.0:
                        s += math.exp(plb) * (plb - rt[i] + lse)
                oracle_pruned.append(s)
        oracle_mean = math.fsum(oracle_pruned) / len(oracle_pruned)

        rep7 = evaluate(
            EvalConfig(
                ref_path=p_llama,
                test_path=p_test_l,
                regime=2,
                kv_ref="fp16",
                kv_test="fp16",
                bootstrap_iters=100,
            )
        )
        assert rep7["ref_format"] == "llama-base"
        assert rep7["test_format"] == "raw-f32"
        assert rep7["vocab"] == vocab_l
        assert rep7["n_rows"] == n_chunk_l * n_eval_l
        assert rep7["nll"]["available"] and rep7["nll"]["count"] == n_chunk_l * n_eval_l
        assert abs(rep7["kl_fwd_pruned_m16"]["mean"] - oracle_mean) < 1e-12, (
            rep7["kl_fwd_pruned_m16"]["mean"],
            oracle_mean,
        )
        md = format_markdown(rep7)
        assert "Regime 2" in md and "Forward `KLD(P_ref || P_test)`" in md
        print("  PASS 7/7: llama.cpp uint16 '_logits_' format round-trip & pruned KLD match < 1e-12")

    print("[kl_cross_engine_eval --self-test] ALL 7/7 PASSED")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Two-Regime Cross-Engine KLD & delta-NLL Evaluator for gfx11-engine v0.5.0"
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in verification suite and exit")
    p.add_argument("--ref", type=str, help="Reference logits dump (raw FP32 or llama.cpp _logits_ base)")
    p.add_argument("--test", type=str, help="Test logits dump (raw FP32 or llama.cpp _logits_ base)")
    p.add_argument(
        "--regime",
        type=int,
        choices=(1, 2),
        help="Evaluation regime: 1 = intra-engine/pinned-router, 2 = cross-engine external FP32 reference",
    )
    p.add_argument(
        "--kv-ref",
        type=str,
        help="KV cache precision of --ref (fp16|i8|int8|q8_0|nvfp4|q4_0)",
    )
    p.add_argument(
        "--kv-test",
        type=str,
        help="KV cache precision of --test (fp16|i8|int8|q8_0|nvfp4|q4_0)",
    )
    p.add_argument(
        "--allow-kv-mismatch",
        action="store_true",
        help="Explicitly allow mismatched KV modes for labeled ablation runs only",
    )
    p.add_argument("--vocab", type=int, default=DEFAULT_VOCAB, help=f"Vocab size for raw FP32 dumps (default {DEFAULT_VOCAB})")
    p.add_argument("--ref-format", choices=("auto", "raw-f32", "llama-base"), default="auto")
    p.add_argument("--test-format", choices=("auto", "raw-f32", "llama-base"), default="auto")
    p.add_argument("--ids", type=str, default=None, help="Token IDs file (newline-delimited int64; auto-detects <ref>.ids)")
    p.add_argument(
        "--ids-aligned",
        action="store_true",
        help="Treat ids[t] as direct target for row t instead of causal next-token ids[t+1]",
    )
    p.add_argument("--max-tokens", type=int, default=None, help="Limit number of evaluated logit rows")
    p.add_argument("--offset", type=int, default=0, help="Skip initial N aligned rows")
    p.add_argument("--noise-floor", type=float, default=None, help="Regime-2 pure-FP32 reassociation KLD noise floor")
    p.add_argument("--noise-floor-std", type=float, default=0.0, help="Uncertainty (1-sigma) of --noise-floor")
    p.add_argument(
        "--noise-floor-ref",
        nargs=2,
        metavar=("A_BIN", "B_BIN"),
        default=None,
        help="Compute empirical Regime-2 pure-FP32 reassociation noise floor from two reference dumps",
    )
    p.add_argument("--regime1-gate", type=float, default=1.0e-3, help="Regime-1 sym_KLD gate threshold (default 1.0e-3)")
    p.add_argument("--bootstrap-iters", type=int, default=1000, help="Bootstrap resamples for 95%% CI (default 1000)")
    p.add_argument("--bootstrap-seed", type=int, default=42, help="Deterministic RNG seed for bootstrap CIs")
    p.add_argument("--json-out", type=str, default=None, help="Write machine-readable JSON report to path")
    p.add_argument("--md-out", type=str, default=None, help="Write Markdown table report to path")
    p.add_argument("--quiet", action="store_true", help="Suppress Markdown summary on stdout")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    missing = [
        name
        for name, val in (
            ("--ref", args.ref),
            ("--test", args.test),
            ("--regime", args.regime),
            ("--kv-ref", args.kv_ref),
            ("--kv-test", args.kv_test),
        )
        if val is None
    ]
    if missing:
        parser.error(f"Missing required arguments: {', '.join(missing)}")

    cfg = EvalConfig(
        ref_path=args.ref,
        test_path=args.test,
        regime=args.regime,
        kv_ref=args.kv_ref,
        kv_test=args.kv_test,
        allow_kv_mismatch=args.allow_kv_mismatch,
        vocab=args.vocab,
        ref_format=args.ref_format,
        test_format=args.test_format,
        ids_path=args.ids,
        ids_aligned=args.ids_aligned,
        max_tokens=args.max_tokens,
        offset=args.offset,
        noise_floor=args.noise_floor,
        noise_floor_std=args.noise_floor_std,
        noise_floor_ref=tuple(args.noise_floor_ref) if args.noise_floor_ref else None,
        regime1_gate=args.regime1_gate,
        bootstrap_iters=args.bootstrap_iters,
        bootstrap_seed=args.bootstrap_seed,
    )

    try:
        report = evaluate(cfg)
    except PermissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    md = format_markdown(report)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    if not args.quiet:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
