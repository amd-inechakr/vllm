# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP4 E2M1 + FP16 per-block scale fakequant for K/V cache.

Per-token pipeline (last axis = head_dim):
  1. (Optional) Apply Hadamard rotation: x_rot = x @ H.T
  2. Per-token L2 norm fold: divide by per-token norm.
  3. Per-group (group_size) FP4 snap with FP16 per-block scale = absmax / 6.
  4. Multiply back the per-token norm.
  5. (If rotated) Inverse rotation x_out = snapped @ H.

Storage contents stay in the model's native fp16/bf16 dtype (fakequant);
this hook is invoked from unified_kv_cache_update right before the cache
write so the values written to the standard fp16/bf16 KV cache are
already snapped to the FP4 grid (per group, scaled by FP16).
"""
import collections
import json
import os
import threading

import numpy as np
import torch

# Optional histogram instrumentation: when FP4FP16_LOG_OPT_C_HIST=1, the
# per-group line search records which candidate c was picked for each group.
# After _OPT_SCALE_HIST_DUMP_AFTER total group-quant calls, the worker dumps
# its histogram to /dev/shm/opt_c_hist_<pid>.json and stops recording. Used
# to analyze the per-group c distribution shape (e.g. whether 3-candidate
# grids capture enough modes). Off by default; near-zero overhead when off.
_OPT_SCALE_HIST_ENABLED = os.environ.get("FP4FP16_LOG_OPT_C_HIST") == "1"
_OPT_SCALE_HIST_DUMP_AFTER = int(os.environ.get("FP4FP16_LOG_OPT_C_HIST_AFTER", "5000"))
_OPT_SCALE_HIST: collections.Counter = collections.Counter()
_OPT_SCALE_HIST_CALLS = 0
_OPT_SCALE_HIST_LOCK = threading.Lock()
_OPT_SCALE_HIST_DUMPED = False

# Per-coordinate histogram instrumentation: when FP4FP16_LOG_PER_COORD=1, the
# line search records which c was picked, broken out by (layer_tag, kv_head,
# group_within_head). Used to test calibration feasibility — if each
# coordinate has a tight unimodal distribution we can pin a static c per
# coordinate offline; if distributions are spread we'd need a per-token model.
# Dump location: /dev/shm/opt_c_per_coord_<pid>.json after N calls.
_PER_COORD_HIST_ENABLED = os.environ.get("FP4FP16_LOG_PER_COORD") == "1"
_PER_COORD_HIST_DUMP_AFTER = int(
    os.environ.get("FP4FP16_LOG_PER_COORD_AFTER", "5000")
)
_PER_COORD_HIST: collections.Counter = collections.Counter()
_PER_COORD_HIST_CALLS = 0
_PER_COORD_HIST_LOCK = threading.Lock()
_PER_COORD_HIST_DUMPED = False

# Two-scale (per-group inner/outer pair) histogram instrumentation. Mirrors
# the single-c per-coord logger above; tracks which (c_in, c_out) pair gets
# picked per (layer_tag, kv_head, group_within_head). Used to diagnose
# whether the bit-toggled two-scale variant actually picks c_in != c_out
# for any coords, which is the only way it could improve over single-scale.
# Dump: /dev/shm/opt_two_scale_per_coord_<pid>.json after N calls.
_TWO_SCALE_HIST_ENABLED = os.environ.get("FP4FP16_LOG_TWO_SCALE_PER_COORD") == "1"
_TWO_SCALE_HIST_DUMP_AFTER = int(
    os.environ.get("FP4FP16_LOG_TWO_SCALE_PER_COORD_AFTER", "5000")
)
_TWO_SCALE_HIST: collections.Counter = collections.Counter()
_TWO_SCALE_HIST_CALLS = 0
_TWO_SCALE_HIST_LOCK = threading.Lock()
_TWO_SCALE_HIST_DUMPED = False

# Independent-fit instrumentation. After the standard FP4 quant produces
# codes (using single-c=absmax/6), we compute per-group, in CLOSED FORM:
#   c_in*  = Σ(code · x_normalized) / Σ(code²)  over inner-bucket elements
#   c_out* = Σ(code · x_normalized) / Σ(code²)  over outer-bucket elements
# These are continuous (not snapped to a grid) and DECOUPLED from each other —
# the cleanest test of whether the inner and outer parts genuinely want
# different scales. Per (layer_tag, head, group), accumulate running stats
# (count, sum, sum_sq) for c_in* and c_out* separately. Dump distributions
# after N calls. Off by default; near-zero overhead when off.
_INDEPENDENT_TWO_SCALE_HIST_ENABLED = (
    os.environ.get("FP4FP16_LOG_INDEPENDENT_TWO_SCALE") == "1"
)
_INDEPENDENT_TWO_SCALE_HIST_DUMP_AFTER = int(
    os.environ.get("FP4FP16_LOG_INDEPENDENT_TWO_SCALE_AFTER", "5000")
)
# Storage: per (layer_tag, head, group), 6 numbers — (count, sum, sum_sq) ×
# (c_in*, c_out*). Use defaultdict for sparse population.
_INDEPENDENT_TWO_SCALE_STATS: dict = collections.defaultdict(
    lambda: {"n_in": 0, "s_in": 0.0, "ss_in": 0.0,
             "n_out": 0, "s_out": 0.0, "ss_out": 0.0,
             # Coarse histograms for distribution shape: 50 bins from 0.10
             # to 0.30 (resolution 0.004). Anything outside that range
             # gets clipped to the edge bins.
             "hist_in": [0] * 50, "hist_out": [0] * 50}
)
_INDEPENDENT_TWO_SCALE_CALLS = 0
_INDEPENDENT_TWO_SCALE_LOCK = threading.Lock()
_INDEPENDENT_TWO_SCALE_DUMPED = False
_INDEP_HIST_LO = 0.10
_INDEP_HIST_HI = 0.30
_INDEP_HIST_BINS = 50

# Amax-bit-conditioned c-pick histogram. Records (amax_bit_22, picked_c)
# per group across all tokens. Used to fit a 2-c amax-bit heuristic that
# skips the line search at runtime: scale = (bit22 ? c_high : c_low) * absmax.
# bit22 == 1 iff absmax >= 1.5*2^k (top mantissa bit set within an octave).
# Dump: /dev/shm/opt_c_amax_bit_<pid>.json after N calls.
_AMAX_BIT_HIST_ENABLED = os.environ.get("FP4FP16_LOG_AMAX_BIT_C") == "1"
_AMAX_BIT_HIST_DUMP_AFTER = int(
    os.environ.get("FP4FP16_LOG_AMAX_BIT_C_AFTER", "5000")
)
_AMAX_BIT_HIST: collections.Counter = collections.Counter()
_AMAX_BIT_HIST_CALLS = 0
_AMAX_BIT_HIST_LOCK = threading.Lock()
_AMAX_BIT_HIST_DUMPED = False

# Amax-bit-conditioned per-(bit, c) MSE sum. Records sum-of-MSE per
# (bit_22, c) across all groups so we can pick the *MSE-optimal* constant
# conditioned on bit_22, instead of the modal per-token-best constant
# (which the previous instrumentation captured but turned out to mislead).
# Argmin over c per bit_22 → MSE-optimal (c_low, c_high) for the heuristic.
# Dump: /dev/shm/opt_c_amax_bit_mse_<pid>.json after N calls.
_AMAX_BIT_MSE_ENABLED = os.environ.get("FP4FP16_LOG_AMAX_BIT_MSE") == "1"
_AMAX_BIT_MSE_DUMP_AFTER = int(
    os.environ.get("FP4FP16_LOG_AMAX_BIT_MSE_AFTER", "2000")
)
# Maps (bit_22 ∈ {0, 1}, c ∈ candidates) → cumulative sum of group MSE.
_AMAX_BIT_MSE_SUM: dict[tuple[int, float], float] = {}
# Per-bit count of groups (one number per bit_22 value).
_AMAX_BIT_MSE_COUNT: list[int] = [0, 0]
_AMAX_BIT_MSE_CALLS = 0
_AMAX_BIT_MSE_LOCK = threading.Lock()
_AMAX_BIT_MSE_DUMPED = False

# Same idea as _AMAX_BIT_MSE_* but with finer 4-way bins on the amax
# mantissa (bit_22 + bit_21). Each bin is a quarter-octave: amax ∈
# [1.00..1.25), [1.25..1.5), [1.5..1.75), [1.75..2.0) within an octave.
# If 4-way bins have meaningfully different MSE-optimal c, we have signal
# for a 4-c heuristic with 2-bit amax-mantissa lookup.
# Dump: /dev/shm/opt_c_amax_quarter_mse_<pid>.json after N calls.
_AMAX_QUARTER_MSE_ENABLED = os.environ.get("FP4FP16_LOG_AMAX_QUARTER_MSE") == "1"
_AMAX_QUARTER_MSE_DUMP_AFTER = int(
    os.environ.get("FP4FP16_LOG_AMAX_QUARTER_MSE_AFTER", "2000")
)
# Maps (quarter_bin ∈ {0,1,2,3}, c ∈ candidates) → cumulative sum of group MSE.
_AMAX_QUARTER_MSE_SUM: dict[tuple[int, float], float] = {}
_AMAX_QUARTER_MSE_COUNT: list[int] = [0, 0, 0, 0]
_AMAX_QUARTER_MSE_CALLS = 0
_AMAX_QUARTER_MSE_LOCK = threading.Lock()
_AMAX_QUARTER_MSE_DUMPED = False


def _maybe_log_c_picks(picked_idx: torch.Tensor, candidates: tuple) -> None:
    """Update the picked-c histogram (if enabled) and dump after N calls.

    picked_idx: (..., G, 1) tensor of indices into `candidates`, one per group.
    """
    global _OPT_SCALE_HIST_CALLS, _OPT_SCALE_HIST_DUMPED
    if _OPT_SCALE_HIST_DUMPED:
        return
    with _OPT_SCALE_HIST_LOCK:
        if _OPT_SCALE_HIST_DUMPED:
            return
        flat = picked_idx.flatten().to(torch.long).tolist()
        for idx in flat:
            _OPT_SCALE_HIST[candidates[idx]] += 1
        _OPT_SCALE_HIST_CALLS += 1
        if _OPT_SCALE_HIST_CALLS >= _OPT_SCALE_HIST_DUMP_AFTER:
            pid = os.getpid()
            path = f"/dev/shm/opt_c_hist_{pid}.json"
            try:
                with open(path, "w") as f:
                    json.dump(
                        {
                            "pid": pid,
                            "calls": _OPT_SCALE_HIST_CALLS,
                            "candidates": list(candidates),
                            "histogram": {f"{k:.3f}": v for k, v in _OPT_SCALE_HIST.items()},
                        },
                        f,
                        indent=2,
                    )
            except Exception:
                pass
            _OPT_SCALE_HIST_DUMPED = True


def _maybe_log_c_picks_per_coord(
    picked_idx: torch.Tensor,
    candidates: tuple,
    layer_tag: str,
) -> None:
    """Bucket the per-group c picks by (layer_tag, kv_head, group_within_head).

    Reduces the per-call ``picked_idx`` of shape ``(num_tokens, num_kv_heads, G, 1)``
    over the token dim and accumulates into a global Counter keyed by the
    coordinate. After ``_PER_COORD_HIST_DUMP_AFTER`` total calls the worker
    dumps to ``/dev/shm/opt_c_per_coord_<pid>.json`` (one entry per
    (layer_tag, head, group, c) bucket).

    Used to test calibration feasibility: if each (layer, head, group) has a
    tight unimodal c distribution we can pin a static c per coordinate
    offline and bypass the runtime line search.
    """
    global _PER_COORD_HIST_CALLS, _PER_COORD_HIST_DUMPED
    if _PER_COORD_HIST_DUMPED:
        return
    with _PER_COORD_HIST_LOCK:
        if _PER_COORD_HIST_DUMPED:
            return
        idx = picked_idx.squeeze(-1)  # (..., G)
        if idx.ndim == 2:
            # (T, G) — single-head case; promote head dim.
            T, G = idx.shape
            idx = idx.unsqueeze(1)  # (T, 1, G)
            H = 1
        elif idx.ndim == 3:
            T, H, G = idx.shape
        else:
            return  # unexpected shape
        idx_np = idx.to(torch.long).cpu().numpy()
        n_cand = len(candidates)
        # One-hot then sum over T to get per-(h, g, ci) counts.
        # Shape (T, H, G, n_cand) is bounded by n_cand * T * H * G; for
        # gpt-oss-20b this is ~7 * T * 8 * 4 = 224 * T integers, fine.
        one_hot = np.eye(n_cand, dtype=np.int64)[idx_np]  # (T, H, G, n_cand)
        counts = one_hot.sum(axis=0)  # (H, G, n_cand)
        for h in range(H):
            for g in range(G):
                for ci in range(n_cand):
                    cnt = int(counts[h, g, ci])
                    if cnt > 0:
                        _PER_COORD_HIST[
                            (layer_tag, int(h), int(g), float(candidates[ci]))
                        ] += cnt
        _PER_COORD_HIST_CALLS += 1
        if _PER_COORD_HIST_CALLS >= _PER_COORD_HIST_DUMP_AFTER:
            pid = os.getpid()
            path = f"/dev/shm/opt_c_per_coord_{pid}.json"
            # Convert dict[(tag, h, g, c)] -> nested {tag: {h_g: {c: count}}}.
            nested: dict = {}
            for (tag, h, g, c), count in _PER_COORD_HIST.items():
                nested.setdefault(tag, {}).setdefault(f"h{h}_g{g}", {})[
                    f"{c:.3f}"
                ] = count
            try:
                with open(path, "w") as f:
                    json.dump(
                        {
                            "pid": pid,
                            "calls": _PER_COORD_HIST_CALLS,
                            "candidates": list(candidates),
                            "per_coord_histogram": nested,
                        },
                        f,
                        indent=2,
                    )
            except Exception:
                pass
            _PER_COORD_HIST_DUMPED = True


def _maybe_log_two_scale_picks_per_coord(
    picked_idx: torch.Tensor,
    pairs: tuple[tuple[float, float], ...],
    layer_tag: str,
) -> None:
    """Bucket the per-group (c_in, c_out) picks by (layer_tag, head, group).

    Same shape conventions as `_maybe_log_c_picks_per_coord`: ``picked_idx``
    has shape ``(num_tokens, num_kv_heads, G, 1)`` (or 2D for single-head)
    after the line search; we squeeze the trailing 1, optionally promote a
    1-head dim, then accumulate per-(h, g, pair) counts. Dump after
    ``_TWO_SCALE_HIST_DUMP_AFTER`` total calls."""
    global _TWO_SCALE_HIST_CALLS, _TWO_SCALE_HIST_DUMPED
    if _TWO_SCALE_HIST_DUMPED:
        return
    with _TWO_SCALE_HIST_LOCK:
        if _TWO_SCALE_HIST_DUMPED:
            return
        idx = picked_idx.squeeze(-1)
        if idx.ndim == 2:
            T, G = idx.shape
            idx = idx.unsqueeze(1)
            H = 1
        elif idx.ndim == 3:
            T, H, G = idx.shape
        else:
            return
        idx_np = idx.to(torch.long).cpu().numpy()
        n_pairs = len(pairs)
        one_hot = np.eye(n_pairs, dtype=np.int64)[idx_np]
        counts = one_hot.sum(axis=0)
        for h in range(H):
            for g in range(G):
                for pi in range(n_pairs):
                    cnt = int(counts[h, g, pi])
                    if cnt > 0:
                        _TWO_SCALE_HIST[
                            (layer_tag, int(h), int(g),
                             float(pairs[pi][0]), float(pairs[pi][1]))
                        ] += cnt
        _TWO_SCALE_HIST_CALLS += 1
        if _TWO_SCALE_HIST_CALLS >= _TWO_SCALE_HIST_DUMP_AFTER:
            pid = os.getpid()
            path = f"/dev/shm/opt_two_scale_per_coord_{pid}.json"
            nested: dict = {}
            for (tag, h, g, ci, co), count in _TWO_SCALE_HIST.items():
                nested.setdefault(tag, {}).setdefault(f"h{h}_g{g}", {})[
                    f"{ci:.3f}_{co:.3f}"
                ] = count
            try:
                with open(path, "w") as f:
                    json.dump(
                        {
                            "pid": pid,
                            "calls": _TWO_SCALE_HIST_CALLS,
                            "pairs": [list(p) for p in pairs],
                            "per_coord_histogram": nested,
                        },
                        f,
                        indent=2,
                    )
            except Exception:
                pass
            _TWO_SCALE_HIST_DUMPED = True


def _maybe_log_amax_bit_c_picks(
    picked_idx: torch.Tensor,
    candidates: tuple,
    safe_absmax: torch.Tensor,
) -> None:
    """Log a 2-D histogram of (amax_bit_22, picked_c) per group.

    Used to fit a 2-c amax-bit heuristic that replaces the line search:
    if absmax is in the upper half of its octave (bit 22 == 1), pick c_high;
    else pick c_low. The (c_low, c_high) values come from this histogram's
    modal c per bit.

    Args:
      picked_idx:  (..., G, 1) line-search winning index per group.
      candidates:  the c grid (e.g. _OPT_SCALE_C_CANDIDATES).
      safe_absmax: (..., G, 1) per-group absmax (zeros replaced with 1).

    bit_22 == 1 iff absmax >= 1.5 * 2^k. We compute it as
    (log2(absmax) - floor(log2(absmax))) >= log2(1.5) to avoid bitcast (which
    is forbidden under cudagraph). For zero-amax groups (where safe_absmax=1
    by convention) this gives bit 0; we filter them out in the analysis.
    """
    global _AMAX_BIT_HIST_CALLS, _AMAX_BIT_HIST_DUMPED
    if _AMAX_BIT_HIST_DUMPED:
        return
    with _AMAX_BIT_HIST_LOCK:
        if _AMAX_BIT_HIST_DUMPED:
            return
        log_amax = torch.log2(safe_absmax)
        # 0.5849625... = log2(1.5)
        bit_22 = (log_amax - log_amax.floor() >= 0.5849625007211562).to(torch.long)
        flat_bit = bit_22.flatten().cpu().numpy()
        flat_idx = picked_idx.flatten().to(torch.long).cpu().numpy()
        # 2 x len(candidates) histogram
        for b, ci in zip(flat_bit, flat_idx):
            _AMAX_BIT_HIST[(int(b), candidates[int(ci)])] += 1
        _AMAX_BIT_HIST_CALLS += 1
        if _AMAX_BIT_HIST_CALLS >= _AMAX_BIT_HIST_DUMP_AFTER:
            pid = os.getpid()
            path = f"/dev/shm/opt_c_amax_bit_{pid}.json"
            # Convert to nested {bit_str: {c_str: count}}
            nested: dict = {"0": {}, "1": {}}
            for (b, c), count in _AMAX_BIT_HIST.items():
                nested[str(b)][f"{c:.3f}"] = count
            try:
                with open(path, "w") as f:
                    json.dump(
                        {
                            "pid": pid,
                            "calls": _AMAX_BIT_HIST_CALLS,
                            "candidates": list(candidates),
                            "histogram_by_amax_bit_22": nested,
                            "note": (
                                "bit_22=0 means absmax in [2^k, 1.5*2^k); "
                                "bit_22=1 means absmax in [1.5*2^k, 2^(k+1))"
                            ),
                        },
                        f,
                        indent=2,
                    )
            except Exception:
                pass
            _AMAX_BIT_HIST_DUMPED = True


def _maybe_log_amax_quarter_mse(
    all_mse: list[torch.Tensor],
    candidates: tuple,
    safe_absmax: torch.Tensor,
) -> None:
    """4-way version of _maybe_log_amax_bit_mse: bins by amax mantissa
    (bit_22, bit_21) → 4 quarter-octaves. Picks the MSE-optimal c per
    quarter; a 4-c heuristic indexes by 2 mantissa bits at runtime.

    Quarter bins (within each octave [2^k, 2^(k+1))):
      0: amax ∈ [1.00, 1.25) * 2^k     (bit_22=0, bit_21=0)
      1: amax ∈ [1.25, 1.50) * 2^k     (bit_22=0, bit_21=1)
      2: amax ∈ [1.50, 1.75) * 2^k     (bit_22=1, bit_21=0)
      3: amax ∈ [1.75, 2.00) * 2^k     (bit_22=1, bit_21=1)
    """
    global _AMAX_QUARTER_MSE_CALLS, _AMAX_QUARTER_MSE_DUMPED
    if _AMAX_QUARTER_MSE_DUMPED:
        return
    with _AMAX_QUARTER_MSE_LOCK:
        if _AMAX_QUARTER_MSE_DUMPED:
            return
        log_amax = torch.log2(safe_absmax)
        fract = log_amax - log_amax.floor()
        # log2(1.25)=0.32192809..., log2(1.5)=0.58496250..., log2(1.75)=0.80735492...
        bin_idx = (
            (fract >= 0.3219280948873623).to(torch.long)
            + (fract >= 0.5849625007211562).to(torch.long)
            + (fract >= 0.8073549220576041).to(torch.long)
        )
        bin_flat = bin_idx.flatten().cpu().numpy()
        # Per-bin counts
        for b in range(4):
            cnt = int((bin_flat == b).sum())
            _AMAX_QUARTER_MSE_COUNT[b] += cnt
        # Per-(bin, c) sum of MSE
        for i, c in enumerate(candidates):
            mse_flat = all_mse[i].flatten().to(torch.float32).cpu().numpy()
            for b in range(4):
                mask = (bin_flat == b).astype(mse_flat.dtype)
                s = float((mse_flat * mask).sum())
                _AMAX_QUARTER_MSE_SUM[(b, float(c))] = (
                    _AMAX_QUARTER_MSE_SUM.get((b, float(c)), 0.0) + s
                )
        _AMAX_QUARTER_MSE_CALLS += 1
        if _AMAX_QUARTER_MSE_CALLS >= _AMAX_QUARTER_MSE_DUMP_AFTER:
            pid = os.getpid()
            path = f"/dev/shm/opt_c_amax_quarter_mse_{pid}.json"
            nested: dict = {str(b): {} for b in range(4)}
            for (b, c), sum_mse in _AMAX_QUARTER_MSE_SUM.items():
                count = _AMAX_QUARTER_MSE_COUNT[b]
                mean_mse = sum_mse / max(count, 1)
                nested[str(b)][f"{c:.3f}"] = {
                    "sum_mse": sum_mse,
                    "mean_mse": mean_mse,
                }
            try:
                with open(path, "w") as f:
                    json.dump(
                        {
                            "pid": pid,
                            "calls": _AMAX_QUARTER_MSE_CALLS,
                            "candidates": list(candidates),
                            "counts_per_bin": _AMAX_QUARTER_MSE_COUNT,
                            "by_amax_quarter": nested,
                            "note": (
                                "Bin 0: amax in [1.00,1.25)*2^k. "
                                "Bin 1: [1.25,1.50). "
                                "Bin 2: [1.50,1.75). "
                                "Bin 3: [1.75,2.00). "
                                "MSE-optimal c per bin → 4-c heuristic."
                            ),
                        },
                        f,
                        indent=2,
                    )
            except Exception:
                pass
            _AMAX_QUARTER_MSE_DUMPED = True


def _maybe_log_amax_bit_mse(
    all_mse: list[torch.Tensor],
    candidates: tuple,
    safe_absmax: torch.Tensor,
) -> None:
    """For each candidate c, accumulate sum-of-MSE conditioned on bit_22.

    Unlike `_maybe_log_amax_bit_c_picks` (which records modal per-token-best),
    this captures the *conditional MSE-optimal constant* per bit_22: for
    groups in the lower-half octave (bit_22==0), which c has lowest avg MSE?
    Same for upper-half. The answer is the right (c_low, c_high) for the
    2-c amax-bit heuristic, properly motivated by total-MSE-minimization.
    """
    global _AMAX_BIT_MSE_CALLS, _AMAX_BIT_MSE_DUMPED
    if _AMAX_BIT_MSE_DUMPED:
        return
    with _AMAX_BIT_MSE_LOCK:
        if _AMAX_BIT_MSE_DUMPED:
            return
        log_amax = torch.log2(safe_absmax)
        upper_half = (log_amax - log_amax.floor()) >= 0.5849625007211562
        upper_mask = upper_half.flatten().to(torch.float32).cpu().numpy()
        count_upper = int(upper_mask.sum())
        count_lower = int(len(upper_mask) - count_upper)
        _AMAX_BIT_MSE_COUNT[0] += count_lower
        _AMAX_BIT_MSE_COUNT[1] += count_upper
        for i, c in enumerate(candidates):
            mse_flat = all_mse[i].flatten().to(torch.float32).cpu().numpy()
            sum_upper = float((mse_flat * upper_mask).sum())
            sum_lower = float((mse_flat * (1.0 - upper_mask)).sum())
            _AMAX_BIT_MSE_SUM[(0, float(c))] = (
                _AMAX_BIT_MSE_SUM.get((0, float(c)), 0.0) + sum_lower
            )
            _AMAX_BIT_MSE_SUM[(1, float(c))] = (
                _AMAX_BIT_MSE_SUM.get((1, float(c)), 0.0) + sum_upper
            )
        _AMAX_BIT_MSE_CALLS += 1
        if _AMAX_BIT_MSE_CALLS >= _AMAX_BIT_MSE_DUMP_AFTER:
            pid = os.getpid()
            path = f"/dev/shm/opt_c_amax_bit_mse_{pid}.json"
            nested: dict = {"0": {}, "1": {}}
            for (b, c), sum_mse in _AMAX_BIT_MSE_SUM.items():
                count = _AMAX_BIT_MSE_COUNT[b]
                mean_mse = sum_mse / max(count, 1)
                nested[str(b)][f"{c:.3f}"] = {
                    "sum_mse": sum_mse,
                    "mean_mse": mean_mse,
                }
            try:
                with open(path, "w") as f:
                    json.dump(
                        {
                            "pid": pid,
                            "calls": _AMAX_BIT_MSE_CALLS,
                            "candidates": list(candidates),
                            "count_lower_half": _AMAX_BIT_MSE_COUNT[0],
                            "count_upper_half": _AMAX_BIT_MSE_COUNT[1],
                            "by_amax_bit_22": nested,
                            "note": (
                                "Pick c that minimizes mean_mse conditional "
                                "on bit_22. Lower-half bit_22==0; upper-half "
                                "bit_22==1."
                            ),
                        },
                        f,
                        indent=2,
                    )
            except Exception:
                pass
            _AMAX_BIT_MSE_DUMPED = True


def _maybe_log_independent_two_scale(
    target_g: torch.Tensor,
    safe_absmax: torch.Tensor,
    codes: torch.Tensor,
    layer_tag: str,
) -> None:
    """For each group, compute closed-form `c_in*` and `c_out*` (the
    inner-only and outer-only MSE-optimal scales) using the codes from
    the standard FP4 quantization (single-c). Accumulate per-coord
    running stats and dump after N calls.

    The closed-form fit, per group:
        c* = Σ(code_i · x_i_normalized) / Σ(code_i²)
    where x_normalized = x / absmax and the sum runs over the elements in
    the chosen bucket (inner: |code| ≤ 1.5; outer: |code| ≥ 2; code 0 is
    excluded from both because level 0 has zero leverage on the scale).

    target_g:   (..., G, group_size) post-rotation/normfold targets
    safe_absmax: (..., G, 1) per-group absmax (with zero replaced by 1)
    codes:      (..., G, group_size) signed FP4 levels (the result of
                _quantize_to_fp4(target_g / scale))
    """
    global _INDEPENDENT_TWO_SCALE_CALLS, _INDEPENDENT_TWO_SCALE_DUMPED
    if _INDEPENDENT_TWO_SCALE_DUMPED:
        return
    with _INDEPENDENT_TWO_SCALE_LOCK:
        if _INDEPENDENT_TWO_SCALE_DUMPED:
            return
        # Compute per-group c_in*, c_out* as fp32.
        x_norm = (target_g / safe_absmax).to(torch.float32)
        codes_f = codes.to(torch.float32)
        abs_codes = codes_f.abs()
        # Inner bucket: |code| <= 1.5 AND code != 0 (zero codepoints have
        # zero leverage; including them adds rows that contribute 0 to
        # both numerator and denominator — algebraically harmless but we
        # want to track which groups have *non-trivial* inner content).
        inner_mask = (abs_codes <= 1.5) & (abs_codes > 0)
        outer_mask = abs_codes >= 2.0

        # Compute c_in* per group: sum(code * x_norm) / sum(code²)
        cx_in = torch.where(inner_mask, codes_f * x_norm, torch.zeros_like(codes_f))
        cc_in = torch.where(inner_mask, codes_f * codes_f, torch.zeros_like(codes_f))
        sum_cx_in = cx_in.sum(dim=-1)
        sum_cc_in = cc_in.sum(dim=-1)
        c_in_star = torch.where(
            sum_cc_in > 0, sum_cx_in / sum_cc_in.clamp_min(1e-12),
            torch.full_like(sum_cc_in, float("nan"))
        )
        # And outer.
        cx_out = torch.where(outer_mask, codes_f * x_norm, torch.zeros_like(codes_f))
        cc_out = torch.where(outer_mask, codes_f * codes_f, torch.zeros_like(codes_f))
        sum_cx_out = cx_out.sum(dim=-1)
        sum_cc_out = cc_out.sum(dim=-1)
        c_out_star = torch.where(
            sum_cc_out > 0, sum_cx_out / sum_cc_out.clamp_min(1e-12),
            torch.full_like(sum_cc_out, float("nan"))
        )

        # Reshape to (T, H, G) to iterate per coord. Match the convention
        # from `_maybe_log_c_picks_per_coord`.
        if c_in_star.ndim == 2:
            T, G = c_in_star.shape
            c_in_star = c_in_star.unsqueeze(1)
            c_out_star = c_out_star.unsqueeze(1)
            H = 1
        elif c_in_star.ndim == 3:
            T, H, G = c_in_star.shape
        else:
            return  # unexpected shape

        c_in_np = c_in_star.cpu().numpy()
        c_out_np = c_out_star.cpu().numpy()

        for h in range(H):
            for g in range(G):
                ent = _INDEPENDENT_TWO_SCALE_STATS[
                    (layer_tag, int(h), int(g))
                ]
                vals_in = c_in_np[:, h, g]
                vals_in = vals_in[~np.isnan(vals_in)]
                if vals_in.size > 0:
                    ent["n_in"] += int(vals_in.size)
                    ent["s_in"] += float(vals_in.sum())
                    ent["ss_in"] += float((vals_in * vals_in).sum())
                    bin_idx = np.clip(
                        ((vals_in - _INDEP_HIST_LO) /
                         (_INDEP_HIST_HI - _INDEP_HIST_LO) *
                         _INDEP_HIST_BINS).astype(np.int64),
                        0, _INDEP_HIST_BINS - 1,
                    )
                    for bi in bin_idx:
                        ent["hist_in"][int(bi)] += 1

                vals_out = c_out_np[:, h, g]
                vals_out = vals_out[~np.isnan(vals_out)]
                if vals_out.size > 0:
                    ent["n_out"] += int(vals_out.size)
                    ent["s_out"] += float(vals_out.sum())
                    ent["ss_out"] += float((vals_out * vals_out).sum())
                    bin_idx = np.clip(
                        ((vals_out - _INDEP_HIST_LO) /
                         (_INDEP_HIST_HI - _INDEP_HIST_LO) *
                         _INDEP_HIST_BINS).astype(np.int64),
                        0, _INDEP_HIST_BINS - 1,
                    )
                    for bi in bin_idx:
                        ent["hist_out"][int(bi)] += 1

        _INDEPENDENT_TWO_SCALE_CALLS += 1
        if _INDEPENDENT_TWO_SCALE_CALLS >= _INDEPENDENT_TWO_SCALE_HIST_DUMP_AFTER:
            pid = os.getpid()
            path = f"/dev/shm/opt_independent_two_scale_{pid}.json"
            # Convert to a JSON-friendly nested dict.
            out: dict = {}
            for (tag, h, g), ent in _INDEPENDENT_TWO_SCALE_STATS.items():
                out.setdefault(tag, {})[f"h{h}_g{g}"] = ent
            try:
                with open(path, "w") as f:
                    json.dump({
                        "pid": pid,
                        "calls": _INDEPENDENT_TWO_SCALE_CALLS,
                        "hist_lo": _INDEP_HIST_LO,
                        "hist_hi": _INDEP_HIST_HI,
                        "hist_bins": _INDEP_HIST_BINS,
                        "per_coord": out,
                    }, f, indent=2)
            except Exception:
                pass
            _INDEPENDENT_TWO_SCALE_DUMPED = True


# OCP FP4 E2M1 representable levels (CPU master copy).
FP4_LEVELS = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
     0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
)

FP4_MAX = 6.0
# Synthetic-derived MSE-optimal scale constant: per FP4_CALIBRATED_SCALE_PROPOSAL
# §"Open Question 1", c ≈ 0.156 minimizes per-group MSE on rotated-unit-vector
# samples at d=256 (vs c = 1/6 ≈ 0.167 which only guarantees no clipping).
# Used by `use_constant_optimal_c=True` as a free alternative to per-group
# line search.
#
# Configurable via env var FP4FP16_CONSTANT_C (default 0.156). Set to 0.165 to
# test the empirical mode from per-coord histograms — see calibration_c_lookup.json
# §"Distribution of modal c picks": 82.8% of (rank, layer, head, group) coords
# pick c=0.165 as their modal value, so a global constant at 0.165 may capture
# most of the per-group line-search win at zero runtime cost.
_CONSTANT_OPT_C_VALUE = float(os.environ.get("FP4FP16_CONSTANT_C", "0.156"))
FP4_MAX_CONST_OPT_C = 1.0 / _CONSTANT_OPT_C_VALUE  # 6.4103 at default; 6.0606 at c=0.165

# Two-c amax-bit heuristic: based on the calibration captured by
# FP4FP16_LOG_AMAX_BIT_C=1 instrumentation, pick c from {c_low, c_high}
# based on whether absmax is in the lower or upper half of its octave.
# bit_22 == 0 (absmax in [2^k, 1.5*2^k)) -> c_low; bit_22 == 1 -> c_high.
# Defaults below come from the K + uniform-int4 V calibration on gpt-oss-20b
# GPQA (modes per amax bit).
_AMAX_BIT_C_LOW = float(os.environ.get("FP4FP16_AMAX_BIT_C_LOW", "0.165"))
_AMAX_BIT_C_HIGH = float(os.environ.get("FP4FP16_AMAX_BIT_C_HIGH", "0.156"))

# 8-scale (per-magnitude) FP4 constants. One global scale per FP4 absolute
# magnitude {0.5, 1, 1.5, 2, 3, 4, 6}; the |level|=0 codepoint is degenerate
# (0 * c_0 = 0 regardless). Defaults below come from the synthetic Lloyd-
# iterative MSE-optimal fit at d=64 on rotated-unit-vector samples (see
# rotorquant/tq_longbench/findings/fp4/data/fp4_n_scale_results.json,
# variant "8"). On synthetic this beats Lloyd-Max by +0.13 ENOB at d=64,
# +0.15 ENOB at d=256 — leveraging per-block absmax adaptation that Lloyd's
# fixed-centroid table doesn't have.
#
# The reconstruction is `level * c_|level| * absmax`. At kernel level: extract
# the FP4 magnitude bits (3-bit lookup), look up c_k from an 8-entry register
# table, multiply by absmax. No centroid LUT gather, no cmov tree — just one
# small immediate-table indexed multiply.
_NSCALE_DEFAULTS = (0.215, 0.217, 0.221, 0.228, 0.199, 0.190, 0.161)
_NSCALE_C_05 = float(os.environ.get("FP4FP16_NSCALE_C_05", str(_NSCALE_DEFAULTS[0])))
_NSCALE_C_1 = float(os.environ.get("FP4FP16_NSCALE_C_1", str(_NSCALE_DEFAULTS[1])))
_NSCALE_C_15 = float(os.environ.get("FP4FP16_NSCALE_C_15", str(_NSCALE_DEFAULTS[2])))
_NSCALE_C_2 = float(os.environ.get("FP4FP16_NSCALE_C_2", str(_NSCALE_DEFAULTS[3])))
_NSCALE_C_3 = float(os.environ.get("FP4FP16_NSCALE_C_3", str(_NSCALE_DEFAULTS[4])))
_NSCALE_C_4 = float(os.environ.get("FP4FP16_NSCALE_C_4", str(_NSCALE_DEFAULTS[5])))
_NSCALE_C_6 = float(os.environ.get("FP4FP16_NSCALE_C_6", str(_NSCALE_DEFAULTS[6])))

# LMpb (Lloyd-Max with per-block absmax) variant. 16 sign-symmetric
# centroids = 8 unique positive magnitudes, fit by Lloyd-iterative on
# per-block-absmax-normalized rotated-unit-vector samples (see
# rotorquant/tq_longbench/findings/fp4/data/fp4_n_scale_results.json,
# "lmpb" entry). On synthetic this beats Lloyd-Max-no-per-block by +0.23
# ENOB at d=64, +0.25 at d=256 — and beats nScale by ~+0.10 ENOB by
# dropping the FP4-zero anchor and the constrained per-magnitude form.
#
# Reconstruction: pick the FP4 codepoint whose stored centroid is closest
# to (x / absmax_block); emit centroid * absmax_block. Same dequant cost
# as nScale once both LUTs are register-resident (8 FP16 magnitudes ≈ 4
# registers).
_LMPB_DEFAULTS = (0.0500, 0.1510, 0.2550, 0.3646, 0.4839, 0.6172, 0.7735, 0.9686)
_LMPB_M_1 = float(os.environ.get("FP4FP16_LMPB_M_1", str(_LMPB_DEFAULTS[0])))
_LMPB_M_2 = float(os.environ.get("FP4FP16_LMPB_M_2", str(_LMPB_DEFAULTS[1])))
_LMPB_M_3 = float(os.environ.get("FP4FP16_LMPB_M_3", str(_LMPB_DEFAULTS[2])))
_LMPB_M_4 = float(os.environ.get("FP4FP16_LMPB_M_4", str(_LMPB_DEFAULTS[3])))
_LMPB_M_5 = float(os.environ.get("FP4FP16_LMPB_M_5", str(_LMPB_DEFAULTS[4])))
_LMPB_M_6 = float(os.environ.get("FP4FP16_LMPB_M_6", str(_LMPB_DEFAULTS[5])))
_LMPB_M_7 = float(os.environ.get("FP4FP16_LMPB_M_7", str(_LMPB_DEFAULTS[6])))
_LMPB_M_8 = float(os.environ.get("FP4FP16_LMPB_M_8", str(_LMPB_DEFAULTS[7])))

# Per-(device, dtype) cache of the FP4 levels. Populated on first call so
# that subsequent calls (including those captured by cudagraph) don't trigger
# a host->device allocation, which is forbidden during stream capture.
_FP4_LEVELS_DEVICE_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}

# Per-(device, dtype) cache for FP4 codebook bin boundaries (midpoints between
# consecutive levels). Used by the bucketize-based _quantize_to_fp4 to avoid
# the (..., 15) intermediate tensor expansion of the argmin-based version.
# All midpoints between FP4 E2M1 levels are exactly representable.
_FP4_BOUNDARIES_DEVICE_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _get_fp4_levels(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    cached = _FP4_LEVELS_DEVICE_CACHE.get(key)
    if cached is None:
        cached = FP4_LEVELS.to(device=device, dtype=dtype)
        _FP4_LEVELS_DEVICE_CACHE[key] = cached
    return cached


def _get_fp4_boundaries(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Midpoints between consecutive FP4 levels: 14 boundaries for 15 levels.

    For the FP4 E2M1 codebook (sorted), all midpoints are exactly representable
    (e.g., midpoint of -6 and -4 is -5; of -1 and -0.5 is -0.75; etc.). So
    `torch.bucketize(x, boundaries)` returns the same nearest-level index as
    the full argmin against `|x - levels|`, but in O(log 15) per element with
    no (..., 15) intermediate tensor.
    """
    key = (str(device), dtype)
    cached = _FP4_BOUNDARIES_DEVICE_CACHE.get(key)
    if cached is None:
        levels = _get_fp4_levels(device, dtype)
        cached = ((levels[:-1] + levels[1:]) / 2).contiguous()
        _FP4_BOUNDARIES_DEVICE_CACHE[key] = cached
    return cached


# Cache for normalized Hadamard matrices keyed by (dim, device, dtype).
_HADAMARD_CACHE: dict = {}

# Optional learned-R override for K side. Set TQ_LEARNED_K_R_PATH to a
# .npy file containing a (head_dim, head_dim) FP32 orthogonal matrix.
# Set TQ_LEARNED_K_R_LAYERS to a comma-separated list of layer indices
# (e.g. "18,23") that should use the learned R instead of Hadamard.
# All other layers continue to use Sylvester Hadamard.
_LEARNED_K_R_PATH = os.environ.get("TQ_LEARNED_K_R_PATH", "")
_LEARNED_K_R_LAYERS_STR = os.environ.get("TQ_LEARNED_K_R_LAYERS", "")
_LEARNED_K_R_LAYERS: frozenset[int] = frozenset(
    int(x) for x in _LEARNED_K_R_LAYERS_STR.split(",") if x.strip()
)
_LEARNED_K_R_NUMPY: torch.Tensor | None = None
if _LEARNED_K_R_PATH and _LEARNED_K_R_LAYERS:
    import numpy as _np

    try:
        _LEARNED_K_R_NUMPY = torch.from_numpy(_np.load(_LEARNED_K_R_PATH))
    except Exception as _e:
        print(
            f"[TQ] Failed to load learned R from {_LEARNED_K_R_PATH}: {_e}; "
            "falling back to Hadamard for all layers."
        )
        _LEARNED_K_R_NUMPY = None
_LEARNED_R_CACHE: dict = {}


def _learned_r_matrix(
    dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor | None:
    """Return the device/dtype-cast learned R, or None if not enabled."""
    if _LEARNED_K_R_NUMPY is None:
        return None
    if _LEARNED_K_R_NUMPY.shape != (dim, dim):
        return None
    key = (dim, device, dtype)
    cached = _LEARNED_R_CACHE.get(key)
    if cached is not None:
        return cached
    R = _LEARNED_K_R_NUMPY.to(device=device, dtype=dtype).contiguous()
    _LEARNED_R_CACHE[key] = R
    return R


def _layer_uses_learned_r(layer_tag: str | None) -> bool:
    """Parse layer_tag to extract layer index, check if learned R applies.

    layer_tag is shaped like "model.layers.{N}.self_attn/K". Only K-side
    learned R is supported (V never uses learned R in this codebase).
    """
    if not layer_tag or _LEARNED_K_R_NUMPY is None:
        return False
    if not layer_tag.endswith("/K"):
        return False
    # Look for "layers.{N}." pattern; return False if not found.
    import re

    m = re.search(r"layers\.(\d+)\.", layer_tag)
    if not m:
        return False
    return int(m.group(1)) in _LEARNED_K_R_LAYERS


def _hadamard_matrix(dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return a normalized Hadamard matrix H of size (dim, dim) with H @ H.T = I.

    Uses the Sylvester construction; requires dim to be a power of 2.
    """
    key = (dim, device, dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    assert (dim & (dim - 1)) == 0 and dim > 0, (
        f"Sylvester Hadamard requires power-of-two dim, got {dim}"
    )
    # Sylvester: H_1 = [[1]], H_{2n} = [[H_n, H_n], [H_n, -H_n]]
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < dim:
        H = torch.cat(
            [torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0
        )
    H = H / (dim ** 0.5)
    H = H.to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = H
    return H


def _rotation_matrix(
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    layer_tag: str | None,
) -> torch.Tensor:
    """Return Hadamard or learned R based on layer_tag and env vars."""
    if _layer_uses_learned_r(layer_tag):
        R = _learned_r_matrix(dim, device, dtype)
        if R is not None:
            return R
    return _hadamard_matrix(dim, device, dtype)


def _quantize_to_fp4(x: torch.Tensor) -> torch.Tensor:
    """Snap each element of `x` to the nearest FP4 E2M1 level.

    Uses `torch.bucketize` against precomputed midpoint boundaries (14 values
    for 15 levels). Equivalent to the argmin-based version but with O(log 15)
    per element instead of computing all 15 distances, and without the
    (..., 15) intermediate tensor. The midpoints are exactly representable
    so the result is bit-identical to the argmin path.
    """
    levels = _get_fp4_levels(x.device, x.dtype)
    boundaries = _get_fp4_boundaries(x.device, x.dtype)
    indices = torch.bucketize(x, boundaries)
    return levels[indices]


# Candidate scale-factor multipliers c such that scale = c * absmax. The
# synthetic analysis (rotated-unit-vector Beta distribution at d=256, FP4 E2M1
# codebook) found the MSE-optimal c is approximately 0.156. The default
# heuristic uses c = 1/6 ≈ 0.167 (so the largest value maps to the FP4 max
# of 6). Real K activations may have a different per-group optimum, so the
# line-search pass evaluates several candidates and picks the lowest-MSE
# scale per group.
_OPT_SCALE_C_CANDIDATES = (0.130, 0.140, 0.150, 0.156, 0.165, 0.175, 0.185)

# Fast 3-candidate variant for the speedup test. Biased toward higher c since
# the I1/I2 data showed real K activations have heavier tails than synthetic
# Beta (the synthetic-derived c=0.156 lost to absmax/6's c=0.167). Spans the
# range with three samples that cover the empirical sweet spot.
_OPT_SCALE_C_CANDIDATES_FAST = (0.150, 0.167, 0.185)

# Two-scale candidate grids: one c per "inner" FP4 magnitude group (|level|
# in {0, 0.5, 1, 1.5}, exponent MSB == 0) and one for "outer" ({2, 3, 4, 6},
# exponent MSB == 1). 3x3 = 9 pairs evaluated per group. Same range as the
# fast 3-candidate single-scale grid; the 0.165 mode is included as the
# empirical sweet spot. The bit-toggle interpretation: at decode time, pick
# scale = exp_msb ? c_outer * absmax : c_inner * absmax (one cmov).
_OPT_SCALE_TWO_C_INNER = (0.150, 0.165, 0.185)
_OPT_SCALE_TWO_C_OUTER = (0.150, 0.165, 0.185)


def _per_group_optimal_scale(
    target_g: torch.Tensor,
    absmax: torch.Tensor,
    safe_absmax: torch.Tensor,
    wdt: torch.dtype,
    candidates: tuple[float, ...] = _OPT_SCALE_C_CANDIDATES,
    layer_tag: str = "",
) -> torch.Tensor:
    """Return per-group FP16-snapped scale that minimizes group MSE among
    a fixed grid of c values. Loops over candidates in Python (fixed length,
    cudagraph-safe) so we avoid the (..., N_candidates, ..., 15) memory blow-up
    of a fully-vectorized search.

    Args:
      target_g:    (..., G, group_size) values to be quantized.
      absmax:      (..., G, 1) per-group absmax (unused except for zero-mask).
      safe_absmax: (..., G, 1) absmax with zero replaced by 1.
      wdt:         working dtype (fp32 or fp64).
      candidates:  c values to evaluate. Default _OPT_SCALE_C_CANDIDATES (7 vals);
                   pass _OPT_SCALE_C_CANDIDATES_FAST for the 3-candidate variant.

    Returns:
      best_scale:  (..., G, 1) scale tensor (FP16-snapped, cast back to wdt),
                   ready for use as `target_g / best_scale`.
    """
    is_zero = absmax == 0
    best_scale: torch.Tensor | None = None
    best_mse: torch.Tensor | None = None
    best_idx: torch.Tensor | None = None  # only used when histogram logging is on
    track_hist = (
        (_OPT_SCALE_HIST_ENABLED and not _OPT_SCALE_HIST_DUMPED)
        or (_PER_COORD_HIST_ENABLED and not _PER_COORD_HIST_DUMPED)
        or (_AMAX_BIT_HIST_ENABLED and not _AMAX_BIT_HIST_DUMPED)
    )
    track_bit_mse = _AMAX_BIT_MSE_ENABLED and not _AMAX_BIT_MSE_DUMPED
    track_quarter_mse = (
        _AMAX_QUARTER_MSE_ENABLED and not _AMAX_QUARTER_MSE_DUMPED
    )
    all_mse: list[torch.Tensor] | None = (
        [] if (track_bit_mse or track_quarter_mse) else None
    )
    for i, c in enumerate(candidates):
        scale = (safe_absmax * c).to(torch.float16).to(wdt)
        scale = torch.where(is_zero, torch.ones_like(scale), scale)
        q = _quantize_to_fp4(target_g / scale) * scale
        mse = ((q - target_g) ** 2).mean(dim=-1, keepdim=True)
        if all_mse is not None:
            all_mse.append(mse)
        if best_scale is None:
            best_scale = scale
            best_mse = mse
            if track_hist:
                best_idx = torch.zeros_like(mse, dtype=torch.long)
        else:
            better = mse < best_mse
            best_scale = torch.where(better, scale, best_scale)
            best_mse = torch.where(better, mse, best_mse)
            if track_hist:
                best_idx = torch.where(
                    better, torch.full_like(best_idx, i), best_idx
                )
    if track_hist and best_idx is not None:
        if _OPT_SCALE_HIST_ENABLED and not _OPT_SCALE_HIST_DUMPED:
            _maybe_log_c_picks(best_idx, candidates)
        if _PER_COORD_HIST_ENABLED and not _PER_COORD_HIST_DUMPED:
            _maybe_log_c_picks_per_coord(best_idx, candidates, layer_tag)
        if _AMAX_BIT_HIST_ENABLED and not _AMAX_BIT_HIST_DUMPED:
            _maybe_log_amax_bit_c_picks(best_idx, candidates, safe_absmax)
    if track_bit_mse and all_mse is not None:
        _maybe_log_amax_bit_mse(all_mse, candidates, safe_absmax)
    if track_quarter_mse and all_mse is not None:
        _maybe_log_amax_quarter_mse(all_mse, candidates, safe_absmax)
    return best_scale


# Cached centroid + boundary tables for each (c_in, c_out) pair, keyed by
# (device, dtype, c_in, c_out). Each entry is (sorted_centroids, boundaries)
# in *normalized* units (multiply by per-group absmax to use). Built lazily
# on first call so cudagraph capture sees no host->device alloc.
_TWO_SCALE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

# Cache for the 8-scale (per-magnitude) const variant. Keyed by (device,
# dtype, c_05, c_1, c_15, c_2, c_3, c_4, c_6); the global constants are
# fixed for a session, so the cache typically holds one entry per device+dtype.
_NSCALE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _n_scale_const_centroids_and_bounds(
    device: torch.device, dtype: torch.dtype,
    c_05: float = _NSCALE_C_05, c_1: float = _NSCALE_C_1,
    c_15: float = _NSCALE_C_15, c_2: float = _NSCALE_C_2,
    c_3: float = _NSCALE_C_3, c_4: float = _NSCALE_C_4,
    c_6: float = _NSCALE_C_6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sorted_centroids, boundaries) for the 8-scale per-magnitude
    constant variant. centroid_k = level_k * c_|level_k| in absmax-normalized
    units (multiply by per-group absmax at runtime).

    The 7 c values map to FP4 |magnitude| ∈ {0.5, 1, 1.5, 2, 3, 4, 6}; the
    |0|=0 codepoint stays at 0 regardless of c_0 (degenerate, omitted). For
    monotonic centroids we need the c values to be ordered such that
    |level_k| * c_|level_k| is monotonic in |level_k|. The optimizer-fit
    defaults satisfy this; user-overridden constants might not (in which
    case round-to-nearest will skip unreachable codepoints — same caveat
    as the two-scale variant).
    """
    key = (str(device), dtype, float(c_05), float(c_1), float(c_15),
           float(c_2), float(c_3), float(c_4), float(c_6))
    cached = _NSCALE_CACHE.get(key)
    if cached is not None:
        return cached
    # Build per-magnitude scale lookup keyed by FP4 absolute magnitude.
    # FP4_ABS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    levels = _get_fp4_levels(device, dtype)
    abs_levels = levels.abs()
    # For each level, pick the matching c (magnitude 0 has zero leverage).
    scale_per_level = torch.zeros_like(levels)
    scale_per_level = torch.where(abs_levels == 0.5, c_05, scale_per_level)
    scale_per_level = torch.where(abs_levels == 1.0, c_1, scale_per_level)
    scale_per_level = torch.where(abs_levels == 1.5, c_15, scale_per_level)
    scale_per_level = torch.where(abs_levels == 2.0, c_2, scale_per_level)
    scale_per_level = torch.where(abs_levels == 3.0, c_3, scale_per_level)
    scale_per_level = torch.where(abs_levels == 4.0, c_4, scale_per_level)
    scale_per_level = torch.where(abs_levels == 6.0, c_6, scale_per_level)
    centroids = levels * scale_per_level
    sorted_idx = torch.argsort(centroids)
    centroids_sorted = centroids[sorted_idx].contiguous()
    bounds = ((centroids_sorted[:-1] + centroids_sorted[1:]) / 2).contiguous()
    _NSCALE_CACHE[key] = (centroids_sorted, bounds)
    return centroids_sorted, bounds


def _per_group_n_scale_const(
    target_g: torch.Tensor,
    absmax: torch.Tensor,
    safe_absmax: torch.Tensor,
) -> torch.Tensor:
    """8-scale (per-magnitude) FP4 dequant with fixed global constants.

    Reconstruction: pick the FP4 codepoint whose `level * c_|level| * absmax`
    is closest to the input value. Per-group cost: one bucketize against 14
    boundary thresholds (= O(log 15) per element with no Python loop), one
    gather, one multiply by absmax. No line search, no per-block storage
    beyond absmax."""
    is_zero = absmax == 0
    cents_sorted, bounds = _n_scale_const_centroids_and_bounds(
        target_g.device, target_g.dtype,
    )
    target_norm = target_g / safe_absmax
    bin_idx = torch.bucketize(target_norm, bounds)
    recon_norm = cents_sorted[bin_idx]
    recon = recon_norm * safe_absmax
    return torch.where(is_zero, torch.zeros_like(recon), recon)


# Cache for LMpb sign-symmetric 16-centroid table.
_LMPB_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _lmpb_const_centroids_and_bounds(
    device: torch.device, dtype: torch.dtype,
    m1: float = _LMPB_M_1, m2: float = _LMPB_M_2, m3: float = _LMPB_M_3,
    m4: float = _LMPB_M_4, m5: float = _LMPB_M_5, m6: float = _LMPB_M_6,
    m7: float = _LMPB_M_7, m8: float = _LMPB_M_8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sorted_centroids, boundaries) for LMpb in absmax-normalized
    units. 16 centroids = ±m_1, ±m_2, ..., ±m_8 (sign-symmetric).

    Unlike nScale, the centroids do NOT have to lie on FP4 codepoint
    multiples — they're freely placed by Lloyd-Max-on-per-block-absmax.
    No FP4-zero anchor (the smallest centroid pair sits at ±m_1, not at 0)."""
    key = (str(device), dtype, float(m1), float(m2), float(m3), float(m4),
           float(m5), float(m6), float(m7), float(m8))
    cached = _LMPB_CACHE.get(key)
    if cached is not None:
        return cached
    pos = torch.tensor([m1, m2, m3, m4, m5, m6, m7, m8],
                       device=device, dtype=dtype)
    centroids = torch.cat([-pos.flip(0), pos]).contiguous()  # 16, sorted ascending
    bounds = ((centroids[:-1] + centroids[1:]) / 2).contiguous()
    _LMPB_CACHE[key] = (centroids, bounds)
    return centroids, bounds


def _per_group_lmpb_const(
    target_g: torch.Tensor,
    absmax: torch.Tensor,
    safe_absmax: torch.Tensor,
) -> torch.Tensor:
    """LMpb dequant: 16 unconstrained centroids (sign-symmetric), per-block
    absmax adaptation. Functionally equivalent to TQ-Lloyd-Max but with
    per-block absmax instead of per-token L2 norm.

    Per-group cost: same as nScale — one bucketize against 15 sorted
    boundaries, one gather, one multiply by absmax. The fitted centroid
    set is unconstrained (not bound to FP4 codepoints), giving slightly
    better MSE than nScale's constrained per-magnitude form."""
    is_zero = absmax == 0
    cents_sorted, bounds = _lmpb_const_centroids_and_bounds(
        target_g.device, target_g.dtype,
    )
    target_norm = target_g / safe_absmax
    bin_idx = torch.bucketize(target_norm, bounds)
    recon_norm = cents_sorted[bin_idx]
    recon = recon_norm * safe_absmax
    return torch.where(is_zero, torch.zeros_like(recon), recon)


def _two_scale_centroids_and_bounds(
    c_in: float, c_out: float, device: torch.device, dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sorted_centroids, boundaries) for the (c_in, c_out) pair, both
    in absmax-normalized units. Centroids = level * (c_in if |level| <= 1.5
    else c_out); boundaries = midpoints between consecutive sorted centroids.

    Cells correspond to the bit pattern: signed level * (c_in or c_out) per
    exp_msb. As long as c_in <= 4/3 * c_out, the level→centroid map is
    monotonic and bucketize on `boundaries` produces the correct level index
    for round-to-nearest. We don't enforce the monotonicity explicitly here
    — degenerate pairs would just collapse adjacent cells, which the line
    search will simply rank below better pairs."""
    key = (str(device), dtype, float(c_in), float(c_out))
    cached = _TWO_SCALE_CACHE.get(key)
    if cached is not None:
        return cached
    levels = _get_fp4_levels(device, dtype)
    is_inner = levels.abs() <= 1.5
    scale_per_level = torch.where(
        is_inner,
        torch.full_like(levels, c_in),
        torch.full_like(levels, c_out),
    )
    centroids = levels * scale_per_level
    sorted_idx = torch.argsort(centroids)
    centroids_sorted = centroids[sorted_idx].contiguous()
    bounds = ((centroids_sorted[:-1] + centroids_sorted[1:]) / 2).contiguous()
    _TWO_SCALE_CACHE[key] = (centroids_sorted, bounds)
    return centroids_sorted, bounds


def _per_group_optimal_two_scale(
    target_g: torch.Tensor,
    absmax: torch.Tensor,
    safe_absmax: torch.Tensor,
    wdt: torch.dtype,
    candidates_in: tuple[float, ...] = _OPT_SCALE_TWO_C_INNER,
    candidates_out: tuple[float, ...] = _OPT_SCALE_TWO_C_OUTER,
    layer_tag: str = "",
) -> torch.Tensor:
    """Two-scale FP4 dequant: sweep (c_in, c_out) pairs, pick min-MSE per group.

    For each pair (c_in, c_out):
      1. Build sorted centroid set: signed level * (c_in if |level| <= 1.5
         else c_out). 15 centroids in absmax-normalized units.
      2. Normalize target by per-group absmax, bucketize, gather centroid.
      3. Compute per-group MSE.
    Pick pair with min MSE per group; return its reconstruction.

    Returns the final reconstruction `q` (same shape as target_g). Caller
    multiplies back by the per-token L2 norm if normfold is on.

    Histogram logging (if enabled): records pair-pick choice per
    (layer_tag, kv_head, group_within_head) coordinate."""
    is_zero = absmax == 0
    target_norm = target_g / safe_absmax  # (..., G, group_size) in [-1, 1]

    pairs = tuple((float(ci), float(co))
                  for ci in candidates_in
                  for co in candidates_out)

    track_hist = _TWO_SCALE_HIST_ENABLED and not _TWO_SCALE_HIST_DUMPED

    best_recon: torch.Tensor | None = None
    best_mse: torch.Tensor | None = None
    best_idx: torch.Tensor | None = None
    for i_pair, (c_in, c_out) in enumerate(pairs):
        cents_sorted, bounds = _two_scale_centroids_and_bounds(
            c_in, c_out, target_g.device, target_g.dtype,
        )
        bin_idx = torch.bucketize(target_norm, bounds)
        recon_norm = cents_sorted[bin_idx]
        recon = recon_norm * safe_absmax
        # Force zero groups to zero (matches single-scale path).
        recon = torch.where(is_zero, torch.zeros_like(recon), recon)
        mse = ((recon - target_g) ** 2).mean(dim=-1, keepdim=True)
        if best_recon is None:
            best_recon = recon
            best_mse = mse
            if track_hist:
                best_idx = torch.zeros_like(mse, dtype=torch.long)
        else:
            better = mse < best_mse
            best_recon = torch.where(better, recon, best_recon)
            best_mse = torch.where(better, mse, best_mse)
            if track_hist:
                best_idx = torch.where(
                    better, torch.full_like(best_idx, i_pair), best_idx
                )
    if track_hist and best_idx is not None:
        _maybe_log_two_scale_picks_per_coord(best_idx, pairs, layer_tag)
    return best_recon


def fp4_fp16_perblock_quantize_dequant(
    x: torch.Tensor,
    group_size: int = 32,
    rotate: bool = True,
    do_normfold: bool = True,
    use_optimal_scale: bool = False,
    do_norm_correction: bool = False,
    use_ue8m0_scale: bool = False,
    use_constant_optimal_c: bool = False,
    use_optimal_scale_fast: bool = False,
    use_aiter_scale: bool = False,
    use_optimal_two_scale: bool = False,
    use_amax_bit_c: bool = False,
    use_n_scale_const: bool = False,
    use_lmpb_const: bool = False,
    layer_tag: str = "",
) -> torch.Tensor:
    """FP4 E2M1 + FP16 per-block scale + (optional) Hadamard rotation +
    (optional) per-token L2 norm fold. Operates on the last axis.

    Requires x.shape[-1] % group_size == 0.

    Ablation toggles:
      rotate=False:      skip Hadamard rotation; quantize in original basis.
      do_normfold=False: skip per-token L2 normalize/restore; per-group
                         absmax is computed directly on the (rotated or
                         unrotated) values.
      use_optimal_scale: per-group line search for MSE-optimal scale instead
                         of the absmax/6 heuristic. Closes ~half the synthetic
                         FP4+FP16 quality gap (per FP4_CALIBRATED_SCALE_PROPOSAL
                         §"Open Question 1") at ~7x the snap cost.
      do_norm_correction: post-quant NC step. After dequant + (optional)
                         normfold, force the reconstructed vector's norm to
                         equal the original input norm. Distinct from normfold:
                         normfold scales the unit-vector quantization output
                         by ||K_orig||; NC additionally divides out ||Q(u)||
                         (which deviates from 1 at 4-bit precision).
      use_ue8m0_scale:   snap the per-block scale to a power of 2 (UE8M0
                         encoding) instead of FP16. Same precision as MXFP4's
                         per-block scale (0 mantissa bits). Lets us isolate
                         "MXFP4 codebook with TQ-style rot+fold machinery" —
                         tests whether MXFP4's K disaster is caused by UE8M0
                         specifically or by lacking rot+fold. Mutually
                         exclusive with use_optimal_scale.
      use_constant_optimal_c: use the synthetic-derived constant c ≈ 0.156
                         (`s = absmax / FP4_MAX_CONST_OPT_C`) instead of the
                         absmax/6 heuristic. Free at runtime; tests whether
                         the per-group line search in `use_optimal_scale` is
                         needed or whether a global constant captures most
                         of the benefit. Mutually exclusive with the others.
      use_optimal_scale_fast: same as use_optimal_scale but with a smaller
                         3-candidate grid biased toward higher c (where the
                         empirical sweet spot lives per the I-batch results).
                         ~57% less per-call compute than the full 7-candidate
                         line search. Mutually exclusive with use_optimal_scale.
      use_aiter_scale:   match the AMD aiter Triton kernel's exact UE8M0 scale
                         strategy: round amax to a 1-mantissa-bit float (round
                         half-up at log2(1.75) ≈ 0.807), then scale =
                         2^(floor(log2(rounded))-2). Targets scaled_amax in
                         [4, 7) instead of our (3, 6], gaining ~2x near-zero
                         resolution at the cost of clipping outliers in roughly
                         a third of groups (those with amax in (1.5, 1.75)·2^e
                         etc.). Mutually exclusive with the other scale flags.
      use_optimal_two_scale: per-group line search over (c_in, c_out) pairs.
                         Centroids are level * c_in (|level| <= 1.5) or
                         level * c_out (|level| >= 2). Bit-toggled dequant
                         (one cmov on the FP4 exponent MSB). Stores 2 FP16
                         scales per group (+1 byte/group vs single-scale at
                         FP16). Mutually exclusive with the other scale flags.
      use_n_scale_const:  8-scale per-magnitude FP4 with FIXED global
                         constants (no line search, no per-block storage).
                         Centroids = level * c_|level| * absmax with 7 free
                         globals (one per FP4 magnitude {0.5, 1, 1.5, 2, 3,
                         4, 6}). Defaults are synthetic Lloyd-iterative MSE-
                         optimal fit; override via FP4FP16_NSCALE_C_* env
                         vars. On synthetic this beats Lloyd-Max by +0.13
                         ENOB at d=64 (per fp4_n_scale_results.json).
                         Mutually exclusive with the other scale flags.
      use_lmpb_const:     LMpb (Lloyd-Max with per-block absmax). 16 sign-
                         symmetric unconstrained centroids (= 8 free
                         positive magnitudes), fit by Lloyd-iterative on
                         per-block-absmax-normalized rotated-unit-vector
                         samples. Equivalent to TQ-Lloyd-Max with per-block
                         absmax adaptation instead of per-token L2 norm.
                         Strictly more expressive than use_n_scale_const
                         (no FP4-zero anchor, free centroid placement).
                         Synthetic: +0.23 ENOB vs Lloyd-Max-no-per-block at
                         d=64 (~+0.10 ENOB above nScale). Override defaults
                         via FP4FP16_LMPB_M_* env vars. Mutually exclusive.
    """
    assert sum([use_optimal_scale, use_ue8m0_scale, use_constant_optimal_c,
                use_optimal_scale_fast, use_aiter_scale,
                use_optimal_two_scale, use_amax_bit_c,
                use_n_scale_const, use_lmpb_const]) <= 1, (
        "use_optimal_scale, use_ue8m0_scale, use_constant_optimal_c, "
        "use_optimal_scale_fast, use_aiter_scale, use_optimal_two_scale, "
        "use_amax_bit_c, use_n_scale_const, use_lmpb_const are mutually exclusive"
    )
    orig_shape = x.shape
    orig_dtype = x.dtype
    D = orig_shape[-1]
    assert D % group_size == 0, f"D={D} not divisible by group_size={group_size}"
    G = D // group_size

    # float32 work dtype is sufficient for fp16/bf16 KV; preserve fp64 for tests.
    wdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xw = x.to(wdt)

    # NC needs the original (rotated, pre-normfold) per-token norm so we can
    # rescale the reconstructed vector to match it. Capture before any norm
    # math runs.
    if do_norm_correction:
        nc_target_norm = xw.norm(dim=-1, keepdim=True)
        nc_safe_target = torch.where(
            nc_target_norm == 0, torch.ones_like(nc_target_norm), nc_target_norm
        )

    # Step 1: rotation on last dim. Default = Sylvester Hadamard (symmetric,
    # so H @ H = I; inverse is itself). When TQ_LEARNED_K_R_PATH is set and
    # the current layer is in TQ_LEARNED_K_R_LAYERS, replace H with the
    # learned R for this K call. R is orthogonal (R @ R.T = I) but generally
    # not symmetric. The variable is still named `H` so the dequant step
    # below (snapped @ H, which is the inverse rotation for any orthogonal R
    # regardless of symmetry) works unchanged.
    if rotate:
        H = _rotation_matrix(D, x.device, wdt, layer_tag)
        xw = xw @ H.T

    # Step 2 (optional): per-token L2 norm fold.
    if do_normfold:
        norm = xw.norm(dim=-1, keepdim=True)
        safe_norm = torch.where(norm == 0, torch.ones_like(norm), norm)
        target = xw / safe_norm
    else:
        target = xw

    # Step 3: per-group FP4 snap with FP16 per-block scale.
    target_g = target.reshape(*orig_shape[:-1], G, group_size)
    absmax = target_g.abs().amax(dim=-1, keepdim=True)
    safe_absmax = torch.where(absmax == 0, torch.ones_like(absmax), absmax)
    if use_optimal_two_scale:
        # Two-scale path: produces the full reconstruction directly (no
        # single `scale` to thread through `_quantize_to_fp4`). Centroids
        # depend on (c_in, c_out) per group, picked by line search.
        snapped_g = _per_group_optimal_two_scale(
            target_g, absmax, safe_absmax, wdt, layer_tag=layer_tag,
        )
        snapped = snapped_g.reshape(*orig_shape)
    elif use_n_scale_const:
        # 8-scale per-magnitude path with FIXED global constants. Like the
        # two-scale path, this produces snapped directly (no single `scale`).
        snapped_g = _per_group_n_scale_const(
            target_g, absmax, safe_absmax,
        )
        snapped = snapped_g.reshape(*orig_shape)
    elif use_lmpb_const:
        # LMpb path: 16-centroid unconstrained Lloyd-Max + per-block absmax.
        # Same dequant structure as nScale; only the centroid set differs.
        snapped_g = _per_group_lmpb_const(
            target_g, absmax, safe_absmax,
        )
        snapped = snapped_g.reshape(*orig_shape)
    elif use_optimal_scale:
        scale = _per_group_optimal_scale(
            target_g, absmax, safe_absmax, wdt, layer_tag=layer_tag,
        )
    elif use_optimal_scale_fast:
        scale = _per_group_optimal_scale(
            target_g, absmax, safe_absmax, wdt,
            candidates=_OPT_SCALE_C_CANDIDATES_FAST,
            layer_tag=layer_tag,
        )
    elif use_ue8m0_scale:
        # MXFP4-style UE8M0 power-of-two scale: 2 ** ceil(log2(absmax / FP4_MAX)).
        # Same encoding as standard MXFP4 (0 mantissa bits in scale).
        E = torch.ceil(torch.log2(safe_absmax / FP4_MAX))
        E = torch.where(absmax == 0, torch.zeros_like(E), E)
        scale = torch.exp2(E)
    elif use_aiter_scale:
        # AMD aiter kernel's UE8M0 strategy. The Triton kernel rounds amax to
        # a 1-mantissa-bit float via `(bits + 0x200000) & 0xFF800000`, which
        # rounds half-up at the log2(1.75)=0.807 threshold within each octave.
        # The scale only depends on the rounded exponent, so the threshold
        # boundary is amax >= 1.75 * 2^floor(log2(amax)).
        log_amax = torch.log2(safe_absmax)
        floor_log = log_amax.floor()
        round_up = (log_amax - floor_log) >= 0.8073549254485  # log2(1.75)
        E = floor_log + round_up.to(floor_log.dtype) - 2
        E = torch.where(absmax == 0, torch.zeros_like(E), E)
        scale = torch.exp2(E)
    elif use_constant_optimal_c:
        # Synthetic-derived constant c ≈ 0.156: s = absmax * 0.156 instead of
        # absmax / 6. Free runtime cost; tests if line search is needed or if
        # one global constant captures the benefit.
        scale = (safe_absmax / FP4_MAX_CONST_OPT_C).to(torch.float16).to(wdt)
        scale = torch.where(absmax == 0, torch.ones_like(scale), scale)
    elif use_amax_bit_c:
        # 2-c amax-bit heuristic: pick c from {c_low, c_high} based on which
        # half of the octave absmax falls in. Cost: 1 bit-test + 1 cmov vs
        # const-c. Defaults from K + uniform-int4 V calibration:
        #   bit_22 == 0 (absmax in [2^k, 1.5*2^k)) -> c_low = 0.165
        #   bit_22 == 1 (absmax in [1.5*2^k, 2^(k+1))) -> c_high = 0.156
        # Bit test in pure float (cudagraph-safe): (log2(amax) - floor) >= log2(1.5).
        log_amax = torch.log2(safe_absmax)
        upper_half = (log_amax - log_amax.floor()) >= 0.5849625007211562
        c_per_group = torch.where(
            upper_half,
            torch.full_like(safe_absmax, _AMAX_BIT_C_HIGH),
            torch.full_like(safe_absmax, _AMAX_BIT_C_LOW),
        )
        scale = (safe_absmax * c_per_group).to(torch.float16).to(wdt)
        scale = torch.where(absmax == 0, torch.ones_like(scale), scale)
    else:
        # FP16 per-block scale (absmax / FP4_MAX), cast to fp16 then back to wdt.
        scale = (safe_absmax / FP4_MAX).to(torch.float16).to(wdt)
        # Zero groups have absmax==0; force scale to a benign value (output is 0).
        scale = torch.where(absmax == 0, torch.ones_like(scale), scale)
    # The two-scale, n-scale-const, and lmpb-const paths produce `snapped`
    # inside their branches (no single `scale` exists). All other paths
    # produce `scale`; finalize the snap with standard FP4 quant + dequant.
    if not (use_optimal_two_scale or use_n_scale_const or use_lmpb_const):
        v = _quantize_to_fp4(target_g / scale)
        snapped_g = v * scale
        snapped = snapped_g.reshape(*orig_shape)
        # Optional: closed-form independent c_in* / c_out* logging. Hooked
        # after the standard quant produces codes `v`. Used only as a
        # research diagnostic — answers "do inner and outer want different
        # scales?" without the joint-grid confound. Off by default.
        if (_INDEPENDENT_TWO_SCALE_HIST_ENABLED
                and not _INDEPENDENT_TWO_SCALE_DUMPED):
            _maybe_log_independent_two_scale(
                target_g, safe_absmax, v, layer_tag,
            )

    # Step 4 (optional): restore per-token magnitude.
    if do_normfold:
        snapped = snapped * safe_norm

    # Step 5 (optional): NC. Force reconstructed-vector norm to equal the
    # pre-quantization norm. Done before the inverse rotation so we measure
    # the norm in the same basis as nc_target_norm.
    if do_norm_correction:
        actual_norm = snapped.norm(dim=-1, keepdim=True)
        safe_actual = torch.where(
            actual_norm == 0, torch.ones_like(actual_norm), actual_norm
        )
        snapped = snapped * (nc_safe_target / safe_actual)

    # Step 6: inverse Hadamard. For normalized Sylvester H, H is symmetric
    # and orthogonal so H^{-1} = H (and = H.T).
    if rotate:
        snapped = snapped @ H

    return snapped.to(orig_dtype)
