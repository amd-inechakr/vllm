# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Production-style TQ-Lloyd K/V fakequant.

Mirrors the production turboquant_4bit_nc K-side algorithm (Hadamard rotation +
per-token L2 normfold + 16 fixed Lloyd centroids fit for N(0, 1/d)) but is
configurable: rotation can be disabled.

Centroids: from `solve_lloyd_max(d, bits=4)`. 16 free centroids, fit assuming
the input lies on the unit sphere (so each component is roughly N(0, 1/d)).

Pipeline per (token-)vector x of dim d:
    if rotate:    y = H @ x          # Hadamard
    else:         y = x
    if normfold:  z = y / ||y||_2    # unit-norm vector
                  recon = lloyd_centroid[argmin |z - c|] * ||y||_2
    else:         recon = lloyd_centroid[argmin |y - c|]

Used for the test "Lloyd LUT for both K and V, no rotation" — pair this on
both K and V dispatch hooks.
"""
from __future__ import annotations

import torch

from vllm.model_executor.layers.quantization.turboquant.centroids import (
    solve_lloyd_max,
)
from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
    _hadamard_matrix,  # noqa: F401  (kept for backward compat; _rotation_matrix wraps it)
    _rotation_matrix,
)


_TQ_LLOYD_CENT_CACHE: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_tq_lloyd_centroids_and_bounds(
    dim: int,
    bits: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (sorted_centroids, midpoint_bounds) for given dim+bits.

    16 centroids + 15 midpoint bounds for bits=4.
    """
    key = (dim, bits, str(device), dtype)
    cached = _TQ_LLOYD_CENT_CACHE.get(key)
    if cached is not None:
        return cached
    centroids, _ = solve_lloyd_max(d=dim, bits=bits)
    centroids = centroids.to(device=device, dtype=dtype).contiguous()
    bounds = ((centroids[:-1] + centroids[1:]) / 2).contiguous()
    _TQ_LLOYD_CENT_CACHE[key] = (centroids, bounds)
    return centroids, bounds


def tq_lloyd_perToken_quantize_dequant(
    x: torch.Tensor,
    rotate: bool = True,
    do_normfold: bool = True,
    layer_tag: str = "",
) -> torch.Tensor:
    """Production-style TQ-Lloyd K/V quantize-dequantize.

    Operates on the last axis (head_dim). All centroids come from
    `solve_lloyd_max(head_dim, 4)` and are calibrated for unit-norm
    Gaussian-rotated vectors. Normfold is the natural adaptation
    here; per-block absmax is intentionally NOT used (that's the
    LMpb path).
    """
    work_dtype = (
        x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    )
    work = x.to(work_dtype)
    head_dim = work.shape[-1]

    if rotate:
        # Picks up learned R if TQ_LEARNED_K_R_PATH + TQ_LEARNED_K_R_LAYERS
        # env vars are set and this layer_tag's index is in the learned-R set.
        # Otherwise returns the cached Sylvester Hadamard. For asymmetric
        # learned R, the inverse rotation `recon @ H` below is still correct
        # because `(work @ H.T) @ H = work @ I = work` for any orthogonal H.
        H = _rotation_matrix(head_dim, work.device, work_dtype, layer_tag)
        work = work @ H.T

    if do_normfold:
        norm = work.norm(dim=-1, keepdim=True)
        safe_norm = torch.where(
            norm == 0, torch.ones_like(norm), norm
        )
        work = work / safe_norm

    centroids, bounds = _get_tq_lloyd_centroids_and_bounds(
        head_dim, 4, work.device, work_dtype
    )
    idx = torch.bucketize(work, bounds)
    recon = centroids[idx]

    if do_normfold:
        recon = recon * safe_norm

    if rotate:
        recon = recon @ H

    return recon.to(x.dtype)
