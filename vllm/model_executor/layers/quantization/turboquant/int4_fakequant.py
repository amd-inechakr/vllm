# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plain per-token uniform min/max int4 fakequant.

Diagnostic primitive used to test whether the K-side hook in
unified_kv_cache_update is structurally correct. Mirrors the V-side
uniform 16-bin scheme TurboQuant uses (which already does fine at the
V slot) — no rotation, no normfold, no codebook.
"""
import torch


def int4_per_token_quantize_dequant(x: torch.Tensor) -> torch.Tensor:
    """Per-token uniform int4 round-trip on the last axis.

    16 bins, scale = (max - min) / 15. Equivalent to TQ's V-side
    uniform scalar quantizer.
    """
    work_dtype = (
        x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    )
    xw = x.to(work_dtype)
    xmin = xw.amin(dim=-1, keepdim=True)
    xmax = xw.amax(dim=-1, keepdim=True)
    step = (xmax - xmin) / 15.0
    safe_step = torch.where(step == 0, torch.ones_like(step), step)
    idx = torch.round((xw - xmin) / safe_step).clamp(0, 15)
    return (idx * step + xmin).to(x.dtype)


def int4_per_channel_quantize_dequant(x: torch.Tensor) -> torch.Tensor:
    """Per-channel signed-int4 round-trip on the last axis.

    For each coordinate of the last axis ("channel"), computes an absmax
    across all leading axes (tokens) and uses that as the per-channel scale.
    15-level signed quantization to {-7..7}, scale = absmax / 7.

    NOTE: this works correctly during prefill (many tokens contribute to
    the per-channel absmax). During decode (single new token), the per-
    channel absmax has only one sample, so the quantizer reduces to
    identity (perfect reconstruction). This makes the variant an UPPER
    BOUND on per-channel V quality — a production implementation would
    use a calibrated or running per-channel scale instead.
    """
    work_dtype = (
        x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    )
    xw = x.to(work_dtype)
    n_channels = xw.shape[-1]
    flat = xw.reshape(-1, n_channels)
    chan_absmax = flat.abs().amax(dim=0)
    scale = chan_absmax / 7.0
    safe_scale = torch.where(
        scale == 0, torch.ones_like(scale), scale
    )
    idx = torch.round(flat / safe_scale).clamp(-7, 7)
    out = (idx * scale).reshape(xw.shape)
    return out.to(x.dtype)
