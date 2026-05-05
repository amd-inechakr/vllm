# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import field
from typing import ClassVar, Literal

from pydantic import Field, SkipValidation, field_validator, model_validator

from vllm.config.utils import config
from vllm.logger import init_logger
from vllm.utils.torch_utils import (
    is_quantized_kv_cache,
    kv_cache_uses_per_token_head_scales,
)

logger = init_logger(__name__)

CacheDType = Literal[
    "auto",
    "float16",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
    "fp8_inc",
    "fp8_ds_mla",
    "turboquant_k8v4",
    "turboquant_4bit_nc",
    "turboquant_k3v4_nc",
    "turboquant_3bit_nc",
    # LMpb (Lloyd-Max per-block-absmax) packed cache via the v3 unified
    # attention kernel. 4-bit signed-magnitude payload + per-group fp16
    # absmax (G groups of 32). K rotates (Hadamard); V never rotates.
    # Requires VLLM_TQ_DECODE_V3=1 (v1/v2 do not implement the LMpb branch).
    "lmpb_g32_packed",
    # Standard fp16/bf16 KV cache, but K and V are snapped to an FP4 E2M1
    # grid with FP16 per-block scale (group_size=32) and a Hadamard
    # rotation + per-token L2 norm fold via a Python pre-write hook in
    # unified_kv_cache_update. No TurboQuant Triton kernels involved.
    "fp4fp16_g32_native",
    # K-only variant: fp4fp16_g32 hook on K, V passes through unchanged.
    "fp4fp16_g32_K_native",
    # K-only ablations (V untouched):
    #   noNormfold: rotate + per-group snap, but skip per-token L2 normfold.
    #   noRotation: per-token L2 normfold + per-group snap, no Hadamard.
    "fp4fp16_g32_K_noNormfold_native",
    "fp4fp16_g32_K_noRotation_native",
    # Combined: fp4fp16_g32 hook on K, MXFP4 (no rotation) hook on V.
    "fp4fp16g32K_mxfp4V_native",
    # MXFP4 (OCP, group_size=32, UE8M0 scale, FP4 E2M1 levels) hook on K only,
    # V passes through unchanged.
    "mxfp4_k_native",
    # MXFP4 V-only (P1.A): K passes through, V quantized via MXFP4 g=32.
    "mxfp4_v_native",
    # V-sweep (P2.B-F): K = fp4fp16_g32 with normfold, no rotation (the
    # K-only winner from the prior sweep). V varies. V hooks never apply
    # rotation or normfold — pure per-group quant on raw V.
    "fp4fp16K_noRot_uniformInt4V_native",
    "fp4fp16K_noRot_mxfp4V_native",
    "fp4fp16K_noRot_mxfp4Vg64_native",
    "fp4fp16K_noRot_fp4fp16Vg32_native",
    "fp4fp16K_noRot_fp4fp16Vg64_native",
    # Quality-experiment variants: same fp4fp16_g32 hook with rot+normfold,
    # but with one of two improvements that close part of the gap to TQ-t4nc
    # int4 on gpt-oss-20b GPQA (see FP4_KV_QUANT_GPQA_SWEEP.md Tests 1-2):
    #   _optScale: per-group line search for MSE-optimal scale (vs absmax/6).
    #   _NC:       post-quant norm correction (force ||K_recon|| = ||K_orig||).
    "fp4fp16_g32_K_optScale_native",
    "fp4fp16_g32_optScale_native",
    "fp4fp16_g32_K_NC_native",
    # Quality-experiment Part F:
    #   _optScale_noRotation: K+V both, no rotation, fold + optimal scale —
    #     isolates rotation's contribution when scale is already at optimum.
    #   mxfp4_K_fp16norm_native: K=MXFP4 + per-token FP16 norm hybrid (Part 3
    #     prediction at -0.20 ENOB), V=bf16 passthrough.
    "fp4fp16_g32_optScale_noRotation_native",
    "mxfp4_K_fp16norm_native",
    # Quality-experiment Part G:
    #   _optScale_uniformInt4V: K=FP4+FP16+rot+fold+optScale, V=uniform-int4
    #     (TQ V scheme). Tests if simpler V matches/beats elaborate V on the
    #     best K candidate.
    #   mxfp4K_rot_fold_native: MXFP4 codebook + UE8M0 scale + Hadamard
    #     rotation + L2 fold on K, V=bf16. Isolates "MXFP4 with TQ-style
    #     machinery" — tests if K disaster is UE8M0 itself or just lacking
    #     rot+fold.
    "fp4fp16_g32_K_optScale_uniformInt4V_native",
    # Production-handoff candidate: same as above but K uses global constant c
    # (FP4FP16_CONSTANT_C env var, default 0.156, set to 0.165 for empirical
    # mode) instead of runtime line search. Drops line search overhead since
    # 2a-bonus showed const c=0.165 ~ E2 within noise. V stays TQ uniform-int4.
    "fp4fp16_g32_K_constOpt_uniformInt4V_native",
    # Apples-to-apples LMpb K vs TQ-Lloyd K isolation: K=FP4+rot+fold with
    # 16-centroid sign-symmetric LMpb (Lloyd-Max with per-block absmax),
    # V=TQ uniform-int4 (per-token min/max, no rot, no codebook). Pairs with
    # `fp4fp16_g32_lmpb_native` to decompose K-side switch from V-side rewrite.
    "fp4fp16_g32_K_lmpb_uniformInt4V_native",
    # Same as above but K skips the per-token L2 normfold (test whether
    # per-block absmax + per-token normfold are redundant on whitened K).
    "fp4fp16_g32_K_lmpb_noNormfold_uniformInt4V_native",
    # Production TQ-Lloyd K (rot + per-token L2 fold + 16 Lloyd-Max centroids
    # fit for N(0, 1/d)) + production uniformInt4 V, all via fakequant. Honors
    # TQ_LEARNED_K_R_PATH + TQ_LEARNED_K_R_LAYERS env vars to swap Hadamard
    # for a learned R on indicated layers.
    "tq_lloyd_K_uniformInt4V_fakequant_native",
    # Full K+V LMpb but K skips per-token L2 normfold.
    "fp4fp16_g32_lmpb_noNormfold_native",
    # Full K+V LMpb, K skips normfold, V skips Hadamard rotation. The lean
    # kernel candidate: pure per-block absmax adaptation, no per-token math
    # on either side, no V-side rotation.
    "fp4fp16_g32_lmpb_noNormfold_noVRotation_native",
    # Full K+V LMpb, K AND V skip Hadamard rotation, K skips normfold. The
    # leanest possible kernel: no rotation anywhere, no per-token math, just
    # per-block absmax + register-resident Lloyd LUT.
    "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
    # Even leaner V: K=LMpb-noNormfold, V=INT4 uniform 15-level + per-block
    # absmax + constOpt c (NO Lloyd codebook table on V, NO V rotation,
    # NO V normfold). Tests whether the V-side Lloyd LUT is needed at all.
    "fp4fp16_g32_K_lmpb_noNormfold_V_int4PerBlock_noRot_native",
    # Per-channel V scaling test: V uses one absmax per head_dim coordinate
    # (computed across tokens in the current input). Upper-bound test, not
    # production-realistic — see int4_fakequant.py docstring.
    "fp4fp16_g32_K_lmpb_noNormfold_V_int4PerChannel_native",
    # FP4 native codepoints on V instead of Lloyd codebook: per-block absmax
    # × constOpt c with FP4 E2M1 codepoints. No LUT, just bit-math decode.
    "fp4fp16_g32_K_lmpb_noNormfold_V_fp4ConstOpt_noRot_native",
    # Production-style TQ-Lloyd K AND V: per-token L2 normfold + 16 fixed
    # Lloyd centroids (fit for N(0, 1/d)). Hadamard rotation DISABLED on
    # both sides. Tests whether the production algorithm works without rot.
    "fp4fp16_g32_KV_tqLloyd_perToken_noRot_native",
    # K = production TQ-Lloyd (rotation kept), V = TQ-Lloyd LUT (no rotation).
    # Isolates the V codebook upgrade alone — keep K unchanged, just swap
    # V's uniform-int4 for the Lloyd LUT, V un-rotated.
    "fp4fp16_g32_K_tqLloyd_rot_V_tqLloyd_noRot_native",
    # Production-mirror in fakequant form: K = TQ-Lloyd (rot + L2 norm + Lloyd
    # LUT), V = uniform-int4 per-token min/max. Matches `turboquant_4bit_nc`
    # exactly. With env TQ_FAKEQUANT_SKIP_DECODE=1, fakequant is bypassed for
    # pure-decode steps (used to isolate prefill vs decode quantization error).
    "fp4fp16_g32_K_tqLloyd_V_uniformInt4_native",
    # Amax-bit 2-c heuristic on K, V=TQ uniform-int4. Picks c from
    # {c_low=0.165, c_high=0.156} (env-configurable via FP4FP16_AMAX_BIT_C_LOW
    # /HIGH) based on whether absmax is in the lower/upper half of its
    # octave. Tests if a 1-bit test approximates the line search.
    "fp4fp16_g32_K_amaxBitC_uniformInt4V_native",
    "mxfp4K_rot_fold_native",
    # H1: K=MXFP4+rot+fold, V=MXFP4 plain (no rot, no fold). Production
    # candidate for MFMA-friendly path with V kept simple (matches mxfp4_v_native
    # convention which we showed costs only ~1.5pp on V-only).
    "mxfp4K_rot_fold_mxfp4V_native",
    # H2: K=MXFP4+rot+fold, V=MXFP4+rot+fold. Both sides full TQ-style
    # machinery on the MXFP4 codebook+UE8M0 scale. Tests if the F4/G2 finding
    # (MXFP4 ≈ FP4+FP16 within noise when both have rot+fold) compounds at K+V.
    "mxfp4KV_rot_fold_native",
    # Constant c=0.156 variants (synthetic-derived MSE-optimal constant scale,
    # free runtime cost). Tests if the per-group line search is necessary or
    # if a global constant captures most of the benefit.
    "fp4fp16_g32_K_constOpt_native",
    "fp4fp16_g32_constOpt_native",
    # Two-scale (bit-toggled inner/outer) variant. Per-block line search over
    # 9 (c_in, c_out) pairs from {0.150, 0.165, 0.185}^2. Stores 2 FP16
    # scales per group; +0.4 KiB/tok over single-scale FP4+FP16 at gpt-oss-20b.
    "fp4fp16_g32_K_twoScale_native",
    "fp4fp16_g32_twoScale_native",
    # Mixed: K uses single-c line search (existing E2 K-side), V uses 9-pair
    # two-scale line search. Tests V's off-diagonal preference in isolation
    # without the K-side dead weight (histogram showed K is single-scale
    # optimal, V wants c_in < c_out).
    "fp4fp16_g32_K_optScale_V_twoScale_native",
    # 8-scale per-magnitude FP4 with FIXED global constants (no line search,
    # no per-block storage beyond absmax). One scalar per FP4 magnitude
    # {0.5, 1, 1.5, 2, 3, 4, 6}; defaults from synthetic Lloyd-iterative
    # MSE-optimal fit (data/fp4_n_scale_results.json). On synthetic this
    # beats Lloyd-Max by +0.13 ENOB at d=64.
    "fp4fp16_g32_nScale_native",
    # Mixed: K uses single-c line search, V uses 8-scale per-magnitude const.
    # Conservative test isolating V's per-magnitude signal.
    "fp4fp16_g32_K_optScale_V_nScale_native",
    # LMpb: 16-centroid sign-symmetric Lloyd-Max + per-block absmax. Same
    # storage as nScale, more expressive (no FP4-zero anchor, free centroid
    # placement). Synthetic: +0.23 ENOB vs Lloyd-Max-no-per-block at d=64.
    "fp4fp16_g32_lmpb_native",
    "fp4fp16_g32_K_optScale_V_lmpb_native",
    # nScale at group_size=64 (vs default 32). Synthetic predicts +0 ENOB
    # vs Lloyd-Max (vs +0.13 ENOB at g=32) — slightly worse quality but
    # half the per-block scale storage. Tests if g=64 retains the model
    # accuracy win on real activations.
    "fp4fp16_g64_nScale_native",
    # NVFP4 (g=16, FP4 E2M1 + per-block E4M3 scale) variants. Production
    # NVFP4 native to NVIDIA Blackwell. We test both single-c (constOpt)
    # and 7-candidate line search variants. No FP32 per-tensor scale
    # (no-op for post-fold range).
    "nvfp4_g16_constOpt_native",
    "nvfp4_g16_optScale_native",
    # rocFP4 (g=16, FP4 E2M1 + per-block UE5M3 scale) variants. Same shape
    # as NVFP4 but unsigned 5e+3m FP8 scale instead of signed E4M3. Both
    # const and line-search modes. No per-tensor scale.
    "rocfp4_g16_constOpt_native",
    "rocfp4_g16_optScale_native",
    # INT4 (uniform 15-level signed) variants with the same rot+fold pipeline
    # as the FP4 variants. INT4 1-scale beats FP4 1-scale by ~0.09 ENOB
    # synthetic; INT4 8-scale matches FP4 8-scale.
    "int4_g32_constOpt_native",
    "int4_g32_nScale_native",
    # Speedup tests for the per-group line search (E2 = K+V optScale = 0.5297
    # at +49% wall-time over absmax/6).
    #   J1: K=absmax/6 + V=line-search. Skips K-side line search since E1≈B1
    #       showed K doesn't benefit. Halves the line-search compute.
    #   J2: K+V both with 3-candidate line search (instead of 7). Same
    #       strategy on both sides but ~57% less per-call compute.
    "fp4fp16_K_absmax6_V_optScale_native",
    "fp4fp16_g32_optScale_fast_native",
    # Aiter-kernel-equivalent UE8M0 scale (round amax to 1-mantissa-bit float,
    # scale = 2^(floor(log2(rounded))-2); targets scaled_amax in [4, 7) vs our
    # ceil(log2(amax/6)) which targets (3, 6]). Free runtime cost; tests
    # whether the kernel's native scale strategy is competitive with our
    # absmax/6 ceil scale on real K activations. The two strategies agree on
    # ~2/3 of groups; for the other ~1/3 (amax in (1.5, 1.75)·2^e etc.), aiter
    # clips one outlier in exchange for ~2x near-zero resolution.
    #   L1: K=MXFP4+rot+fold+aiter scale, V=bf16. Compare to mxfp4K_rot_fold_native
    #       (= 0.5107, identical pipeline except for the ceil scale).
    #   L2: K=MXFP4+rot+fold+aiter, V=MXFP4 plain+aiter (production-honest H1).
    #       Compare to mxfp4K_rot_fold_mxfp4V_native (= 0.4987 with ceil scale).
    #   L3: K+V both MXFP4+rot+fold+aiter (production-honest A3-with-aiter rule
    #       which is mathematically MXFP4 since aiter scale is power-of-2).
    #       Compare to mxfp4KV_rot_fold_native (= 0.4899 with ceil scale) and
    #       to fp4fp16_g32_native (= 0.4968 with FP16-precise absmax/6 scale).
    "mxfp4K_rot_fold_aiter_native",
    "mxfp4K_rot_fold_aiter_mxfp4V_aiter_native",
    "mxfp4KV_rot_fold_aiter_native",
    # L4: V-only aiter scale to isolate whether aiter is intrinsically bad for
    # V (compared to mxfp4_v_native = 0.5619 with ceil scale, -1.5 pp from bf16).
    "mxfp4V_aiter_native",
    # L5/L6: 2x2 corner cases to decompose the K-V interaction surfaced by
    # L1 (K-aiter alone fine), L4 (V-aiter alone fine), L2 (K+V both aiter
    # costs 5 pp). Tells us whether the destructive interaction needs BOTH
    # sides on aiter or just one specific side paired with the other on aiter.
    #   L5: K=MXFP4+rot+fold+aiter, V=MXFP4 plain+ceil. Compare to H1=0.4987.
    #   L6: K=MXFP4+rot+fold+ceil,  V=MXFP4 plain+aiter. Compare to H1=0.4987.
    "mxfp4_Kaiter_Vceil_native",
    "mxfp4_Kceil_Vaiter_native",
    "int8_per_token_head",
    "fp8_per_token_head",
    "nvfp4",
]
MambaDType = Literal["auto", "float32", "float16"]
MambaCacheMode = Literal["all", "align", "none"]
PrefixCachingHashAlgo = Literal["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"]
KVOffloadingBackend = Literal["native", "lmcache"]


@config
class CacheConfig:
    """Configuration for the KV cache."""

    DEFAULT_BLOCK_SIZE: ClassVar[int] = 16

    block_size: SkipValidation[int] = None  # type: ignore[assignment]
    """Size of a contiguous cache block in number of tokens.
    Accepts None (meaning "use default"). After construction, always int."""
    user_specified_block_size: bool = field(default=False, init=False)
    """Whether block_size was explicitly provided. Derived automatically."""
    user_specified_mamba_block_size: bool = field(default=False, init=False)
    """Whether mamba_block_size was explicitly provided. Derived automatically."""
    gpu_memory_utilization: float = Field(default=0.9, gt=0, le=1)
    """The fraction of GPU memory to be used for the model executor, which can
    range from 0 to 1. For example, a value of 0.5 would imply 50% GPU memory
    utilization. If unspecified, will use the default value of 0.9. This is a
    per-instance limit, and only applies to the current vLLM instance. It does
    not matter if you have another vLLM instance running on the same GPU. For
    example, if you have two vLLM instances running on the same GPU, you can
    set the GPU memory utilization to 0.5 for each instance."""
    cache_dtype: CacheDType = "auto"
    """Data type for kv cache storage. If "auto", will use model data type.
    CUDA 11.8+ supports fp8 (=fp8_e4m3) and fp8_e5m2. ROCm (AMD GPU) supports
    fp8 (=fp8_e4m3). Intel Gaudi (HPU) supports fp8 (using fp8_inc).
    Some models (namely DeepSeekV3.2) default to fp8, set to bfloat16 to use
    bfloat16 instead, this is an invalid option for models that do not default
    to fp8.
    """
    is_attention_free: bool = False
    """Whether the model is attention-free. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    num_gpu_blocks_override: int | None = None
    """Number of GPU blocks to use. This overrides the profiled `num_gpu_blocks`
    if specified. Does nothing if `None`. Used for testing preemption."""
    sliding_window: int | None = None
    """Sliding window size for the KV cache. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    enable_prefix_caching: bool = True
    """Whether to enable prefix caching."""
    prefix_caching_hash_algo: PrefixCachingHashAlgo = "sha256"
    """Set the hash algorithm for prefix caching:

    - "sha256" uses Pickle for object serialization before hashing. This is the current
      default, as SHA256 is the most secure choice to avoid potential hash collisions.
    - "sha256_cbor" provides a reproducible, cross-language compatible hash. It
      serializes objects using canonical CBOR and hashes them with SHA-256.
    - "xxhash" uses Pickle serialization with xxHash (128-bit) for faster,
      non-cryptographic hashing. Requires the optional ``xxhash`` package.
      IMPORTANT: Use of a hashing algorithm that is not considered  cryptographically
      secure theoretically increases the risk of hash collisions, which can cause
      undefined behavior or even leak private information in multi-tenant environments.
      Even if collisions are still very unlikely, it is important to consider your
      security risk tolerance against the performance benefits before turning this on.
    - "xxhash_cbor" combines canonical CBOR serialization with xxHash for
      reproducible hashing. Requires the optional ``xxhash`` package."""
    calculate_kv_scales: bool = False
    """Deprecated: This option is deprecated and will be removed in v0.19.
    It enables dynamic calculation of `k_scale` and `v_scale` when
    kv_cache_dtype is fp8. If `False`, the scales will be loaded from the model
    checkpoint if available. Otherwise, the scales will default to 1.0."""
    kv_cache_dtype_skip_layers: list[str] = field(default_factory=list)
    """Layer patterns to skip KV cache quantization. Accepts layer indices
    (e.g., '0', '2', '4') or attention type names (e.g., 'sliding_window')."""
    mamba_page_size_padded: int | None = None
    """ Optional override for mamba page size; used by hybrid mamba/attention
    models to ensure exact alignment with attention page size."""
    mamba_block_size: int | None = Field(default=None, gt=0)
    """Size of a contiguous cache block in number of tokens for mamba cache.
    Can be set only when prefix caching is enabled.
    Value must be a multiple of 8 to align with causal_conv1d kernel."""
    mamba_cache_dtype: MambaDType = "auto"
    """The data type to use for the Mamba cache (both the conv as well as the
    ssm state). If set to 'auto', the data type will be inferred from the model
    config."""
    mamba_ssm_cache_dtype: MambaDType = "auto"
    """The data type to use for the Mamba cache (ssm state only, conv state will
    still be controlled by mamba_cache_dtype). If set to 'auto', the data type
    for the ssm state will be determined by mamba_cache_dtype."""
    mamba_cache_mode: MambaCacheMode = "none"
    """The cache strategy for Mamba layers.
    - "none": set when prefix caching is disabled.
    - "all": cache the mamba state of all tokens at position i * block_size. This is
           the default behavior (for models that support it) when prefix caching is
           enabled.
    - "align": only cache the mamba state of the last token of each scheduler step and
           when the token is at position i * block_size.
    """

    # Will be set after profiling.
    num_gpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for GPU memory."""
    num_cpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for CPU memory."""

    kv_sharing_fast_prefill: bool = False
    """This feature is work in progress and no prefill optimization takes place
    with this flag enabled currently.

    In some KV sharing setups, e.g. YOCO (https://arxiv.org/abs/2405.05254),
    some layers can skip tokens corresponding to prefill. This flag enables
    attention metadata for eligible layers to be overridden with metadata
    necessary for implementing this optimization in some models (e.g. Gemma3n)
    """

    kv_cache_memory_bytes: int | None = None
    """Size of KV Cache per GPU in bytes. By default, this is set to None
    and vllm can automatically infer the kv cache size based on
    gpu_memory_utilization. However, users may want to manually specify
    the kv cache memory size. kv_cache_memory_bytes allows more fine-grain
    control of how much memory gets used when compared with using
    gpu_memory_utilization. Note that kv_cache_memory_bytes
    (when not-None) ignores gpu_memory_utilization"""

    kv_offloading_size: float | None = None
    """Size of the KV cache offloading buffer in GiB. When TP > 1, this is
    the total buffer size summed across all TP ranks. By default, this is set
    to None, which means no KV offloading is enabled. When set, vLLM will
    enable KV cache offloading to CPU using the kv_offloading_backend."""

    kv_offloading_backend: KVOffloadingBackend = "native"
    """The backend to use for KV cache offloading. Supported backends include
    'native' (vLLM native CPU offloading), 'lmcache'.
    KV offloading is only activated when kv_offloading_size is set."""

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        ignored_factors = {
            # Runtime/derived knobs that don't affect compiled graph shape
            "gpu_memory_utilization",
            "is_attention_free",
            "num_gpu_blocks_override",
            "enable_prefix_caching",
            "prefix_caching_hash_algo",
            "mamba_page_size_padded",
            "user_specified_block_size",
            "user_specified_mamba_block_size",
            "_block_size_resolved",
            # Post-init/derived counters
            "num_gpu_blocks",
            "num_cpu_blocks",
            # WIP feature toggle not impacting compiled graph shape
            "kv_sharing_fast_prefill",
        }

        from vllm.config.utils import get_hash_factors, hash_factors

        factors = get_hash_factors(self, ignored_factors)
        return hash_factors(factors)

    def metrics_info(self):
        # convert cache_config to dict(key: str, value: str) for prometheus
        # metrics info
        return {key: str(value) for key, value in self.__dict__.items()}

    _block_size_resolved: bool = field(default=False, init=False)
    """Guard against pydantic re-running _apply_block_size_default."""

    @model_validator(mode="after")
    def _apply_block_size_default(self) -> "CacheConfig":
        # Pydantic re-runs validators when CacheConfig is nested inside
        # another pydantic model (e.g. VllmConfig). Guard against that.
        if self._block_size_resolved:
            return self
        object.__setattr__(self, "_block_size_resolved", True)
        if self.block_size is None:
            object.__setattr__(self, "block_size", self.DEFAULT_BLOCK_SIZE)
        else:
            object.__setattr__(self, "user_specified_block_size", True)
        if self.mamba_block_size is not None:
            object.__setattr__(self, "user_specified_mamba_block_size", True)
        return self

    @field_validator("calculate_kv_scales", mode="after")
    @classmethod
    def _warn_deprecated_calculate_kv_scales(cls, calculate_kv_scales: bool) -> bool:
        if calculate_kv_scales:
            logger.warning(
                "The `--calculate-kv-scales` option is deprecated and will "
                "be removed in v0.19. The scales will be loaded from the "
                "model checkpoint if available, otherwise they default to "
                "1.0."
            )
        return calculate_kv_scales

    @field_validator("cache_dtype", mode="after")
    @classmethod
    def _validate_cache_dtype(cls, cache_dtype: CacheDType) -> CacheDType:
        if kv_cache_uses_per_token_head_scales(cache_dtype):
            logger.info(
                "Using %s data type to store kv cache. It reduces the GPU "
                "memory footprint and boosts the performance. "
                "Dynamic per-token-head scales will be computed at runtime.",
                str(cache_dtype),
            )
        elif is_quantized_kv_cache(cache_dtype):
            logger.info(
                "Using %s data type to store kv cache. It reduces the GPU "
                "memory footprint and boosts the performance. "
                "Meanwhile, it may cause accuracy drop without a proper "
                "scaling factor",
                str(cache_dtype),
            )
        return cache_dtype
