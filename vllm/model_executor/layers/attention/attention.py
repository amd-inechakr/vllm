# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.config.vllm import VllmConfig
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionType,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import get_attn_backend
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    SlidingWindowSpec,
    get_kv_quant_mode,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention import MLAAttention

logger = init_logger(__name__)


def validate_kv_sharing_target(
    current_layer_name, target_layer_name, static_forward_context
):
    error_msg = (
        f"Specified KV sharing target layer for {current_layer_name} "
        f"is not valid: target layer {target_layer_name} "
    )

    if current_layer_name == target_layer_name:
        raise ValueError(error_msg + "cannot be the same as the current layer.")

    if target_layer_name not in static_forward_context:
        from vllm.model_executor.models.utils import extract_layer_index

        # If target layer name is not in the static fwd context, it means either
        # a) the target layer does not come BEFORE the current layer, or
        # b) the target layer is not an Attention layer that exists in the model
        current_layer_idx = extract_layer_index(current_layer_name)
        target_layer_idx = extract_layer_index(target_layer_name)
        if current_layer_idx <= target_layer_idx:
            raise ValueError(error_msg + "must come before the current layer.")
        else:
            raise ValueError(error_msg + "is not a valid Attention layer in the model.")

    # Currently KV sharing is only supported between layers of the same type
    target_layer_attn_type = static_forward_context[target_layer_name].attn_type
    expected = static_forward_context[current_layer_name].attn_type
    if target_layer_attn_type != expected:
        raise ValueError(
            error_msg + f"must be the same type as the current layer ({expected})."
        )


def should_load_quant_weights(quant_method: QuantizeMethodBase | None) -> bool:
    """Returns whether the quantization method should load quantized weights."""
    return quant_method is not None and not isinstance(
        quant_method, UnquantizedLinearMethod
    )


def set_default_quant_scales(layer: nn.Module, register_buffer: bool = False) -> None:
    """Sets default quantization scales for the layer."""
    if register_buffer:
        layer.register_buffer("_k_scale", torch.tensor(1.0, dtype=torch.float32))
        layer.register_buffer("_v_scale", torch.tensor(1.0, dtype=torch.float32))
        layer.register_buffer("_q_scale", torch.tensor(1.0, dtype=torch.float32))
        layer.register_buffer("_prob_scale", torch.tensor(1.0, dtype=torch.float32))
    else:
        layer._k_scale.fill_(1.0)
        layer._v_scale.fill_(1.0)
        layer._q_scale.fill_(1.0)
        layer._prob_scale.fill_(1.0)

    # We also keep q/k/v_scale on host (cpu) memory for attention
    # backends that require the scales to be on host instead of on device.
    # e.g. Flashinfer
    layer._q_scale_float = 1.0
    layer._k_scale_float = 1.0
    layer._v_scale_float = 1.0
    layer._prob_scale_float = 1.0

    # Initialize q/k/v range constants used by calc_kv_scales
    layer.q_range = torch.tensor(envs.Q_SCALE_CONSTANT, dtype=torch.float32)
    layer.k_range = torch.tensor(envs.K_SCALE_CONSTANT, dtype=torch.float32)
    layer.v_range = torch.tensor(envs.V_SCALE_CONSTANT, dtype=torch.float32)


def _init_kv_cache_quant(
    layer: nn.Module,
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> None:
    """Initializes KV cache scaling factors and quantization method.

    This helper function sets up the KV cache quantization attributes that are
    shared between Attention and MLAAttention layers. It initializes scale
    tensors for query, key, value, and probability, and configures the
    quantization method if applicable.

    Args:
        layer: The attention layer instance to initialize.
        quant_config: Optional quantization configuration.
        prefix: Layer name prefix for quantization method lookup.
    """

    # Note [Register q/k/v/prob scales in state dict]
    # When calling model.to(device), only parameters/buffers in state dict are
    # moved. If not registering q/k/v/prob scales in state dict, there would
    # be an IMA error when a cuda kernel (e.g., quant_fp8) accesses the tensor
    # on cpu.
    # Registering in state dict means it interacts with weight loading. One edge
    # case is when quant_method is None, or quant_method is UnquantizedLinearMethod
    # (i.e., should_load_quant_weights(quant_method) == False).
    # In this case, the checkpoint does not have the scales. We need to
    # initialize the scales to 1.0 and update the scales after weight loading.
    # This is espectially important when we load dummy weights first (providing
    # wrong scales) and then load real weights (which misses scales and keeps the
    # wrong scales from dummy load).
    set_default_quant_scales(layer, register_buffer=True)

    # The output scale on host memory. This should be the input scale of
    # the quant op after this attention layer.
    layer._o_scale_float = None

    quant_method = (
        quant_config.get_quant_method(layer, prefix=prefix) if quant_config else None
    )

    # See [Note: Register q/k/v/prob scales in state dict]
    if should_load_quant_weights(quant_method):
        assert isinstance(quant_method, BaseKVCacheMethod)
        # TODO (mgoin): kv cache dtype should be specified in the FP8
        # checkpoint config and become the "auto" behavior
        if layer.kv_cache_dtype == "fp8_e5m2":
            raise ValueError("fp8_e5m2 kv-cache is not supported with fp8 checkpoints.")
        # If quantization is enabled, we make "k_scale" and "v_scale"
        # parameters so that it can be loaded from the model checkpoint.
        # The k/v_scale will then be converted back to native float32
        # values after weight loading.
        layer.quant_method = quant_method
        layer.quant_method.create_weights(layer)


class Attention(nn.Module, AttentionLayerBase):
    """Attention layer.

    This class takes query, key, and value tensors as input. The input tensors
    can either contain prompt tokens or generation tokens.
    The class does the following:

    1. Store the input key and value tensors in the KV cache.
    2. Perform (multi-head/multi-query/grouped-query) attention.
    3. Return the output tensor.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        use_alibi_sqrt: bool | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        logits_soft_cap: float | None = None,
        per_layer_sliding_window: int | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        attn_backend: type[AttentionBackend] | None = None,
        head_size_v: int | None = None,
        **extra_impl_args,
    ) -> None:
        """
        The KV cache is stored inside this class and is accessed via
        `self.kv_cache`.
        """
        super().__init__()
        if per_layer_sliding_window is not None:
            # per-layer sliding window
            sliding_window = per_layer_sliding_window
        elif cache_config is not None:
            # model-level sliding window
            sliding_window = cache_config.sliding_window
        else:
            sliding_window = None

        vllm_config = get_current_vllm_config()
        if cache_config is not None:
            kv_cache_dtype = cache_config.cache_dtype
            calculate_kv_scales = cache_config.calculate_kv_scales
        else:
            kv_cache_dtype = "auto"
            calculate_kv_scales = False

        # llm-compressor mdls need to set cache_dtype to "fp8" manually.
        kv_cache_scheme = getattr(quant_config, "kv_cache_scheme", None)
        if kv_cache_scheme is not None:
            kv_cache_dtype = "fp8"
            calculate_kv_scales = False
            if cache_config is not None:
                cache_config.cache_dtype = "fp8"
                cache_config.calculate_kv_scales = False

        # Check if per-head quant scales are required based on kv_cache_scheme
        use_per_head_quant_scales = (
            kv_cache_scheme is not None
            and kv_cache_scheme.get("strategy") == "attn_head"
        )

        # Skip quantization for specified layers
        if cache_config is not None and cache_config.kv_cache_dtype_skip_layers:
            from vllm.model_executor.models.utils import extract_layer_index

            skip = False
            # Check attention type
            if (
                sliding_window is not None
                and "sliding_window" in cache_config.kv_cache_dtype_skip_layers
            ):
                skip = True
            # Check layer index
            layer_idx = extract_layer_index(prefix)
            if str(layer_idx) in cache_config.kv_cache_dtype_skip_layers:
                skip = True
            if skip:
                kv_cache_dtype = "auto"
                calculate_kv_scales = False
            logger.info(
                "Layer %s: kv_cache_dtype=%s, sliding_window=%s",
                prefix,
                kv_cache_dtype,
                sliding_window,
            )

        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            kv_cache_dtype, vllm_config.model_config
        )
        self.kv_cache_dtype = kv_cache_dtype
        self.calculate_kv_scales = calculate_kv_scales
        if num_kv_heads is None:
            num_kv_heads = num_heads
        assert num_heads % num_kv_heads == 0, (
            f"num_heads ({num_heads}) is not divisible by num_kv_heads ({num_kv_heads})"
        )
        self.quant_config = quant_config
        self.layer_name = prefix

        self.num_heads = num_heads
        self.head_size = head_size
        self.head_size_v = self.head_size if head_size_v is None else head_size_v
        self.num_kv_heads = num_kv_heads
        self.sliding_window = sliding_window
        self.has_sink = extra_impl_args.get("sinks") is not None

        # NOTE: model_config may be None during certain tests
        model_config = vllm_config.model_config
        self.use_mm_prefix = model_config is not None and model_config.is_mm_prefix_lm

        # During model initialization, the default dtype is set as the model
        # weight and activation dtype.
        dtype = torch.get_default_dtype()
        if attn_backend is None:
            self.attn_backend = get_attn_backend(
                head_size,
                dtype,
                kv_cache_dtype,
                use_mla=False,
                has_sink=self.has_sink,
                use_mm_prefix=self.use_mm_prefix,
                use_per_head_quant_scales=use_per_head_quant_scales,
                attn_type=attn_type,
            )
        else:
            self.attn_backend = attn_backend
        backend_supports_alibi_sqrt = self.attn_backend.supports_alibi_sqrt()
        use_alibi_sqrt = use_alibi_sqrt if use_alibi_sqrt else False
        if use_alibi_sqrt and not backend_supports_alibi_sqrt:
            raise ValueError(
                f"use_alibi_sqrt is not supported by backend "
                f"{self.attn_backend.get_name()}."
            )
        self.use_alibi_sqrt = bool(use_alibi_sqrt)
        if backend_supports_alibi_sqrt:
            extra_impl_args["use_alibi_sqrt"] = self.use_alibi_sqrt
        # prefix caching + batch invariance is currently not supported for
        # FLASHINFER and TRITON_MLA.
        if (
            cache_config is not None
            and cache_config.enable_prefix_caching
            and envs.VLLM_BATCH_INVARIANT
            and (
                self.attn_backend.get_name() == "FLASHINFER"
                or self.attn_backend.get_name() == "TRITON_MLA"
            )
        ):
            logger.warning_once(
                "Disabling prefix caching for FLASHINFER/TRITON_MLA "
                "with batch invariance, as it is not yet supported.",
                scope="local",
            )
            cache_config.enable_prefix_caching = False

        impl_cls = self.attn_backend.get_impl_cls()
        # fp4fp16_g32_* variants all use the standard fp16/bf16 storage path;
        # the FP4/MXFP4 snap is applied via a Python pre-write hook in
        # unified_kv_cache_update. The impl/kernels must therefore see "auto"
        # so they don't try to interpret it as an fp8/quant flavor.
        impl_kv_cache_dtype = (
            "auto"
            if kv_cache_dtype
            in (
                "fp4fp16_g32_native",
                "fp4fp16_g32_K_native",
                "fp4fp16_g32_K_noNormfold_native",
                "fp4fp16_g32_K_noRotation_native",
                "fp4fp16g32K_mxfp4V_native",
                "mxfp4_k_native",
                "mxfp4_v_native",
                "fp4fp16K_noRot_uniformInt4V_native",
                "fp4fp16K_noRot_mxfp4V_native",
                "fp4fp16K_noRot_mxfp4Vg64_native",
                "fp4fp16K_noRot_fp4fp16Vg32_native",
                "fp4fp16K_noRot_fp4fp16Vg64_native",
                "fp4fp16_g32_K_optScale_native",
                "fp4fp16_g32_optScale_native",
                "fp4fp16_g32_K_NC_native",
                "fp4fp16_g32_optScale_noRotation_native",
                "mxfp4_K_fp16norm_native",
                "fp4fp16_g32_K_optScale_uniformInt4V_native",
                "fp4fp16_g32_K_constOpt_uniformInt4V_native",
                "fp4fp16_g32_K_lmpb_uniformInt4V_native",
                "fp4fp16_g32_K_lmpb_noNormfold_uniformInt4V_native",
                "tq_lloyd_K_uniformInt4V_fakequant_native",
                "fp4fp16_g32_K_lmpb_noNormfold_V_int4PerBlock_noRot_native",
                "fp4fp16_g32_K_lmpb_noNormfold_V_int4PerChannel_native",
                "fp4fp16_g32_K_lmpb_noNormfold_V_fp4ConstOpt_noRot_native",
                "fp4fp16_g32_KV_tqLloyd_perToken_noRot_native",
                "fp4fp16_g32_K_tqLloyd_rot_V_tqLloyd_noRot_native",
                "fp4fp16_g32_K_tqLloyd_V_uniformInt4_native",
                "fp4fp16_g32_K_amaxBitC_uniformInt4V_native",
                "mxfp4K_rot_fold_native",
                "mxfp4K_rot_fold_mxfp4V_native",
                "mxfp4KV_rot_fold_native",
                "fp4fp16_g32_K_constOpt_native",
                "fp4fp16_g32_constOpt_native",
                "fp4fp16_K_absmax6_V_optScale_native",
                "fp4fp16_g32_optScale_fast_native",
                "fp4fp16_g32_K_twoScale_native",
                "fp4fp16_g32_twoScale_native",
                "fp4fp16_g32_K_optScale_V_twoScale_native",
                "fp4fp16_g32_nScale_native",
                "fp4fp16_g32_K_optScale_V_nScale_native",
                "fp4fp16_g32_lmpb_native",
                "fp4fp16_g32_lmpb_noNormfold_native",
                "fp4fp16_g32_lmpb_noNormfold_noVRotation_native",
                "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
                "fp4fp16_g32_K_lmpb_noNormfold_uniformInt4V_native",
                "fp4fp16_g32_K_optScale_V_lmpb_native",
                "fp4fp16_g64_nScale_native",
                "int4_g32_constOpt_native",
                "int4_g32_nScale_native",
                "nvfp4_g16_constOpt_native",
                "nvfp4_g16_optScale_native",
                "rocfp4_g16_constOpt_native",
                "rocfp4_g16_optScale_native",
                "mxfp4K_rot_fold_aiter_native",
                "mxfp4K_rot_fold_aiter_mxfp4V_aiter_native",
                "mxfp4KV_rot_fold_aiter_native",
                "mxfp4V_aiter_native",
                "mxfp4_Kaiter_Vceil_native",
                "mxfp4_Kceil_Vaiter_native",
            )
            else kv_cache_dtype
        )
        self.impl = impl_cls(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            impl_kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            **extra_impl_args,
        )
        self.backend = AttentionBackendEnum[self.attn_backend.get_name()]
        self.dtype = dtype

        # For cuda-alike (CUDA and ROCM) and cpu platforms, we control how
        # torch.compile works by registering the attention as one giant
        # opaque custom op. For other platforms, we directly call them
        # and let torch.compile handle them.
        self.use_direct_call = not current_platform.opaque_attention_op()

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.attn_type = attn_type

        if kv_sharing_target_layer_name is not None:
            validate_kv_sharing_target(
                prefix,
                kv_sharing_target_layer_name,
                compilation_config.static_forward_context,
            )
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        # use a placeholder kv cache tensor during init, which will be replaced
        # by bind_kv_cache
        # this variable will not be accessed if use_direct_call is True
        self.kv_cache = torch.tensor([])

        # Initialize KV cache quantization attributes
        _init_kv_cache_quant(self, quant_config, prefix)

        # Initialize TurboQuant buffers (Pi, S, centroids) if tq cache dtype
        if kv_cache_dtype.startswith("turboquant_") or (
            kv_cache_dtype == "lmpb_g32_packed"
        ):
            self._init_turboquant_buffers(kv_cache_dtype, head_size, prefix)

        # for attn backends supporting query quantization
        self.query_quant = None
        if (
            self.impl.supports_quant_query_input
            and (
                self.kv_cache_dtype.startswith("fp8") or self.kv_cache_dtype == "nvfp4"
            )
            and not self.kv_cache_dtype.endswith("per_token_head")
        ):
            is_per_head = (
                hasattr(self, "q_scale") and self.q_scale.numel() == self.num_kv_heads
            )
            block_size = self.head_size * self.num_heads // self.num_kv_heads
            self.query_quant = QuantFP8(
                static=True,
                group_shape=GroupShape(-1, block_size)
                if is_per_head
                else GroupShape.PER_TENSOR,
            )

    def _init_turboquant_buffers(
        self, cache_dtype: str, head_size: int, prefix: str
    ) -> None:
        """Initialize TurboQuant centroids for Lloyd-Max quantization."""
        from vllm.model_executor.layers.quantization.turboquant.centroids import (
            get_centroids,
        )
        from vllm.model_executor.layers.quantization.turboquant.config import (
            TurboQuantConfig,
        )

        tq_config = TurboQuantConfig.from_cache_dtype(cache_dtype, head_size)

        self.register_buffer(
            "_tq_centroids",
            get_centroids(head_size, tq_config.centroid_bits),
        )
        self._tq_config = tq_config

        # Pre-allocate decode intermediate buffers so model.to(device) moves
        # them to GPU *before* the memory profiler runs.  Without this the
        # profiler gives all free memory to KV cache blocks and the first
        # decode OOMs when these buffers are lazily allocated.
        _vllm_cfg = get_current_vllm_config()
        B = _vllm_cfg.scheduler_config.max_num_seqs
        Hq = self.num_heads
        S = _vllm_cfg.attention_config.tq_max_kv_splits_for_cuda_graph
        D = head_size
        self.register_buffer(
            "_tq_mid_o_buf",
            torch.empty(B, Hq, S, D + 1, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_tq_output_buf",
            torch.empty(B, Hq, D, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_tq_lse_buf",
            torch.empty(B, Hq, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        # For some alternate attention backends like MLA the attention output
        # shape does not match the query shape, so we optionally let the model
        # definition specify the output tensor shape.
        output_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        """
        The KV cache is stored inside this class and is accessed via
        `self.kv_cache`.

        Attention metadata (`attn_metadata`) is set using a context manager in
        the model runner's `execute_model` method. It is accessed via forward
        context using
        `vllm.forward_context.get_forward_context().attn_metadata`.
        """
        if self.calculate_kv_scales:
            torch.ops.vllm.maybe_calc_kv_scales(
                query, key, value, _encode_layer_name(self.layer_name)
            )
        output_dtype = query.dtype
        if self.query_quant is not None:
            # quantizing with a simple torch operation enables
            # torch.compile to fuse this into previous ops
            # which reduces overheads during decoding.
            # Otherwise queries are quantized using custom ops
            # which causes decoding overheads
            assert self.kv_cache_dtype in {"fp8", "fp8_e4m3", "nvfp4"}

            # check if query quantization is supported
            if self.impl.supports_quant_query_input:
                query, _ = self.query_quant(query, self._q_scale)

        if output_shape is None:
            # Handle both 2D [num_tokens, hidden] and
            # 3D [num_tokens, heads, head_dim] query
            num_tokens = query.shape[0]
            output_shape = torch.Size((num_tokens, self.num_heads * self.head_size_v))
        output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
        hidden_size = output_shape[-1]
        # Reshape the query, key, and value tensors.
        # NOTE(woosuk): We do this outside the custom op to minimize the
        # CPU overheads from the non-CUDA-graph regions.
        query = query.view(-1, self.num_heads, self.head_size)
        output = output.view(-1, self.num_heads, self.head_size_v)
        if key is not None:
            key = key.view(-1, self.num_kv_heads, self.head_size)
        if value is not None:
            value = value.view(-1, self.num_kv_heads, self.head_size_v)
        kv_cache_dummy_dep = None
        if self.use_direct_call:
            # Skip this if sharing KV cache with an earlier attention layer.
            if (
                not self.attn_backend.forward_includes_kv_cache_update
                and self.kv_sharing_target_layer_name is None
                and key is not None
                and value is not None
            ):
                kv_cache_dummy_dep = unified_kv_cache_update(
                    key, value, self.layer_name
                )
            unified_attention_with_output(
                query,
                key,
                value,
                output,
                self.layer_name,
                kv_cache_dummy_dep=kv_cache_dummy_dep,
            )
        else:
            # Skip this if sharing KV cache with an earlier attention layer.
            encoded = _encode_layer_name(self.layer_name)
            if (
                not self.attn_backend.forward_includes_kv_cache_update
                and self.kv_sharing_target_layer_name is None
                and key is not None
                and value is not None
            ):
                kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
                    key, value, encoded
                )
            torch.ops.vllm.unified_attention_with_output(
                query,
                key,
                value,
                output,
                encoded,
                kv_cache_dummy_dep=kv_cache_dummy_dep,
            )
        return output.view(-1, hidden_size)

    def calc_kv_scales(self, query, key, value):
        self._q_scale.copy_(torch.abs(query).max() / self.q_range)
        self._k_scale.copy_(torch.abs(key).max() / self.k_range)
        self._v_scale.copy_(torch.abs(value).max() / self.v_range)
        self._q_scale_float = self._q_scale.item()
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()
        # We only calculate the scales once
        self.calculate_kv_scales = False

    def extra_repr(self) -> str:
        s = f"head_size={self.impl.head_size}"  # type: ignore
        s += f", num_heads={self.impl.num_heads}"  # type: ignore
        s += f", num_kv_heads={self.impl.num_kv_heads}"  # type: ignore
        s += f", scale={self.impl.scale}"  # type: ignore
        s += f", backend={self.impl.__class__.__name__}"
        return s

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        self.impl.process_weights_after_loading(act_dtype)

        # If we should not load quant weights, we initialize the scales to 1.0
        # as the default value. See [Note: Register q/k/v/prob scales in state dict]
        # for more details.
        quant_method = (
            self.quant_config.get_quant_method(self, prefix=self.layer_name)
            if self.quant_config
            else None
        )
        if not should_load_quant_weights(quant_method):
            set_default_quant_scales(self, register_buffer=False)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # Block size may get updated after model loading, refresh it
        block_size = vllm_config.cache_config.block_size
        # Should not be called for enc-dec or encoder-only attention.
        assert self.attn_type == AttentionType.DECODER
        quant_mode = get_kv_quant_mode(self.kv_cache_dtype)
        if self.sliding_window is not None:
            assert not vllm_config.model_config.use_mla, (
                "MLA is not supported for slidingwindow"
            )
            return SlidingWindowSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                dtype=self.kv_cache_torch_dtype,
                kv_quant_mode=quant_mode,
                sliding_window=self.sliding_window,
            )
        elif self.kv_cache_dtype.startswith("turboquant_") or (
            self.kv_cache_dtype == "lmpb_g32_packed"
        ):
            from vllm.model_executor.layers.quantization.turboquant.config import (
                TurboQuantConfig,
            )
            from vllm.v1.kv_cache_interface import TQFullAttentionSpec

            tq_config = TurboQuantConfig.from_cache_dtype(
                self.kv_cache_dtype, self.head_size
            )
            return TQFullAttentionSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                head_size_v=self.head_size,
                dtype=self.kv_cache_torch_dtype,
                tq_slot_size=tq_config.slot_size_aligned,
            )
        else:
            return FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                head_size_v=self.head_size_v,
                dtype=self.kv_cache_torch_dtype,
                kv_quant_mode=quant_mode,
            )


def maybe_calc_kv_scales(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]

    # Only calculate if the layer's calculate_kv_scales flag is True
    # This flag gets set to False after the first forward pass
    if not self.calculate_kv_scales:
        return

    self.calc_kv_scales(query, key, value)


def maybe_calc_kv_scales_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    return


direct_register_custom_op(
    op_name="maybe_calc_kv_scales",
    op_func=maybe_calc_kv_scales,
    mutates_args=["query", "key", "value"],
    fake_impl=maybe_calc_kv_scales_fake,
)


def get_attention_context(
    layer_name: str,
) -> tuple[Any, "Attention | MLAAttention", torch.Tensor, torch.Tensor]:
    """Extract attention context for a given layer.

    This helper function extracts the attention metadata, attention layer
    instance, KV cache tensor, and slot mapping for a specific layer.

    Args:
        layer_name: The name/identifier of the attention layer.

    Returns:
        A tuple containing:
        - attn_metadata: Attention metadata for this specific layer, or None if
            no metadata available
        - attn_layer: The attention layer instance (Attention or MLAAttention)
        - kv_cache: The KV cache tensor for current forward pass
        - slot_mapping: The slot mapping for this specific layer

        Note: attn_metadata may be None, but attn_layer and kv_cache are always
        extracted from the forward context.
    """
    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata[layer_name]
    attn_layer: Attention | MLAAttention = forward_context.no_compile_layers[layer_name]
    kv_cache = attn_layer.kv_cache
    slot_mapping = forward_context.slot_mapping
    assert isinstance(slot_mapping, dict), (
        f"Expected slot_mapping to be a dict, got {type(slot_mapping)}. "
    )
    layer_slot_mapping = slot_mapping.get(layer_name)
    return attn_metadata, attn_layer, kv_cache, layer_slot_mapping


def unified_kv_cache_update(
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    """
    Returns a dummy that is passed to unified_attention to signal a side effect and
    the data dependency between them to ensure torch.compile preserves ordering.
    """
    layer_name = _resolve_layer_name(layer_name)
    attn_metadata, attn_layer, kv_cache, layer_slot_mapping = (
        get_attention_context(layer_name)
    )
    if layer_slot_mapping is not None:
        assert hasattr(attn_layer.impl, "do_kv_cache_update"), (
            f"{attn_layer.impl.__class__.__name__} does not support kv cache update"
        )
        # fp4fp16_g32_* fakequant hooks: snap K and/or V to the FP4 grid
        # (per-32 group, FP16 per-block scale, Hadamard rotation, per-token
        # L2 norm fold) before writing into the standard fp16/bf16 KV cache.
        # Variants:
        #   - fp4fp16_g32_native:                K and V both via full hook.
        #   - fp4fp16_g32_K_native:              K via full hook, V untouched.
        #   - fp4fp16_g32_K_noNormfold_native:   K with rotate but no normfold,
        #                                        V untouched (ablation).
        #   - fp4fp16_g32_K_noRotation_native:   K with normfold but no rotate,
        #                                        V untouched (ablation).
        #   - fp4fp16g32K_mxfp4V_native:         K via full hook, V via MXFP4
        #                                        hook (no rotation).
        #   - fp4fp16_g32_K_optScale_native:     K via full hook with per-group
        #                                        MSE-optimal scale (line search
        #                                        instead of absmax/6).
        #   - fp4fp16_g32_optScale_native:       K and V both via full hook
        #                                        with MSE-optimal scale.
        #   - fp4fp16_g32_K_NC_native:           K via full hook with post-quant
        #                                        norm correction (force
        #                                        ||K_recon|| = ||K_orig||).
        #   - fp4fp16_g32_optScale_noRotation_native: K and V both, fold +
        #                                        optScale, NO rotation. Tests
        #                                        rotation's marginal contribution
        #                                        when scale is already optimal.
        _fp_dtype = attn_layer.kv_cache_dtype
        if _fp_dtype in (
            "fp4fp16_g32_native",
            "fp4fp16_g32_K_native",
            "fp4fp16_g32_K_noNormfold_native",
            "fp4fp16_g32_K_noRotation_native",
            "fp4fp16g32K_mxfp4V_native",
            "fp4fp16_g32_K_optScale_native",
            "fp4fp16_g32_optScale_native",
            "fp4fp16_g32_K_NC_native",
            "fp4fp16_g32_optScale_noRotation_native",
            "fp4fp16_g32_K_constOpt_native",
            "fp4fp16_g32_constOpt_native",
            "fp4fp16_K_absmax6_V_optScale_native",
            "fp4fp16_g32_optScale_fast_native",
            "fp4fp16_g32_K_twoScale_native",
            "fp4fp16_g32_twoScale_native",
            "fp4fp16_g32_K_optScale_V_twoScale_native",
            "fp4fp16_g32_nScale_native",
            "fp4fp16_g32_K_optScale_V_nScale_native",
            "fp4fp16_g32_lmpb_native",
            "fp4fp16_g32_K_optScale_V_lmpb_native",
            "fp4fp16_g64_nScale_native",
        ):
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            # Group size dispatch: g64 uses 64, all others use 32.
            _kv_group_size = 64 if _fp_dtype == "fp4fp16_g64_nScale_native" else 32
            # K-side toggles: ablation variants flip rotate / do_normfold.
            _k_rotate = _fp_dtype not in (
                "fp4fp16_g32_K_noRotation_native",
                "fp4fp16_g32_optScale_noRotation_native",
                "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
            )
            _k_do_normfold = _fp_dtype not in (
                "fp4fp16_g32_K_noNormfold_native",
                "fp4fp16_g32_lmpb_noNormfold_native",
                "fp4fp16_g32_lmpb_noNormfold_noVRotation_native",
                "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
            )
            # Quality-experiment toggles (orthogonal to ablations above).
            _k_opt_scale = _fp_dtype in (
                "fp4fp16_g32_K_optScale_native",
                "fp4fp16_g32_optScale_native",
                "fp4fp16_g32_optScale_noRotation_native",
                "fp4fp16_g32_K_optScale_V_twoScale_native",
                "fp4fp16_g32_K_optScale_V_nScale_native",
                "fp4fp16_g32_K_optScale_V_lmpb_native",
            )
            _k_const_opt = _fp_dtype in (
                "fp4fp16_g32_K_constOpt_native",
                "fp4fp16_g32_constOpt_native",
            )
            # Speedup variants:
            #   J1 (fp4fp16_K_absmax6_V_optScale_native): K uses absmax/6, V uses
            #     full 7-candidate line search. K-side optScale was a wash
            #     empirically (E1≈B1), so this skips it for half-cost line search.
            #   J2 (fp4fp16_g32_optScale_fast_native): K+V both with 3-candidate
            #     line search instead of 7. ~57% less per-call compute.
            _k_opt_scale_fast = _fp_dtype == "fp4fp16_g32_optScale_fast_native"
            _k_nc = _fp_dtype == "fp4fp16_g32_K_NC_native"
            # Two-scale (bit-toggled inner/outer) variant — K side.
            _k_two_scale = _fp_dtype in (
                "fp4fp16_g32_K_twoScale_native",
                "fp4fp16_g32_twoScale_native",
            )
            # 8-scale (per-magnitude const) variant — K side.
            _k_n_scale = _fp_dtype in (
                "fp4fp16_g32_nScale_native",
                "fp4fp16_g64_nScale_native",
            )
            # LMpb (16-centroid unconstrained Lloyd, per-block absmax) — K side.
            _k_lmpb = _fp_dtype in (
                "fp4fp16_g32_lmpb_native",
                "fp4fp16_g32_lmpb_noNormfold_native",
                "fp4fp16_g32_lmpb_noNormfold_noVRotation_native",
                "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=_kv_group_size,
                    rotate=_k_rotate,
                    do_normfold=_k_do_normfold,
                    use_optimal_scale=_k_opt_scale,
                    do_norm_correction=_k_nc,
                    use_constant_optimal_c=_k_const_opt,
                    use_optimal_scale_fast=_k_opt_scale_fast,
                    use_optimal_two_scale=_k_two_scale,
                    use_n_scale_const=_k_n_scale,
                    use_lmpb_const=_k_lmpb,
                    layer_tag=f"{layer_name}/K",
                )
            if (
                _fp_dtype in (
                    "fp4fp16_g32_native",
                    "fp4fp16_g32_optScale_native",
                    "fp4fp16_g32_optScale_noRotation_native",
                    "fp4fp16_g32_constOpt_native",
                    "fp4fp16_K_absmax6_V_optScale_native",
                    "fp4fp16_g32_optScale_fast_native",
                    "fp4fp16_g32_twoScale_native",
                    "fp4fp16_g32_K_optScale_V_twoScale_native",
                    "fp4fp16_g32_nScale_native",
                    "fp4fp16_g32_K_optScale_V_nScale_native",
                    "fp4fp16_g32_lmpb_native",
                    "fp4fp16_g32_lmpb_noNormfold_native",
                    "fp4fp16_g32_lmpb_noNormfold_noVRotation_native",
                    "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
                    "fp4fp16_g32_K_optScale_V_lmpb_native",
                    "fp4fp16_g64_nScale_native",
                )
                and value is not None
            ):
                _v_rotate = _fp_dtype not in (
                    "fp4fp16_g32_optScale_noRotation_native",
                    "fp4fp16_g32_lmpb_noNormfold_noVRotation_native",
                    "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
                )
                _v_opt_scale = _fp_dtype in (
                    "fp4fp16_g32_optScale_native",
                    "fp4fp16_g32_optScale_noRotation_native",
                    "fp4fp16_K_absmax6_V_optScale_native",
                )
                _v_const_opt = _fp_dtype == "fp4fp16_g32_constOpt_native"
                _v_opt_scale_fast = _fp_dtype == "fp4fp16_g32_optScale_fast_native"
                _v_two_scale = _fp_dtype in (
                    "fp4fp16_g32_twoScale_native",
                    "fp4fp16_g32_K_optScale_V_twoScale_native",
                )
                _v_n_scale = _fp_dtype in (
                    "fp4fp16_g32_nScale_native",
                    "fp4fp16_g32_K_optScale_V_nScale_native",
                    "fp4fp16_g64_nScale_native",
                )
                _v_lmpb = _fp_dtype in (
                    "fp4fp16_g32_lmpb_native",
                    "fp4fp16_g32_lmpb_noNormfold_native",
                    "fp4fp16_g32_lmpb_noNormfold_noVRotation_native",
                    "fp4fp16_g32_lmpb_noNormfold_noKRotation_noVRotation_native",
                    "fp4fp16_g32_K_optScale_V_lmpb_native",
                )
                value = fp4_fp16_perblock_quantize_dequant(
                    value,
                    group_size=_kv_group_size,
                    rotate=_v_rotate,
                    use_optimal_scale=_v_opt_scale,
                    use_constant_optimal_c=_v_const_opt,
                    use_optimal_scale_fast=_v_opt_scale_fast,
                    use_optimal_two_scale=_v_two_scale,
                    use_n_scale_const=_v_n_scale,
                    use_lmpb_const=_v_lmpb,
                    layer_tag=f"{layer_name}/V",
                )
            elif _fp_dtype == "fp4fp16g32K_mxfp4V_native" and value is not None:
                from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                    mxfp4_quantize_dequant,
                )
                value = mxfp4_quantize_dequant(value, group_size=32)
            # K-only variants: V passes through unchanged.
        # INT4 (uniform 15-level) per-block fakequant K+V variants. Same
        # rot+fold pipeline as the FP4 variants but with INT4 codepoints.
        # Tests whether the FP4 nScale GPQA win comes from per-magnitude
        # flexibility or from the FP4→INT4 codebook switch (or both).
        #   int4_g32_constOpt_native: K+V both INT4 + single-c (c=0.13604
        #     synthetic-fitted, slightly below natural 1/7).
        #   int4_g32_nScale_native:   K+V both INT4 + 7 per-magnitude const.
        if _fp_dtype in (
            "int4_g32_constOpt_native",
            "int4_g32_nScale_native",
        ):
            from vllm.model_executor.layers.quantization.turboquant.int4_perblock_fakequant import (  # noqa: E501
                int4_perblock_quantize_dequant,
            )
            _int4_const_opt = _fp_dtype == "int4_g32_constOpt_native"
            _int4_n_scale = _fp_dtype == "int4_g32_nScale_native"
            if key is not None:
                key = int4_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_constant_optimal_c=_int4_const_opt,
                    use_n_scale_const=_int4_n_scale,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = int4_perblock_quantize_dequant(
                    value,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_constant_optimal_c=_int4_const_opt,
                    use_n_scale_const=_int4_n_scale,
                    layer_tag=f"{layer_name}/V",
                )
        # NVFP4 (g=16, FP4 E2M1 codebook + per-block E4M3 scale) K+V fakequant.
        # Same rot+fold pipeline as FP4 variants but with group_size=16 and
        # E4M3 (3-bit mantissa, signed FP8) per-block scale instead of FP16.
        # No FP32 per-tensor scale (no-op for post-fold range in [-1, 1]).
        #   nvfp4_g16_constOpt_native: K+V NVFP4, single-c=0.165 per-block.
        #   nvfp4_g16_optScale_native: K+V NVFP4, 7-candidate line search.
        if _fp_dtype in (
            "nvfp4_g16_constOpt_native",
            "nvfp4_g16_optScale_native",
        ):
            from vllm.model_executor.layers.quantization.turboquant.nvfp4_perblock_fakequant import (  # noqa: E501
                nvfp4_perblock_quantize_dequant,
            )
            _nvfp4_const_opt = _fp_dtype == "nvfp4_g16_constOpt_native"
            _nvfp4_opt_scale = _fp_dtype == "nvfp4_g16_optScale_native"
            if key is not None:
                key = nvfp4_perblock_quantize_dequant(
                    key,
                    group_size=16,
                    rotate=True,
                    do_normfold=True,
                    use_constant_optimal_c=_nvfp4_const_opt,
                    use_optimal_scale=_nvfp4_opt_scale,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = nvfp4_perblock_quantize_dequant(
                    value,
                    group_size=16,
                    rotate=True,
                    do_normfold=True,
                    use_constant_optimal_c=_nvfp4_const_opt,
                    use_optimal_scale=_nvfp4_opt_scale,
                    layer_tag=f"{layer_name}/V",
                )
        # rocFP4 (g=16, FP4 E2M1 codebook + per-block UE5M3 scale) K+V fakequant.
        # Same rot+fold + line-search/constOpt structure as NVFP4 above; only
        # difference is scale is unsigned FP8 (UE5M3, 5e+3m, bias 15) instead
        # of signed E4M3. Both have 3 mantissa bits — practical diff is range.
        #   rocfp4_g16_constOpt_native: K+V rocFP4, single-c=0.165 per-block.
        #   rocfp4_g16_optScale_native: K+V rocFP4, 7-candidate line search.
        if _fp_dtype in (
            "rocfp4_g16_constOpt_native",
            "rocfp4_g16_optScale_native",
        ):
            from vllm.model_executor.layers.quantization.turboquant.rocfp4_perblock_fakequant import (  # noqa: E501
                rocfp4_perblock_quantize_dequant,
            )
            _rocfp4_const_opt = _fp_dtype == "rocfp4_g16_constOpt_native"
            _rocfp4_opt_scale = _fp_dtype == "rocfp4_g16_optScale_native"
            if key is not None:
                key = rocfp4_perblock_quantize_dequant(
                    key,
                    group_size=16,
                    rotate=True,
                    do_normfold=True,
                    use_constant_optimal_c=_rocfp4_const_opt,
                    use_optimal_scale=_rocfp4_opt_scale,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = rocfp4_perblock_quantize_dequant(
                    value,
                    group_size=16,
                    rotate=True,
                    do_normfold=True,
                    use_constant_optimal_c=_rocfp4_const_opt,
                    use_optimal_scale=_rocfp4_opt_scale,
                    layer_tag=f"{layer_name}/V",
                )
        # MXFP4 K-only fakequant: snap K to OCP MXFP4 grid (per-32 group,
        # UE8M0 scale, FP4 E2M1 levels). No rotation, no normfold. V passes
        # through unchanged.
        if _fp_dtype == "mxfp4_k_native" and key is not None:
            from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                mxfp4_quantize_dequant,
            )
            key = mxfp4_quantize_dequant(key, group_size=32)
        # MXFP4 K + FP16 per-token norm hybrid (Part 3 prediction at -0.20
        # ENOB): same MXFP4 codebook + UE8M0 per-block scale, but additionally
        # fold a per-token FP16 L2 norm to capture magnitude info that UE8M0
        # cannot. V untouched.
        if _fp_dtype == "mxfp4_K_fp16norm_native" and key is not None:
            from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                mxfp4_quantize_dequant,
            )
            key = mxfp4_quantize_dequant(key, group_size=32, do_normfold=True)
        # Test G — F3: K=FP4+FP16+rot+fold+optScale, V=uniform-int4 (TQ V).
        # Same K as the best FP4 candidate (fp4fp16_g32_optScale_native), but
        # V uses TQ-t4nc's exact V scheme (per-token uniform int4, no rot, no
        # codebook). Tests whether the elaborate full-FP4+FP16 V pipeline in
        # the K+V optScale variant is worth its complexity.
        if (
            _fp_dtype == "fp4fp16_g32_K_optScale_uniformInt4V_native"
        ):
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_token_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_optimal_scale=True,
                )
            if value is not None:
                value = int4_per_token_quantize_dequant(value)
        # Apples-to-apples LMpb K vs TQ-Lloyd K isolation: K=FP4+rot+fold with
        # 16-centroid sign-symmetric LMpb (Lloyd-Max with per-block absmax),
        # V=TQ uniform-int4 (per-token min/max, no rot, no codebook — exactly
        # what production V does). Pairs with `fp4fp16_g32_lmpb_native` (which
        # also LMpb-quantizes V) to decompose: how much of the LMpb win comes
        # from the K-side switch alone vs the V-side rewrite.
        if _fp_dtype == "fp4fp16_g32_K_lmpb_uniformInt4V_native":
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_token_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_lmpb_const=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = int4_per_token_quantize_dequant(value)
        # Production-mirror in fakequant form: K = TQ-Lloyd (rotation +
        # per-token L2 normfold + 16 fixed Lloyd centroids fit for N(0, 1/d)),
        # V = uniform-int4 per-token min/max. Matches `turboquant_4bit_nc`'s
        # production algorithm exactly.
        #
        # When env var TQ_FAKEQUANT_SKIP_DECODE=1, the fakequant call is BYPASSED
        # for pure-decode steps (max_query_len == 1). Used for the prefill-vs-
        # decode error-decomposition experiment: how much error comes from
        # quantizing each new decode token vs from the prompt prefill alone.
        if _fp_dtype == "fp4fp16_g32_K_tqLloyd_V_uniformInt4_native":
            from vllm.model_executor.layers.quantization.turboquant.tq_lloyd_perToken_fakequant import (  # noqa: E501
                tq_lloyd_perToken_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_token_quantize_dequant,
            )
            _skip_decode = os.environ.get("TQ_FAKEQUANT_SKIP_DECODE") == "1"
            _is_pure_decode = False
            if _skip_decode and attn_metadata is not None:
                _max_q = getattr(attn_metadata, "max_query_len", None)
                if _max_q is not None:
                    _is_pure_decode = _max_q == 1
                else:
                    # Fallback: shape heuristic. Pure decode batches are small
                    # (one new token per running request); prefill is much larger.
                    _is_pure_decode = key.shape[0] <= 256
            if not (_skip_decode and _is_pure_decode):
                if key is not None:
                    key = tq_lloyd_perToken_quantize_dequant(
                        key,
                        rotate=True,
                        do_normfold=True,
                        layer_tag=f"{layer_name}/K",
                    )
                if value is not None:
                    value = int4_per_token_quantize_dequant(value)
        # K = production TQ-Lloyd (rotation kept), V = TQ-Lloyd LUT but with
        # rotation DISABLED on V. Isolates: "upgrade V codebook from uniform-int4
        # to the K-side Lloyd LUT, keep K production-unchanged, V un-rotated."
        # Tells us how much the V codebook switch alone is worth (independent of
        # any K-side change).
        if _fp_dtype == "fp4fp16_g32_K_tqLloyd_rot_V_tqLloyd_noRot_native":
            from vllm.model_executor.layers.quantization.turboquant.tq_lloyd_perToken_fakequant import (  # noqa: E501
                tq_lloyd_perToken_quantize_dequant,
            )
            if key is not None:
                key = tq_lloyd_perToken_quantize_dequant(
                    key,
                    rotate=True,
                    do_normfold=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = tq_lloyd_perToken_quantize_dequant(
                    value,
                    rotate=False,
                    do_normfold=True,
                    layer_tag=f"{layer_name}/V",
                )
        # K+V both use production-style TQ-Lloyd algorithm: per-token L2 normfold +
        # 16 fixed Lloyd centroids fit on N(0, 1/d). Hadamard rotation DISABLED
        # on both sides. This is "the original Lloyd LUT for both K and V, but
        # without rotation on each" — the production K kernel, mirrored to V,
        # with rotation off. Tests whether the production algorithm itself works
        # without rotation (vs. our LMpb winner at 0.6673 which uses per-block
        # absmax instead of per-token L2 norm).
        if _fp_dtype == "fp4fp16_g32_KV_tqLloyd_perToken_noRot_native":
            from vllm.model_executor.layers.quantization.turboquant.tq_lloyd_perToken_fakequant import (  # noqa: E501
                tq_lloyd_perToken_quantize_dequant,
            )
            if key is not None:
                key = tq_lloyd_perToken_quantize_dequant(
                    key,
                    rotate=False,
                    do_normfold=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = tq_lloyd_perToken_quantize_dequant(
                    value,
                    rotate=False,
                    do_normfold=True,
                    layer_tag=f"{layer_name}/V",
                )
        # K=LMpb-noNormfold + V=FP4 (E2M1 codepoints {0, ±0.5, ±1, ±1.5, ±2, ±3,
        # ±4, ±6}) + per-block absmax × constOpt c, no rotation, no normfold.
        # Tests whether FP4 native codepoints (vs Lloyd-fitted 8 magnitudes,
        # vs uniform 15-level) are good enough on V. FP4 codebook decoding is
        # bit-math-only (no LUT), so this is potentially the leanest "real-
        # codebook" V kernel.
        if _fp_dtype == "fp4fp16_g32_K_lmpb_noNormfold_V_fp4ConstOpt_noRot_native":
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=False,
                    use_lmpb_const=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = fp4_fp16_perblock_quantize_dequant(
                    value,
                    group_size=32,
                    rotate=False,
                    do_normfold=False,
                    use_constant_optimal_c=True,
                    layer_tag=f"{layer_name}/V",
                )
        # K=LMpb-noNormfold + V=INT4 uniform 15-level with PER-CHANNEL scale
        # (absmax per head_dim coordinate, computed across all tokens in the
        # current input tensor). NOTE: per-channel scale is well-defined for
        # prefill (many tokens) but degenerates to identity during decode
        # (single token). This variant is an UPPER BOUND on per-channel V
        # quality, not a production-realistic kernel — production would use
        # calibrated or running per-channel scales. See V distribution
        # analysis: channel std spread is 1.2-2x → per-channel could give
        # ~0.5-1 effective bit of precision in low-variance channels.
        if _fp_dtype == "fp4fp16_g32_K_lmpb_noNormfold_V_int4PerChannel_native":
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_channel_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=False,
                    use_lmpb_const=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = int4_per_channel_quantize_dequant(value)
        # Lean V kernel test: K=LMpb-noNormfold (the K winner), V=INT4 uniform
        # 15-level + per-block absmax × constOpt-c (NO Lloyd codebook on V,
        # NO V rotation, NO V normfold). Tests whether the V-side Lloyd LUT
        # is needed at all once we already have per-block absmax adaptation.
        # If this matches K+V LMpb-noNormfold-noVRotation (0.6736) within
        # noise, the V kernel needs ZERO codebook table (just decode 4-bit
        # signed int + multiply by absmax × c).
        if _fp_dtype == "fp4fp16_g32_K_lmpb_noNormfold_V_int4PerBlock_noRot_native":
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_perblock_fakequant import (  # noqa: E501
                int4_perblock_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=False,
                    use_lmpb_const=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = int4_perblock_quantize_dequant(
                    value,
                    group_size=32,
                    rotate=False,
                    do_normfold=False,
                    use_constant_optimal_c=True,
                    layer_tag=f"{layer_name}/V",
                )
        # Same as above, but K skips the per-token L2 normfold. Tests whether
        # per-block absmax adaptation is sufficient on its own (i.e., the
        # per-token normfold + per-block absmax stack is redundant on whitened
        # data; see analysis of K-LMpb regression vs TQ-t4nc).
        if _fp_dtype == "fp4fp16_g32_K_lmpb_noNormfold_uniformInt4V_native":
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_token_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=False,
                    use_lmpb_const=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = int4_per_token_quantize_dequant(value)
        # Production-style TQ-Lloyd K + uniformInt4 V via fakequant (no kernel).
        # Mirrors the production turboquant_4bit_nc algorithm exactly:
        #   K = Hadamard rotation + per-token L2 normfold + 16 fixed Lloyd-Max
        #       centroids fit for N(0, 1/d) (production codebook).
        #   V = uniform-int4 per-token min/max (production V).
        # Honors TQ_LEARNED_K_R_PATH + TQ_LEARNED_K_R_LAYERS env vars: layers
        # in the learned-R set use the loaded R instead of Sylvester Hadamard.
        # Use this dispatch (instead of `turboquant_4bit_nc`) when you need
        # to evaluate learned-R or other algorithm variants without going
        # through the production Triton kernel.
        if _fp_dtype == "tq_lloyd_K_uniformInt4V_fakequant_native":
            from vllm.model_executor.layers.quantization.turboquant.tq_lloyd_perToken_fakequant import (  # noqa: E501
                tq_lloyd_perToken_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_token_quantize_dequant,
            )
            if key is not None:
                key = tq_lloyd_perToken_quantize_dequant(
                    key,
                    rotate=True,
                    do_normfold=True,
                    layer_tag=f"{layer_name}/K",
                )
            if value is not None:
                value = int4_per_token_quantize_dequant(value)
        # Production-handoff candidate: K=FP4+FP16+rot+fold with global constant
        # c (default 0.156, set FP4FP16_CONSTANT_C=0.165 for the empirical mode),
        # V=TQ uniform-int4 (the V kernel that ships today). Drops the runtime
        # line search since constOptC165 ~ E2 within noise (followup §"2a-bonus").
        # Predicts within noise of G1 (= 0.5265 with line search).
        if _fp_dtype == "fp4fp16_g32_K_constOpt_uniformInt4V_native":
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_token_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_constant_optimal_c=True,
                )
            if value is not None:
                value = int4_per_token_quantize_dequant(value)
        # Amax-bit-conditioned 2-c heuristic for K, V=TQ uniform-int4. Picks
        # c from {c_low (0.165), c_high (0.156)} per group based on whether
        # absmax is in the lower or upper half of its octave (bit 22 of float).
        # Tests if the per-token c-adaptation that line search captures can
        # be approximated by a single bit-test on absmax — at zero LUT
        # overhead and zero line-search overhead.
        if _fp_dtype == "fp4fp16_g32_K_amaxBitC_uniformInt4V_native":
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                int4_per_token_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_amax_bit_c=True,
                )
            if value is not None:
                value = int4_per_token_quantize_dequant(value)
        # Test G/H/L — MXFP4 codebook + UE8M0 scale + Hadamard rotation +
        # L2 fold variants. K always goes through this. V varies:
        #   mxfp4K_rot_fold_native:        V = bf16 (passthrough)
        #   mxfp4K_rot_fold_mxfp4V_native: V = MXFP4 plain (no rot, no fold)
        #   mxfp4KV_rot_fold_native:       V = MXFP4 + rot + fold (full machinery)
        #   mxfp4K_rot_fold_aiter_native:  K-side ceil(log2(amax/6)) replaced by
        #     the aiter Triton kernel's native UE8M0 rule (round amax to
        #     1-mantissa-bit, scale = 2^(floor(log2(rounded))-2)). V = bf16.
        #   mxfp4K_rot_fold_aiter_mxfp4V_aiter_native: production-honest H1.
        #     Same as mxfp4K_rot_fold_mxfp4V_native but BOTH K and V use the
        #     aiter scale rule (production kernel applies the same rule on V).
        #   mxfp4KV_rot_fold_aiter_native: production-honest A3-with-aiter rule
        #     (a.k.a. H2-with-aiter). K AND V both use rot + fold + aiter rule.
        if _fp_dtype in (
            "mxfp4K_rot_fold_native",
            "mxfp4K_rot_fold_mxfp4V_native",
            "mxfp4KV_rot_fold_native",
            "mxfp4K_rot_fold_aiter_native",
            "mxfp4K_rot_fold_aiter_mxfp4V_aiter_native",
            "mxfp4KV_rot_fold_aiter_native",
        ):
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
                _hadamard_matrix,
            )
            use_aiter_K = _fp_dtype in (
                "mxfp4K_rot_fold_aiter_native",
                "mxfp4K_rot_fold_aiter_mxfp4V_aiter_native",
                "mxfp4KV_rot_fold_aiter_native",
            )
            # K-V clip-correlation diagnostic (env-gated). Mirror the K-side
            # rot+fold here just to get the post-pre-step tensor for the
            # diagnostic; the actual fakequant call below does its own
            # rot+fold on the original `key`.
            if (_fp_dtype == "mxfp4K_rot_fold_aiter_mxfp4V_aiter_native"
                    and os.environ.get("FP4_LOG_KV_CLIP") == "1"
                    and key is not None and value is not None):
                from vllm.model_executor.layers.quantization.turboquant.aiter_clip_diagnostic import (  # noqa: E501
                    maybe_log_kv_clip_pair,
                )
                D = key.shape[-1]
                H_diag = _hadamard_matrix(D, key.device, torch.float32)
                k_diag = key.float() @ H_diag.T
                k_norm = k_diag.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                k_diag = k_diag / k_norm
                maybe_log_kv_clip_pair(k_diag, value.float(), layer_name)
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_ue8m0_scale=not use_aiter_K,
                    use_aiter_scale=use_aiter_K,
                )
            if value is not None:
                if _fp_dtype == "mxfp4K_rot_fold_mxfp4V_native":
                    from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                        mxfp4_quantize_dequant,
                    )
                    value = mxfp4_quantize_dequant(value, group_size=32)
                elif _fp_dtype == "mxfp4K_rot_fold_aiter_mxfp4V_aiter_native":
                    # H1 with aiter scale on V too. V is plain MXFP4 (no rot,
                    # no fold) but uses the kernel's native scale rule.
                    from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                        mxfp4_quantize_dequant,
                    )
                    value = mxfp4_quantize_dequant(
                        value, group_size=32, use_aiter_scale=True
                    )
                elif _fp_dtype == "mxfp4KV_rot_fold_native":
                    value = fp4_fp16_perblock_quantize_dequant(
                        value,
                        group_size=32,
                        rotate=True,
                        do_normfold=True,
                        use_ue8m0_scale=True,
                    )
                elif _fp_dtype == "mxfp4KV_rot_fold_aiter_native":
                    value = fp4_fp16_perblock_quantize_dequant(
                        value,
                        group_size=32,
                        rotate=True,
                        do_normfold=True,
                        use_aiter_scale=True,
                    )
                # else mxfp4K_rot_fold_native / mxfp4K_rot_fold_aiter_native:
                # V passes through unchanged.
        # MXFP4 V-only fakequant (P1.A): K passes through unchanged, V is
        # snapped to OCP MXFP4 grid (per-32 group). No rotation, no fold.
        if _fp_dtype == "mxfp4_v_native" and value is not None:
            from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                mxfp4_quantize_dequant,
            )
            value = mxfp4_quantize_dequant(value, group_size=32)
        # L4: V-only with the aiter kernel's scale rule (no rot, no fold).
        # Diagnostic for the V-side aiter penalty seen in L2/L3.
        if _fp_dtype == "mxfp4V_aiter_native" and value is not None:
            from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                mxfp4_quantize_dequant,
            )
            value = mxfp4_quantize_dequant(
                value, group_size=32, use_aiter_scale=True
            )
        # L5/L6: 2x2 corner cases of {K-aiter, K-ceil} x {V-aiter, V-ceil}
        # to decompose the K-V interaction. K always gets rot+fold; V is plain.
        if _fp_dtype in ("mxfp4_Kaiter_Vceil_native", "mxfp4_Kceil_Vaiter_native"):
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                mxfp4_quantize_dequant,
            )
            k_aiter = _fp_dtype == "mxfp4_Kaiter_Vceil_native"
            v_aiter = _fp_dtype == "mxfp4_Kceil_Vaiter_native"
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key,
                    group_size=32,
                    rotate=True,
                    do_normfold=True,
                    use_ue8m0_scale=not k_aiter,
                    use_aiter_scale=k_aiter,
                )
            if value is not None:
                value = mxfp4_quantize_dequant(
                    value, group_size=32, use_aiter_scale=v_aiter
                )
        # V-sweep combined presets (P2.B-F): K = fp4fp16 g=32 with normfold
        # but no rotation (the K-only winner). V varies per name. V hooks
        # apply NO rotation and NO per-token L2 normfold — pure per-group
        # quant on raw V (matches production V semantics).
        if _fp_dtype in (
            "fp4fp16K_noRot_uniformInt4V_native",
            "fp4fp16K_noRot_mxfp4V_native",
            "fp4fp16K_noRot_mxfp4Vg64_native",
            "fp4fp16K_noRot_fp4fp16Vg32_native",
            "fp4fp16K_noRot_fp4fp16Vg64_native",
        ):
            from vllm.model_executor.layers.quantization.turboquant.fp4_fp16_perblock_fakequant import (  # noqa: E501
                fp4_fp16_perblock_quantize_dequant,
            )
            if key is not None:
                key = fp4_fp16_perblock_quantize_dequant(
                    key, group_size=32, rotate=False, do_normfold=True
                )
            if value is not None:
                if _fp_dtype == "fp4fp16K_noRot_uniformInt4V_native":
                    from vllm.model_executor.layers.quantization.turboquant.int4_fakequant import (  # noqa: E501
                        int4_per_token_quantize_dequant,
                    )
                    value = int4_per_token_quantize_dequant(value)
                elif _fp_dtype == "fp4fp16K_noRot_mxfp4V_native":
                    from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                        mxfp4_quantize_dequant,
                    )
                    value = mxfp4_quantize_dequant(value, group_size=32)
                elif _fp_dtype == "fp4fp16K_noRot_mxfp4Vg64_native":
                    from vllm.model_executor.layers.quantization.turboquant.mxfp4_fakequant import (  # noqa: E501
                        mxfp4_quantize_dequant,
                    )
                    value = mxfp4_quantize_dequant(value, group_size=64)
                elif _fp_dtype == "fp4fp16K_noRot_fp4fp16Vg32_native":
                    value = fp4_fp16_perblock_quantize_dequant(
                        value, group_size=32, rotate=False, do_normfold=False
                    )
                elif _fp_dtype == "fp4fp16K_noRot_fp4fp16Vg64_native":
                    value = fp4_fp16_perblock_quantize_dequant(
                        value, group_size=64, rotate=False, do_normfold=False
                    )
        attn_layer.impl.do_kv_cache_update(
            attn_layer,
            key,
            value,
            kv_cache,
            layer_slot_mapping,
        )

    return torch.empty(0, device=kv_cache.device, dtype=kv_cache.dtype)


def unified_kv_cache_update_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return torch.empty(0, device=key.device, dtype=key.dtype)


direct_register_custom_op(
    op_name="unified_kv_cache_update",
    op_func=unified_kv_cache_update,
    fake_impl=unified_kv_cache_update_fake,
    mutates_args=[],
)


@maybe_transfer_kv_layer
def unified_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
    output_scale: torch.Tensor | None = None,
    output_block_scale: torch.Tensor | None = None,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    # kv_cache_dummy_dep is not used but accepting it creates a data dependency
    # that ensures torch.compile preserves ordering between KV cache update and
    # attention forward.
    del kv_cache_dummy_dep
    layer_name = _resolve_layer_name(layer_name)
    attn_metadata, self, kv_cache, _ = get_attention_context(layer_name)

    self.impl.forward(
        self,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=output,
        output_scale=output_scale,
        output_block_scale=output_block_scale,
    )


def unified_attention_with_output_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
    output_scale: torch.Tensor | None = None,
    output_block_scale: torch.Tensor | None = None,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    return


direct_register_custom_op(
    op_name="unified_attention_with_output",
    op_func=unified_attention_with_output,
    mutates_args=["output", "output_block_scale"],
    fake_impl=unified_attention_with_output_fake,
)
