# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert quantization shared by the decoder and its embedded MTP draft."""

import copy
from typing import Optional

from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def _copy_model_config_with_moe_backend(
    model_config: ModelConfig,
    requested_moe_backend: str,
    quant_config: Optional[QuantConfig] = None,
) -> ModelConfig:
    """Copy a ModelConfig and resolve its MoE backend against its own weights."""
    architectures = getattr(model_config.pretrained_config, "architectures", None) or []
    architecture = architectures[0] if architectures else ""
    resolved_moe_backend = ModelConfig.resolve_moe_backend(
        requested_moe_backend,
        architecture,
        quant_config=(model_config.quant_config if quant_config is None else quant_config),
    )
    draft_config = copy.copy(model_config)
    # ModelConfig is frozen after loading. Temporarily thaw only the isolated
    # draft copy so the target config remains unchanged.
    was_frozen = draft_config._frozen
    draft_config._frozen = False
    try:
        draft_config.moe_backend = resolved_moe_backend
    finally:
        draft_config._frozen = was_frozen
    return draft_config


def resolve_experts_quant_config(model_config: ModelConfig, layer_idx: int) -> QuantConfig:
    """Resolve the same expert format for draft backend selection and weight construction.

    A checkpoint may number embedded draft layers after the decoder or from zero
    in a separate MTP namespace. An exclusion wins over either spelling.
    """
    default = model_config.quant_config
    layer_quant_configs = model_config.quant_config_dict or {}
    prefixes = [f"model.layers.{layer_idx}.mlp.experts"]
    num_hidden_layers = getattr(model_config.pretrained_config, "num_hidden_layers", None)
    if num_hidden_layers is not None and layer_idx >= num_hidden_layers:
        prefixes.append(f"mtp.layers.{layer_idx - num_hidden_layers}.mlp.experts")

    if any(default.is_module_excluded_from_quantization(name) for name in prefixes):
        return QuantConfig(kv_cache_quant_algo=default.kv_cache_quant_algo)
    for prefix in prefixes:
        quant_config = layer_quant_configs.get(prefix)
        if quant_config is not None:
            return quant_config
    for prefix in prefixes:
        for name, quant_config in layer_quant_configs.items():
            if name.startswith(prefix + "."):
                return quant_config
    if default.quant_algo == QuantAlgo.MIXED_PRECISION:
        # Mixed checkpoints only list the modules they quantized.
        return QuantConfig(kv_cache_quant_algo=default.kv_cache_quant_algo)
    return default


def _enable_trtllm_moe_preload_for_draft(model: nn.Module, moe_backend: str) -> None:
    """Preserve TRTLLM-Gen's serial weight-loading order for draft-only use."""
    preload_weight_modules = getattr(model, "preload_weight_modules", None)
    if moe_backend != "TRTLLM" or preload_weight_modules is None:
        return
    for module_name in ("experts", "routing_method", "all_reduce"):
        if module_name not in preload_weight_modules:
            preload_weight_modules.append(module_name)
