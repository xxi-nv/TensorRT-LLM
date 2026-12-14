# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 checkpoint normalization and target-owned loading."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from tensorrt_llm._torch.mmap_utils import advise_tensor_pageout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.megamoe_weights import (
    MegaMoECuteDslNvfp4WeightsSpec,
)
from tensorrt_llm._utils import is_device_integrated
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.utils.fp4_utils import NVFP4_SF_VEC_SIZE

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import MegaMoECuteDslWeightView

    from ._weight_loader import CheckpointWeights
    from .modeling import ModelingV2Glm52Nvfp4Sm107HighThroughput


def _scalar_column(
    weights: Mapping[str, torch.Tensor], experts: range, suffix: str
) -> torch.Tensor:
    """Read a complete column of checkpoint scalars, in global expert order."""
    values = []
    for expert in experts:
        key = f"{expert}.{suffix}"
        scale = weights.get(key)
        if scale is None or scale.numel() != 1:
            raise ValueError(f"GLM MegaMoE requires one NVFP4 scalar at {key}")
        values.append(scale.reshape(()))
    return torch.stack(values)


class GlmMegaMoEWeights(nn.Module):
    """Registered NVFP4 operands for one fixed-placement GLM expert-parallel layer.

    Each rank stores only its contiguous slice of experts. Inputs are quantized before
    dispatch, so the FC1 input scale must agree across all ranks.
    """

    # The packer makes several contiguous intermediates. Bound their size even at EP4.
    _SLOT_CHUNK = 16

    mega_fc1_weight: nn.Parameter
    mega_fc1_weight_sf: nn.Parameter
    mega_fc2_weight: nn.Parameter
    mega_fc2_weight_sf: nn.Parameter
    fc31_alpha: nn.Parameter
    fc2_alpha: nn.Parameter
    fc1_norm_const: nn.Parameter
    fc31_act_scale: nn.Parameter | None
    weight_view: MegaMoECuteDslWeightView

    def __init__(
        self, *, hidden: int, intermediate: int, num_experts: int, ep_size: int, ep_rank: int
    ) -> None:
        super().__init__()
        if ep_size <= 0 or num_experts <= 0 or num_experts % ep_size:
            raise ValueError(f"Cannot split {num_experts} experts evenly across {ep_size} ranks")
        if not 0 <= ep_rank < ep_size:
            raise ValueError(f"ep_rank={ep_rank} is outside [0, {ep_size})")

        local_experts = num_experts // ep_size
        self.spec = MegaMoECuteDslNvfp4WeightsSpec(hidden, intermediate, local_experts)
        self._experts = range(num_experts)
        self._local_experts = range(ep_rank * local_experts, (ep_rank + 1) * local_experts)
        # MetaInitMode defers empty allocations but preserves the initial scale values.
        for name, shape, dtype in self.spec.storage_entries():
            factory = torch.ones if dtype == torch.float32 else torch.empty
            tensor = factory(shape, dtype=dtype)
            self.register_parameter(name, nn.Parameter(tensor, requires_grad=False))
        self.fc31_input_scale = nn.Parameter(
            torch.ones((), dtype=torch.float32), requires_grad=False
        )
        self.fc2_input_scale = nn.Parameter(
            torch.ones((), dtype=torch.float32), requires_grad=False
        )
        self.register_parameter("fc31_act_scale", None)

    def _validate_planes(self, weights: Mapping[str, torch.Tensor]) -> None:
        h, i = self.spec.hidden, self.spec.intermediate
        packed_fp4 = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        for expert in self._local_experts:
            for proj, rows, cols in (("w1", i, h), ("w3", i, h), ("w2", h, i)):
                for suffix, width, dtype in (
                    ("weight", cols // 2, packed_fp4),
                    ("weight_scale", cols // NVFP4_SF_VEC_SIZE, torch.float8_e4m3fn),
                ):
                    key = f"{expert}.{proj}.{suffix}"
                    tensor = weights.get(key)
                    if tensor is None or tensor.shape != (rows, width):
                        raise ValueError(
                            f"GLM MegaMoE requires {key} with shape {(rows, width)} "
                            f"but got {None if tensor is None else tuple(tensor.shape)}"
                        )
                    if tensor.dtype not in (torch.uint8, torch.int8, dtype):
                        raise TypeError(
                            f"{key} must contain {dtype} or its packed bytes, got {tensor.dtype}"
                        )

    def _pre_quant_scale(self, weights: Mapping[str, torch.Tensor]) -> torch.Tensor | None:
        if "0.w1.pre_quant_scale" not in weights:
            return None

        def shared(proj: str) -> torch.Tensor:
            first = f"{self._local_experts.start}.{proj}.pre_quant_scale"
            reference = weights.get(first)
            if reference is None or reference.shape != (self.spec.hidden,):
                raise ValueError(f"{first} must have shape ({self.spec.hidden},)")
            for expert in self._local_experts[1:]:
                key = f"{expert}.{proj}.pre_quant_scale"
                scale = weights.get(key)
                if (
                    scale is None
                    or scale.shape != reference.shape
                    or not torch.allclose(scale, reference)
                ):
                    raise ValueError(f"{key} must match {first} across the local experts")
            return reference

        scale = torch.maximum(shared("w1"), shared("w3"))
        return scale.to(device=self.fc31_input_scale.device, dtype=torch.bfloat16).unsqueeze(0)

    def _load_scales(self, weights: Mapping[str, torch.Tensor]) -> None:
        local = self._local_experts
        # Exports without an FC1 input-scale family use the unit multiplier. If any
        # projection supplies it, both halves must agree for every expert, including peers.
        if any(key.endswith((".w1.input_scale", ".w3.input_scale")) for key in weights):
            w1 = _scalar_column(weights, self._experts, "w1.input_scale")
            w3 = _scalar_column(weights, self._experts, "w3.input_scale")
            if not torch.allclose(w1, w3):
                expert = int((~torch.isclose(w1, w3)).nonzero()[0, 0])
                raise ValueError(f"Expert {expert}: w1_input_scale != w3_input_scale")
            fc31_input_scale = w1.max().reciprocal().float()
        else:
            fc31_input_scale = torch.ones_like(self.fc31_input_scale)

        w2 = _scalar_column(weights, self._experts, "w2.input_scale")
        w1_ws2 = _scalar_column(weights, local, "w1.weight_scale_2")
        w3_ws2 = _scalar_column(weights, local, "w3.weight_scale_2")
        w2_ws2 = _scalar_column(weights, local, "w2.weight_scale_2")
        if not torch.allclose(w1_ws2, w3_ws2):
            logger.warning(
                "GLM MegaMoE: w1_weight_scale_2 != w3_weight_scale_2; selecting the larger "
                "value for each mismatched expert. Accuracy may be affected."
            )
            w1_ws2 = torch.where(
                torch.isclose(w1_ws2, w3_ws2), w1_ws2, torch.maximum(w1_ws2, w3_ws2)
            )
        act_scale = self._pre_quant_scale(weights)

        # Keep the reciprocal order of the checkpoint conversion. Unlike the input
        # quantizer, the fused FC1 epilogue requantizes with each slot's own w2 scale.
        local_w2 = w2[local.start : local.stop].float()
        self.fc31_input_scale.copy_(fc31_input_scale)
        self.fc2_input_scale.copy_(w2.max().reciprocal())
        self.fc1_norm_const.copy_(local_w2.to(self.fc1_norm_const.device).reciprocal())
        gate_inv = (1.0 / w1_ws2).to(self.fc31_input_scale.device)
        self.fc31_alpha.copy_(1.0 / (self.fc31_input_scale.view(1) * gate_inv))
        down_inv = (1.0 / w2_ws2).to(local_w2.device)
        self.fc2_alpha.copy_(1.0 / (local_w2.reciprocal() * down_inv))
        if act_scale is not None:
            if self.fc31_act_scale is None:
                self.fc31_act_scale = nn.Parameter(act_scale, requires_grad=False)
            else:
                self.fc31_act_scale.copy_(act_scale)

    def _pack_chunk(
        self,
        weights: Mapping[str, torch.Tensor],
        slots: slice,
        pageout: Literal["dontneed", "pageout"] | None,
    ) -> None:
        h, i = self.spec.hidden, self.spec.intermediate
        experts = self._local_experts[slots]
        count = len(experts)
        # Fill [up | gate] directly on the destination device. The shared packer
        # interleaves gate/up in groups of 16 and swizzles the corresponding scales.
        fc1 = torch.empty_like(self.mega_fc1_weight[slots])
        fc2 = torch.empty_like(self.mega_fc2_weight[slots])
        fc1_sf = fc1.new_empty((count, 2 * i, h // NVFP4_SF_VEC_SIZE))
        fc2_sf = fc2.new_empty((count, h, i // NVFP4_SF_VEC_SIZE))
        for slot, expert in enumerate(experts):
            for proj, dst, dst_sf in (
                ("w3", fc1[slot, :i], fc1_sf[slot, :i]),
                ("w1", fc1[slot, i:], fc1_sf[slot, i:]),
                ("w2", fc2[slot], fc2_sf[slot]),
            ):
                weight = weights[f"{expert}.{proj}.weight"]
                scale = weights[f"{expert}.{proj}.weight_scale"]
                dst.copy_(weight.contiguous().view(torch.uint8), non_blocking=pageout is None)
                dst_sf.copy_(scale.contiguous().view(torch.uint8), non_blocking=True)
                if pageout and weight.device.type == "cpu" and weight.is_contiguous():
                    advise_tensor_pageout(weight, mode=pageout)

        packed = self.spec.pack_weights(
            fc1,
            fc1_sf,
            fc2,
            fc2_sf,
            num_slots=count,
            hidden=h,
            intermediate=i,
            expand_intermediate=2 * i,
        )
        self.mega_fc1_weight[slots].copy_(packed[0])
        self.mega_fc1_weight_sf[slots].copy_(packed[1])
        self.mega_fc2_weight[slots].copy_(packed[2])
        self.mega_fc2_weight_sf[slots].copy_(packed[3])

    @torch.no_grad()
    def load_weights(self, weights: Sequence[Mapping[str, torch.Tensor]]) -> None:
        """Load one layer's normalized ``<global expert id>.w{1,2,3}.*`` checkpoint keys."""
        if len(weights) != 1:
            raise ValueError("GLM MegaMoE expects one complete layer of expert weights")
        checkpoint = weights[0]
        self._validate_planes(checkpoint)
        self._load_scales(checkpoint)
        # Discrete GPUs normally reuse host pages. Opt into reclaiming them on hosts
        # with a tight memory budget; integrated GPUs always reclaim the shared pages.
        pageout: Literal["dontneed", "pageout"] | None = None
        if self.mega_fc1_weight.is_cuda:
            if is_device_integrated():
                pageout = "dontneed"
            elif os.environ.get("TLLM_PAGEOUT_HOST_WEIGHTS") in ("True", "true", "1", "yes", "y"):
                pageout = "pageout"
        for start in range(0, self.spec.local_experts, self._SLOT_CHUNK):
            self._pack_chunk(checkpoint, slice(start, start + self._SLOT_CHUNK), pageout)

    def cache_derived_state(self) -> None:
        """Bind the current parameters, including read-only GMS mappings, without writing them."""
        self.weight_view = self.spec.bind_module(self)

    def post_load_weights(self) -> None:
        """Real and dummy loads both populate the final parameter layout directly."""
        self.cache_derived_state()

    def pre_reload_weights(self) -> None:
        """Reject incremental refits before any packed expert weights are modified."""
        raise NotImplementedError("GLM MegaMoE only supports full initial weight loading")


def normalize_model_config(
    model_config: ModelConfig[PretrainedConfig],
) -> ModelConfig[PretrainedConfig]:
    """Normalize checkpoint names and the engine-facing config alias for GLM.

    - Legacy checkpoints name the fused q_a / kv_a projection ``fused_a`` in their
      per-module quant config; the modules call it ``kv_a_proj_with_mqa``.
    - Preserve the engine-facing ``deepseek_v32`` config alias for GLM's
      MLA attention with the DSA indexer.
    """
    if model_config.quant_config_dict is not None:
        model_config = copy.deepcopy(model_config)
        quant_config_dict = {}
        for key, val in model_config.quant_config_dict.items():
            key_split = key.split(".")
            if key_split[-1] == "fused_a":
                key = ".".join(key_split[:-1] + ["kv_a_proj_with_mqa"])
            quant_config_dict[key] = val
        model_config._frozen = False
        model_config.quant_config_dict = quant_config_dict
        model_config._frozen = True
    if model_config.pretrained_config.model_type == "glm_moe_dsa":
        model_config._frozen = False
        model_config.pretrained_config.model_type = "deepseek_v32"
        model_config._frozen = True
    return model_config


def load_weights(
    model: ModelingV2Glm52Nvfp4Sm107HighThroughput, weights: CheckpointWeights
) -> None:
    from ._weight_loader import Glm52WeightLoader

    Glm52WeightLoader(model).load_weights(weights)
