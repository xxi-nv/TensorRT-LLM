# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage and launch one bucket of pre-routed MegaMoE NVFP4 experts over the EP group."""

from __future__ import annotations

from collections.abc import Callable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
    assert_megamoe_nvfp4_weights_match_layout,
    build_megamoe_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    run_cutedsl_megamoe,
)


class MegaMoeNvfp4(OpWrapper):
    """The target supplies the launch bucket, its runner, and the layer's bound weights.

    Each EP rank enters the same bucket, including ranks with no local tokens. The
    runner determines the activation and whether to return the weighted top-k
    plane for a subsequent fused reduction.
    """

    weight_layout = staticmethod(build_megamoe_nvfp4_launch_layout)

    def __call__(
        self,
        *,
        bufs: MegaMoeBuffers,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        weight_view: MegaMoECuteDslWeightView,
        num_tokens: int,
        top_k: int,
        hidden: int,
        intermediate: int,
        local_experts: int,
        output_dtype: torch.dtype,
        world_size: int,
        local_rank: int,
        launch_max_T: int,
        launch: Callable,
        **staging,
    ) -> torch.Tensor:
        return run_cutedsl_megamoe(
            bufs=bufs,
            x=x,
            x_sf=x_sf,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            weight_view=weight_view,
            num_tokens=num_tokens,
            top_k=top_k,
            hidden=hidden,
            intermediate=intermediate,
            local_experts=local_experts,
            output_dtype=output_dtype,
            world_size=world_size,
            local_rank=local_rank,
            launch_max_T=launch_max_T,
            launch=launch,
            **staging,
        )

    def is_valid(
        self,
        *,
        weight_view,
        hidden,
        intermediate,
        local_experts,
        x,
        x_sf,
        topk_idx,
        topk_weights,
        num_tokens,
        top_k,
        launch_max_T,
        staged=False,
        **kwargs,
    ):
        layout = self.weight_layout(hidden, intermediate, local_experts)
        assert_megamoe_nvfp4_weights_match_layout(
            weight_view,
            layout,
            hidden=hidden,
            intermediate=intermediate,
            local_experts=local_experts,
        )
        rows = launch_max_T if staged else num_tokens
        assert 0 <= num_tokens <= launch_max_T
        assert x.shape == (rows, hidden // 2)
        assert x_sf.shape == (rows, ((hidden + 63) // 64) * 4)
        assert topk_idx.shape == topk_weights.shape == (rows, top_k)
        assert x.dtype in (torch.uint8, torch.float4_e2m1fn_x2)
        assert x_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
        assert topk_idx.dtype in (torch.int32, torch.int64) and topk_weights.dtype == torch.float32
        assert (
            x.device
            == x_sf.device
            == topk_idx.device
            == topk_weights.device
            == weight_view.fc1_weight.device
        )

    def reference(
        self,
        x,
        slot_ids,
        routing_weights,
        expert,
        *,
        situ=None,
        clamp=None,
        gate_sigmoid_scale=1.0,
        linear_offset=0.0,
        apply_topk_in_fc1=False,
        deferred=False,
    ):
        """FP32 reference from dequantized inputs and original experts in physical slot order.

        expert(slot) supplies dequantized gate/up/down matrices and that expert's
        FC2 input quantization multiplier. Deferred reduction retains one weighted
        FC2 result per pick. Negative slots are padding.
        """
        from .fp4_block_scale_moe_runner import quantize_nvfp4

        out = x.new_zeros((*slot_ids.shape, x.shape[-1]), dtype=torch.float32)
        with true_fp32_matmul():
            for slot in slot_ids.unique().tolist():
                if slot < 0:
                    continue
                rows, picks = torch.where(slot_ids == slot)
                w_gate, w_up, w_down, fc2_scale = expert(slot)
                gate = x[rows].float() @ w_gate.float().T
                up = x[rows].float() @ w_up.float().T
                if situ is not None:
                    gate_beta, up_beta = situ
                    act = gate_beta * torch.tanh(gate / gate_beta) * torch.sigmoid(gate)
                    act = act * (up if up_beta is None else up_beta * torch.tanh(up / up_beta))
                else:
                    if clamp is not None:
                        gate = gate.clamp(max=clamp)
                        up = up.clamp(-clamp, clamp)
                    act = gate * torch.sigmoid(gate * gate_sigmoid_scale) * (up + linear_offset)
                scores = routing_weights[rows, picks, None]
                if apply_topk_in_fc1:
                    act = act * scores
                y = (quantize_nvfp4(act, fc2_scale) / fc2_scale) @ w_down.float().T
                out[rows, picks] = y if apply_topk_in_fc1 else y * scores
        return out if deferred else out.sum(dim=1)


megamoe_nvfp4 = MegaMoeNvfp4()
