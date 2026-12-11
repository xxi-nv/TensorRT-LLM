# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts at the boundary between a target's loader and the MegaMoE collective."""

from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.moe.megamoe_nvfp4 import megamoe_nvfp4
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.megamoe_weights import MoEWeightsSpec
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import MegaMoeBuffers, pack_megamoe_nvfp4_weights

pytestmark = pytest.mark.cpu_only
HIDDEN, INTERMEDIATE, EXPERTS = 128, 64, 2


@pytest.fixture
def packed():
    fc1, fc1_sf, fc2, fc2_sf = pack_megamoe_nvfp4_weights(
        torch.zeros(EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8),
        torch.zeros(EXPERTS, 2 * INTERMEDIATE, HIDDEN // 16, dtype=torch.uint8),
        torch.zeros(EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8),
        torch.zeros(EXPERTS, HIDDEN, INTERMEDIATE // 16, dtype=torch.uint8),
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        expand_intermediate=2 * INTERMEDIATE,
        num_slots=EXPERTS,
    )
    return dict(
        mega_fc1_weight=fc1,
        mega_fc1_weight_sf=fc1_sf,
        mega_fc2_weight=fc2,
        mega_fc2_weight_sf=fc2_sf,
        fc31_alpha=torch.ones(EXPERTS),
        fc2_alpha=torch.ones(EXPERTS),
        fc1_norm_const=torch.ones(EXPERTS),
    )


def test_bind_rejects_misaligned_contiguous_operand(packed):
    fc2 = packed["mega_fc2_weight"]
    offset = torch.empty(fc2.numel() + 1, dtype=fc2.dtype)[1:]
    packed["mega_fc2_weight"] = offset.view_as(fc2)
    with pytest.raises(AssertionError, match="alignment"):
        MoEWeightsSpec(HIDDEN, INTERMEDIATE, EXPERTS).bind_layer(packed)


def test_launch_layout_and_empty_rank(packed):
    weights = MoEWeightsSpec(HIDDEN, INTERMEDIATE, EXPERTS).bind_layer(packed)
    max_t, top_k, rows = 8, 2, 0
    buffers = MegaMoeBuffers(
        torch.empty(max_t, HIDDEN // 2, dtype=torch.uint8),
        torch.empty(max_t, HIDDEN // 16, dtype=torch.uint8),
        torch.ones(max_t, top_k),
        torch.empty(max_t, 1, HIDDEN, dtype=torch.bfloat16),
        torch.empty(16, dtype=torch.uint8),
        (0, 4096),
        torch.zeros(max_t, top_k, dtype=torch.int64),
    )
    calls = []

    def launch(**kwargs):
        calls.append(kwargs)
        return kwargs["combine_output"][:rows, 0]

    inputs = dict(
        bufs=buffers,
        x=buffers.activation[:rows],
        x_sf=buffers.activation_sf[:rows],
        topk_idx=torch.zeros(rows, top_k, dtype=torch.int32),
        topk_weights=torch.empty(rows, top_k),
        num_tokens=rows,
        top_k=top_k,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        local_experts=EXPERTS,
        output_dtype=torch.bfloat16,
        world_size=2,
        local_rank=0,
        launch_max_T=max_t,
        launch=launch,
    )
    megamoe_nvfp4.is_valid(weight_view=weights, **inputs)
    other_order = replace(weights.layout, fc1_half_order="gate_up")
    with pytest.raises(AssertionError, match="fingerprint"):
        megamoe_nvfp4.is_valid(weight_view=replace(weights, layout=other_order), **inputs)
    out = megamoe_nvfp4(weight_view=weights, **inputs)
    assert out.shape == (0, HIDDEN)
    assert len(calls) == 1 and calls[0]["weight_view"] is weights
    assert (buffers.topk_idx_local == -1).all() and (buffers.topk_weights == 0).all()
