# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MiniMax's local route-quant and pad-mask handoffs to the shared MegaMoE launch."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local.local_impl import (
    MegaMoECuteDslLocal,
    _route_quant_key,
)
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext
from tensorrt_llm._torch.moe.fused_moe.mega_moe import TrtllmCutedslMegaMoeNvfp4Impl

pytestmark = pytest.mark.cpu_only


def _backend():
    backend = MegaMoECuteDslLocal.__new__(MegaMoECuteDslLocal)
    torch.nn.Module.__init__(backend)
    return backend


def test_prestaged_route_quant_hands_the_scheduler_the_registered_bucket_views(monkeypatch):
    backend = _backend()
    backend.routing_method = SimpleNamespace(routing_impl=SimpleNamespace(top_k=2))
    backend._maxt_buckets = (4,)
    backend.tactic_autotune = False
    backend._active_launch_max_tokens = 4
    bufs = SimpleNamespace(
        topk_idx_local=torch.empty(4, 2, dtype=torch.int32),
        topk_weights=torch.empty(4, 2),
        activation=torch.empty(4, 32, dtype=torch.uint8),
        activation_sf=torch.empty(4, 4, dtype=torch.uint8),
    )
    monkeypatch.setattr(backend, "_acquire_buffers", lambda **kwargs: bufs)
    x, logits = torch.empty(3, 64, dtype=torch.bfloat16), torch.empty(3, 4)
    staged = (
        bufs.topk_idx_local[:3],
        bufs.topk_weights[:3],
        bufs.activation[:3],
        bufs.activation_sf[:3],
    )
    backend._prestaged_route_quant = (_route_quant_key(x, logits), staged)

    result = backend.try_fused_route_quant(x, logits)

    assert result.token_selected_experts is staged[0] and result.token_final_scales is staged[1]
    assert result.x is staged[2] and result.x_sf is staged[3]
    assert backend._prestaged[0] is bufs.topk_idx_local
    assert all(actual is expected for actual, expected in zip(backend._prestaged[1:], staged))
    assert backend._quantized_into.activation is bufs.activation
    assert backend._quantized_into.x is result.x
    assert backend._prestaged_route_quant is None


def test_unfused_route_masks_padding_before_the_launch_and_consumes_the_mask(monkeypatch):
    backend = _backend()
    backend.apply_topk_in_fc1 = False
    backend.set_pad_mask(torch.tensor([0, 1], dtype=torch.uint8))
    ctx = MoERunContext(
        token_selected_experts=torch.tensor([[2, 1], [1, 3]], dtype=torch.int32),
        token_final_scales=torch.tensor([[0.5, 0.5], [0.75, 0.25]]),
        x=torch.empty(2, 32, dtype=torch.bfloat16),
        x_sf=None,
    )
    monkeypatch.setattr(TrtllmCutedslMegaMoeNvfp4Impl, "run_moe", lambda self, ctx, **kwargs: ctx)

    masked = backend.run_moe(ctx)
    assert masked.token_selected_experts.tolist() == [[2, 1], [-1, -1]]
    assert masked.token_final_scales.tolist() == [[0.5, 0.5], [0.0, 0.0]]
    assert backend.run_moe(ctx) is ctx
    assert ctx.token_selected_experts[1].tolist() == [1, 3]
