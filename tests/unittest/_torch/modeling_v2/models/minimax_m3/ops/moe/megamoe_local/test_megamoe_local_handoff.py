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
from test_megamoe_local_runner import _run, _staging_backend

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import local_impl

pytestmark = pytest.mark.cpu_only


def _operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor([[1, 0], [0, 1], [0, 1]], dtype=torch.int32),
        torch.tensor([[0.75, 0.25], [0.125, 0.875], [0.5, 0.5]], dtype=torch.float32),
        torch.arange(3 * 32, dtype=torch.uint8).reshape(3, 32),
        torch.arange(3 * 4, dtype=torch.uint8).reshape(3, 4),
    )


@pytest.mark.parametrize("routing", ["unfused", "routeq", "prestaged"])
def test_pad_mask_applies_to_one_launch_without_changing_the_activation(
    monkeypatch: pytest.MonkeyPatch, routing: str
) -> None:
    backend, _, launches, stage_calls = _staging_backend(monkeypatch)
    ids, weights, activation, sf = _operands()
    rows = len(ids)
    backend._prestaged_route_quant = None
    backend.routing_method = SimpleNamespace(
        experts_per_token=2,
        routing_impl=SimpleNamespace(top_k=2, routed_scaling_factor=1.0),
        e_score_correction_bias=torch.zeros(2),
    )
    backend._route_quant_port_enabled = backend._route_quant_split_tail_enabled = False
    backend._route_quant_empty_stage = {}
    backend.fc31_input_scale = torch.ones(1)
    staged_masks: list[torch.Tensor | None] = []

    def stage(
        _scores: torch.Tensor,
        _bias: torch.Tensor,
        _x: torch.Tensor,
        _scale: torch.Tensor,
        _top_k: int,
        _factor: float,
        rows0: int,
        ids_out: torch.Tensor,
        weights_out: torch.Tensor,
        fp4_out: torch.Tensor,
        sf_out: torch.Tensor,
        *_empty: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> None:
        """Stand in for the fused CUDA producer, before the shared backend reads the bucket."""
        staged_masks.append(pad_mask)
        ids_out.fill_(-1)[:rows0].copy_(ids)
        weights_out.zero_()[:rows0].copy_(weights)
        fp4_out[:rows0].copy_(activation)
        sf_out[:rows0].copy_(sf)
        if pad_mask is not None:
            pad = pad_mask.bool()
            ids_out[:rows0][pad] = -1
            weights_out[:rows0][pad] = 0

    monkeypatch.setattr(backend, "_route_quant_decline_reason", lambda x, logits: None)
    monkeypatch.setattr(
        local_impl, "family_ops", lambda: SimpleNamespace(noaux_tc_fp4_quantize_stage_out=stage)
    )
    x, logits = torch.zeros(rows, 64, dtype=torch.bfloat16), torch.zeros(rows, 2)

    def run() -> None:
        if routing == "unfused":
            _run(backend, ids, weights, x, None)
            return
        staged = backend.try_fused_route_quant(x, logits)
        assert staged is not None
        _run(
            backend, staged.token_selected_experts, staged.token_final_scales, staged.x, staged.x_sf
        )

    if routing == "unfused":
        # With no cached bucket, the BF16 path quantizes separately before staging routes.
        backend._local_staging_cache = {}
        monkeypatch.setattr(backend, "quantize_input", lambda x: (activation, sf))
    elif routing == "prestaged":
        # The shared-expert path prestages before the experts' pad-mask hook.
        backend.prestage_route_quant(x, logits, rows)
    mask = torch.tensor([0, 1, 0], dtype=torch.uint8)
    backend.set_pad_mask(mask)
    run()
    (launch,) = launches
    assert launch["num_tokens"] == rows
    assert launch["topk_idx"][:rows].tolist() == [[1, 0], [-1, -1], [0, 1]]
    assert launch["topk_weights"][:rows].tolist() == [[0.75, 0.25], [0.0, 0.0], [0.5, 0.5]]
    assert torch.equal(launch["activation"][:rows], activation)
    assert torch.equal(launch["activation_sf"][:rows], sf)
    if routing == "prestaged":
        assert staged_masks == [None]
    elif routing == "routeq":
        (staged_mask,) = staged_masks
        assert staged_mask is not None and torch.equal(staged_mask, mask)
        assert not stage_calls

    # The same input addresses on the next step must not reuse the masked routes.
    run()
    assert launches[1]["topk_idx"][1].tolist() == [0, 1]
    assert launches[1]["topk_weights"][1].tolist() == [0.125, 0.875]


def test_wrong_size_mask_is_rejected_and_discarded(monkeypatch: pytest.MonkeyPatch) -> None:
    backend, _, launches, _ = _staging_backend(monkeypatch)
    backend.set_pad_mask(torch.ones(4, dtype=torch.uint8))
    with pytest.raises(ValueError, match="pad mask has 4 rows, the launch 3"):
        _run(backend, *_operands())
    assert not launches
    _run(backend, *_operands())
    assert len(launches) == 1
