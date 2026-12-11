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
"""DeepGEMM MXFP8-by-MXFP4 fused expert-parallel MoE."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from tensorrt_llm.deep_gemm.mega import SymmBuffer


class DeepGemmMegaMoeInputs(NamedTuple):
    x: torch.Tensor
    x_sf: torch.Tensor | None
    expert_ids: torch.Tensor
    expert_weights: torch.Tensor


def run_deepgemm_mega_moe(
    inputs: DeepGemmMegaMoeInputs | None,
    output: torch.Tensor,
    *,
    workspace: SymmBuffer,
    fc1: tuple[torch.Tensor, torch.Tensor],
    fc2: tuple[torch.Tensor, torch.Tensor],
    activation: str,
    activation_clamp: float | None,
    fast_math: bool,
    situ_beta: float | None,
    situ_linear_beta: float | None,
    deep_gemm: ModuleType,
) -> None:
    """Stage local rows and launch DeepGEMM's EP collective on every rank.

    The caller supplies an already rendezvoused SymmBuffer, DG-transformed
    (weight, scale) pairs, and a BF16 output. All ranks participate even if
    their local output has zero rows. Warmup can omit inputs to launch on a
    workspace it has already filled with masked routes.
    """
    rows = output.shape[0]
    if inputs is not None and rows:
        x, x_sf, expert_ids, expert_weights = inputs
        if x_sf is None:
            prepare = getattr(torch.ops.trtllm, "megamoe_prepare", None)
            if prepare is None:
                raise ValueError("MegaMoEDeepGemm requires x_sf from quantize_input")
            prepare(
                x.to(torch.bfloat16).contiguous(),
                expert_ids.contiguous(),
                expert_weights.contiguous(),
                workspace.x,
                workspace.x_sf,
                workspace.topk_idx,
                workspace.topk_weights,
            )
        else:
            workspace.x[:rows].copy_(x)
            workspace.x_sf[:rows].copy_(x_sf)
            workspace.topk_idx[:rows].copy_(expert_ids.to(torch.int64))
            workspace.topk_weights[:rows].copy_(expert_weights.to(torch.float32))

    deep_gemm.fp8_fp4_mega_moe(
        output,
        fc1,
        fc2,
        workspace,
        activation=activation,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
