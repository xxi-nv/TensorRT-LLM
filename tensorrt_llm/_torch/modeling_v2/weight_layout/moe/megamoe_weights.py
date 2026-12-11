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
"""Bind the seven routed-expert planes shared by MegaMoE NVFP4 targets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoECuteDslWeightView,
    pack_megamoe_nvfp4_weights,
)

from .mega_moe import assert_megamoe_nvfp4_weights_match_layout, build_megamoe_nvfp4_launch_layout


@dataclass(frozen=True)
class MoEWeightsSpec:
    """Names refer to the loader's existing Parameters. Binding adds no tensor storage."""

    hidden: int
    intermediate: int
    local_experts: int

    pack_weights = staticmethod(pack_megamoe_nvfp4_weights)

    def bind_layer(self, w: Mapping[str, torch.Tensor]) -> MegaMoECuteDslWeightView:
        layout = build_megamoe_nvfp4_launch_layout(
            self.hidden, self.intermediate, self.local_experts
        )
        weights = MegaMoECuteDslWeightView(
            fc1_weight=w["mega_fc1_weight"],
            fc1_weight_sf=w["mega_fc1_weight_sf"],
            fc2_weight=w["mega_fc2_weight"],
            fc2_weight_sf=w["mega_fc2_weight_sf"],
            fc31_alpha=w["fc31_alpha"],
            fc2_alpha=w["fc2_alpha"],
            fc1_norm_const=w["fc1_norm_const"],
            layout=layout,
        )
        assert_megamoe_nvfp4_weights_match_layout(
            weights,
            layout,
            hidden=self.hidden,
            intermediate=self.intermediate,
            local_experts=self.local_experts,
        )
        return weights

    def bind_module(self, module: torch.nn.Module) -> MegaMoECuteDslWeightView:
        return self.bind_layer(dict(module.named_parameters(recurse=False, remove_duplicate=False)))
