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
"""Describe and bind the seven routed-expert planes shared by MegaMoE NVFP4 targets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoECuteDslWeightView,
    MegaMoEUgpuWeightLayout,
    pack_megamoe_nvfp4_weights,
)

from .mega_moe import (
    assert_megamoe_nvfp4_weights_match_layout,
    build_megamoe_cutedsl_nvfp4_launch_layout,
)


@dataclass(frozen=True)
class MegaMoECuteDslNvfp4WeightsSpec:
    """Names refer to the loader's existing Parameters. Binding adds no tensor storage."""

    hidden: int
    intermediate: int
    local_experts: int
    ugpu_weight_layout: MegaMoEUgpuWeightLayout = "none"

    # The backend places the packed byte planes after the packer produces them.
    pack_weights = staticmethod(pack_megamoe_nvfp4_weights)

    def storage_entries(self) -> Iterator[tuple[str, tuple[int, ...], torch.dtype]]:
        """Yield each plane's name, shape and dtype before uGPU placement."""
        from tensorrt_llm._torch.moe.kernels.megamoe_scheduler.sami.geometry import BundleLayout

        bundle = BundleLayout.create(hidden=self.hidden, intermediate=self.intermediate)
        for plane in bundle.planes:
            storage = plane.storage
            if storage is None:
                raise ValueError(f"{plane.name} has no canonical storage view")
            # Per-slot views retain the trailing dimensions even for an empty expert bank.
            shape = (self.local_experts, *storage.shape)
            yield plane.name, shape, getattr(torch, storage.dtype)

    def bind_layer(self, w: Mapping[str, torch.Tensor]) -> MegaMoECuteDslWeightView:
        layout = build_megamoe_cutedsl_nvfp4_launch_layout(
            self.hidden,
            self.intermediate,
            self.local_experts,
            ugpu_weight_layout=self.ugpu_weight_layout,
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
        assert_megamoe_nvfp4_weights_match_layout(weights, layout)
        return weights

    def bind_module(self, module: torch.nn.Module) -> MegaMoECuteDslWeightView:
        return self.bind_layer(dict(module.named_parameters(recurse=False, remove_duplicate=False)))
