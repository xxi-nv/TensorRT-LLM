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
"""Weight packing and binding for the MiniMax DEP routed experts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tensorrt_llm._torch.modeling_v2.weight_layout.moe.megamoe_weights import (
    MegaMoECuteDslNvfp4WeightsSpec,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import TrtllmCutedslMegaMoeNvfp4Impl


def moe_weights_spec(backend: TrtllmCutedslMegaMoeNvfp4Impl) -> MegaMoECuteDslNvfp4WeightsSpec:
    """Describe the loader's packed planes from the backend's geometry and placement."""
    return MegaMoECuteDslNvfp4WeightsSpec(
        backend.hidden_size,
        int(backend.intermediate_size_per_partition),
        backend.compute_slot_count,
        ugpu_weight_layout=backend.ugpu_weight_layout,
    )
