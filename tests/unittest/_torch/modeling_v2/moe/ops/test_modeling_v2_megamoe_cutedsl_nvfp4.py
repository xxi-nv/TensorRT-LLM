# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts at the boundary between a target's loader and the CuTe DSL MegaMoE collective."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.moe.megamoe_cutedsl_nvfp4 import megamoe_cutedsl_nvfp4
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.megamoe_weights import (
    MegaMoECuteDslNvfp4WeightsSpec,
)
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    MegaMoeKernel,
    MegaMoeLaunchBucket,
    MegaMoeProblem,
    MegaMoEUgpuWeightLayout,
    pack_megamoe_nvfp4_weights,
)
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
from tensorrt_llm._torch.moe.fused_moe.mega_moe.ugpu_weights import (
    plan_packed_weight_layout,
    reorder_packed_weight,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.cpu_only
# Each n_split half must hold whole 128-row scale blocks.
HIDDEN, INTERMEDIATE, EXPERTS = 256, 128, 2
_PACKED_PLANES = ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf")
_SCALARS = ("fc31_alpha", "fc2_alpha", "fc1_norm_const")


def _raw_planes(
    hidden: int, intermediate: int, experts: int = EXPERTS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(0)

    def plane(*shape: int) -> torch.Tensor:
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng)

    return (
        plane(experts, 2 * intermediate, hidden // 2),
        plane(experts, 2 * intermediate, hidden // 16),
        plane(experts, hidden, intermediate // 2),
        plane(experts, hidden, intermediate // 16),
    )


@pytest.fixture
def raw_planes() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _raw_planes(HIDDEN, INTERMEDIATE)


@pytest.fixture
def packed(
    raw_planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, torch.Tensor]:
    fc1, fc1_sf, fc2, fc2_sf = pack_megamoe_nvfp4_weights(
        *raw_planes,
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
        fc31_alpha=torch.ones(EXPERTS, dtype=torch.float32),
        fc2_alpha=torch.ones(EXPERTS, dtype=torch.float32),
        fc1_norm_const=torch.ones(EXPERTS, dtype=torch.float32),
    )


def _place(
    packed: dict[str, torch.Tensor], placement: MegaMoEUgpuWeightLayout
) -> dict[str, torch.Tensor]:
    if placement == "none":
        return packed
    placed = packed.copy()
    for name in _PACKED_PLANES:
        source = packed[name]
        plan = plan_packed_weight_layout(source.shape, mode=placement, granularity=128)
        placed[name] = source.new_empty(plan.target_shape)
        reorder_packed_weight(source, placed[name], plan)
    return placed


@pytest.mark.parametrize("experts", [0, EXPERTS])
def test_packed_meta_matches_packer_with_padded_scales(experts: int) -> None:
    # FC1 and FC2 have different row counts and both scale grids need 128x4 padding.
    hidden, intermediate = 80, 48
    spec = MegaMoECuteDslNvfp4WeightsSpec(hidden, intermediate, experts)
    storage = {name: (shape, dtype) for name, shape, dtype in spec.storage_entries()}
    layout = megamoe_cutedsl_nvfp4.weight_layout(hidden, intermediate, experts)
    planes = pack_megamoe_nvfp4_weights(
        *_raw_planes(hidden, intermediate, experts),
        hidden=hidden,
        intermediate=intermediate,
        expand_intermediate=2 * intermediate,
        num_slots=experts,
    )
    for name, meta, actual in zip(_PACKED_PLANES, layout.packed_meta(), planes, strict=True):
        assert storage[name] == (actual.shape, actual.dtype)
        assert meta.is_meta
        assert meta.shape == actual.shape and meta.dtype == actual.dtype
        assert meta.stride() == actual.stride()


def test_bind_rejects_invalid_storage_with_correct_shape(packed: dict[str, torch.Tensor]) -> None:
    spec = MegaMoECuteDslNvfp4WeightsSpec(HIDDEN, INTERMEDIATE, EXPERTS)
    fc2 = packed["mega_fc2_weight"]
    offset = torch.empty(fc2.numel() + 1, dtype=fc2.dtype)[1:]
    for invalid, reason in (
        (offset.view_as(fc2), "alignment"),
        (fc2.view(torch.int8), "dtype"),
        (fc2[..., :1].expand_as(fc2), "strides"),
        (fc2.to("meta"), "device"),
    ):
        with pytest.raises(AssertionError, match=f"fc2_weight .*{reason}"):
            spec.bind_layer({**packed, "mega_fc2_weight": invalid})


@pytest.mark.parametrize(
    ("hidden", "intermediate", "experts"), [(256, 64, 2), (128, 128, 2), (256, 128, 0)]
)
def test_n_split_rejects_partial_scale_blocks_or_no_experts(
    hidden: int, intermediate: int, experts: int
) -> None:
    with pytest.raises(ValueError, match="n_split needs local experts"):
        megamoe_cutedsl_nvfp4.weight_layout(
            hidden, intermediate, experts, ugpu_weight_layout="n_split"
        )


def test_n_split_layout_matches_placed_bytes(
    raw_planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    packed: dict[str, torch.Tensor],
) -> None:
    layout = megamoe_cutedsl_nvfp4.weight_layout(
        HIDDEN, INTERMEDIATE, EXPERTS, ugpu_weight_layout="n_split"
    )
    placed = _place(packed, "n_split")
    w3_w1, w3_w1_sf, w2, w2_sf = raw_planes
    fc1, fc1_sf, _ = layout.apply_fc1(w3_w1, w3_w1_sf.view(torch.float8_e4m3fn))
    fc2, fc2_sf, _ = layout.apply_fc2(w2, w2_sf.view(torch.float8_e4m3fn))
    for name, expected in zip(_PACKED_PLANES, (fc1, fc1_sf, fc2, fc2_sf), strict=True):
        torch.testing.assert_close(placed[name], expected)
        # Reshaping alone has the right metadata but keeps each expert's halves together.
        assert not torch.equal(packed[name].view_as(expected), expected), name


@pytest.mark.parametrize("name", (*_PACKED_PLANES, *_SCALARS))
def test_n_split_bind_rejects_wrong_plane(packed: dict[str, torch.Tensor], name: str) -> None:
    placed = _place(packed, "n_split")
    if name in _PACKED_PLANES:
        placed[name] = packed[name]
        error = f"{name.removeprefix('mega_')} shape"
    else:
        placed[name] = packed[name].repeat(2)
        error = f"{name} must be FP32 per slot"
    spec = MegaMoECuteDslNvfp4WeightsSpec(
        HIDDEN, INTERMEDIATE, EXPERTS, ugpu_weight_layout="n_split"
    )
    with pytest.raises(AssertionError, match=error):
        spec.bind_layer(placed)


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch) -> MegaMoeLaunchBucket:
    """Real CPU staging and result views; only the device entry point is a stand-in."""
    for name in ("set_active_megamoe_cute_weight_cache", "set_active_megamoe_cute_buffer_cache"):
        monkeypatch.setattr(op, name, Mock(), raising=False)
    cap, top_k = 8, 2
    problem = MegaMoeProblem(
        world_size=2,
        local_rank=0,
        top_k=top_k,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        local_experts=EXPERTS,
        apply_topk_in_fc1=True,
    )
    plane_offset = 16
    size = plane_offset + cap * top_k * HIDDEN * torch.bfloat16.itemsize
    buffers = MegaMoeBuffers(
        torch.zeros(cap, HIDDEN // 2, dtype=torch.uint8),
        torch.zeros(cap, HIDDEN // 16, dtype=torch.uint8),
        torch.ones(cap, top_k, dtype=torch.float32),
        torch.empty(cap, 1, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(size, dtype=torch.uint8),
        (0, 4096),
        torch.zeros(cap, top_k, dtype=torch.int64),
    )

    def write_output(kernel, inputs, weights, rows, deferred):
        if deferred:
            inputs.shared_workspace[plane_offset:].view(torch.bfloat16).fill_(5)
        else:
            inputs.combine_output[:rows].fill_(7)

    kernel = MegaMoeKernel(
        problem,
        cap,
        False,
        op.MegaMoeKernelProperties(size, True, False),
        Mock(side_effect=write_output),
        deferred_offset=plane_offset,
    )
    return MegaMoeLaunchBucket(kernel, buffers, {}, {})


@pytest.mark.parametrize("placement,rows", [("none", 2), ("expert_half", 0), ("n_split", 2)])
def test_collective_stages_local_rows_and_clears_the_tail_even_on_an_empty_rank(
    packed: dict[str, torch.Tensor],
    bucket: MegaMoeLaunchBucket,
    placement: MegaMoEUgpuWeightLayout,
    rows: int,
) -> None:
    spec = MegaMoECuteDslNvfp4WeightsSpec(
        HIDDEN, INTERMEDIATE, EXPERTS, ugpu_weight_layout=placement
    )
    placed = _place(packed, placement)
    weights = spec.bind_layer(placed)
    assert weights.fc1_weight is placed["mega_fc1_weight"]
    assert weights.fc31_alpha is packed["fc31_alpha"]
    assert weights.fc2_alpha is packed["fc2_alpha"]
    assert weights.fc1_norm_const is packed["fc1_norm_const"]
    max_t, top_k = bucket.kernel.capacity, bucket.kernel.problem.top_k
    x = torch.arange(rows * HIDDEN // 2, dtype=torch.uint8).reshape(rows, HIDDEN // 2)
    x_sf = torch.arange(rows * HIDDEN // 16, dtype=torch.uint8).reshape(rows, HIDDEN // 16)
    ids = torch.tensor([[3, 0], [1, 2]], dtype=torch.int32)[:rows]
    scores = torch.tensor([[0.75, 0.25], [0.125, 0.875]], dtype=torch.float32)[:rows]
    expected_ids = torch.full((max_t, top_k), -1, dtype=torch.int64)
    expected_scores = torch.zeros(max_t, top_k, dtype=torch.float32)
    expected_ids[:rows] = ids
    expected_scores[:rows] = scores
    launch = bucket.kernel.run
    assert isinstance(launch, Mock)

    def run(view: MegaMoECuteDslWeightView, expected: MegaMoEUgpuWeightLayout) -> torch.Tensor:
        problem = replace(bucket.kernel.problem, ugpu_weight_layout=expected)
        return megamoe_cutedsl_nvfp4(
            bucket=replace(bucket, kernel=replace(bucket.kernel, problem=problem)),
            x=x,
            x_sf=x_sf,
            topk_idx=ids,
            topk_weights=scores,
            weight_view=view,
            num_tokens=rows,
            apply_topk_in_fc1=True,
        )

    layout = megamoe_cutedsl_nvfp4.weight_layout(
        HIDDEN, INTERMEDIATE, EXPERTS, ugpu_weight_layout=placement
    )
    other_order = replace(layout, fc1_half_order="gate_up")
    other_placement = "none" if placement == "n_split" else "n_split"
    with validating(megamoe_cutedsl_nvfp4):
        with pytest.raises(AssertionError, match="fingerprint"):
            run(replace(weights, layout=other_order), placement)
        with pytest.raises(AssertionError, match="fingerprint"):
            run(weights, other_placement)
        launch.assert_not_called()
        result = run(weights, placement)

    launch.assert_called_once()
    _, staged, operands, n, deferred = launch.call_args.args
    assert operands is weights and n == rows and not deferred
    assert result.shape == (rows, HIDDEN) and (result == 7).all()
    assert torch.equal(staged.activation[:rows], x)
    assert torch.equal(staged.activation_sf[:rows], x_sf)
    torch.testing.assert_close(staged.topk_idx_local, expected_ids)
    torch.testing.assert_close(staged.topk_weights, expected_scores, rtol=0, atol=0)


def test_direct_and_deferred_are_per_launch(bucket: MegaMoeLaunchBucket, packed) -> None:
    bufs = bucket.bufs
    ids = torch.full_like(bufs.topk_idx_local, -1)
    scores = torch.zeros_like(bufs.topk_weights)
    ids[:2] = 1
    scores[:2] = 0.5
    args = dict(
        x=bufs.activation,
        x_sf=bufs.activation_sf,
        topk_idx=ids,
        topk_weights=scores,
        weight_view=MegaMoECuteDslNvfp4WeightsSpec(HIDDEN, INTERMEDIATE, EXPERTS).bind_layer(
            packed
        ),
        num_tokens=2,
        apply_topk_in_fc1=True,
        staged=True,
    )
    launch = bucket.kernel.run
    assert isinstance(launch, Mock)
    for override, reason in (
        (dict(x=bufs.activation.clone()), "selected bucket"),
        (dict(topk_idx=ids[:2]), "entire launch bucket"),
        (dict(apply_topk_in_fc1=False), "weight placement"),
        (dict(num_tokens=9), "cannot fit"),
        (dict(num_tokens=0, defer_topk_reduce=True), "weighted top-k"),
    ):
        with pytest.raises(ValueError, match=reason):
            megamoe_cutedsl_nvfp4(bucket=bucket, **{**args, **override})
    short = replace(bucket, kernel=replace(bucket.kernel, deferred_offset=32))
    with pytest.raises(ValueError, match="exceeds"):
        megamoe_cutedsl_nvfp4(bucket=short, defer_topk_reduce=True, **args)
    launch.assert_not_called()
    with validating(megamoe_cutedsl_nvfp4):
        plane = megamoe_cutedsl_nvfp4(bucket=bucket, defer_topk_reduce=True, **args)
        assert plane.shape == (2, 2, HIDDEN) and (plane == 5).all()
        assert plane.data_ptr() == bufs.shared_workspace.data_ptr() + 16
        assert launch.call_args.args[1].topk_idx_local is ids
        reduced = megamoe_cutedsl_nvfp4(
            bucket=bucket,
            x=bufs.activation[:1],
            x_sf=bufs.activation_sf[:1],
            topk_idx=ids[:1],
            topk_weights=scores[:1],
            weight_view=args["weight_view"],
            num_tokens=1,
            apply_topk_in_fc1=True,
        )
    assert reduced.shape == (1, HIDDEN) and (reduced == 7).all()
    assert launch.call_args.args[1] is bufs
    assert (bufs.topk_idx_local[1:] == -1).all() and (bufs.topk_weights[1:] == 0).all()
