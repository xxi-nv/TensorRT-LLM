# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM's fused producer and the consumer of its already-weighted top-k plane."""

from importlib import import_module

import pytest
import torch

import tensorrt_llm  # noqa: F401

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The high-throughput GLM target requires SM107",
)


@pytest.fixture(scope="module")
def ops():
    return import_module(
        "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa."
        "glm_5_2_nvfp4__sm_107__high_throughput.ops.moe.megamoe"
    )


def test_route_quant_reference_and_masked_tail(ops):
    op = ops.glm_route_quant_nvfp4
    for cell in op.CELLS:
        rows, k = cell.spec["rows"], cell.spec["topk"]
        # Exact E2M1 values under a unit scale avoid ambiguous midpoint rounding.
        x = torch.tensor([6.0, -3.0, 1.0, 0.5], device="cuda", dtype=torch.bfloat16).repeat(
            rows, 1536
        )
        args = (
            torch.zeros(rows, 256, device="cuda"),
            torch.arange(256, dtype=torch.float32, device="cuda") / 256,
            x,
            torch.ones((), device="cuda"),
            2.5,
        )
        outputs = [
            torch.zeros(rows + 1, k, device="cuda"),
            torch.full((rows + 1, k), -1, dtype=torch.int32, device="cuda"),
            torch.zeros(rows + 1, 3072, dtype=torch.uint8, device="cuda"),
            torch.zeros(rows + 1, 384, dtype=torch.uint8, device="cuda"),
        ]
        expected = [t.clone() for t in outputs]
        op.reference(*args, *(t[:rows] for t in expected))
        with validating(op):
            op(*args, *(t[:rows] for t in outputs))
            with pytest.raises(AssertionError):
                op(*args, *(t[:rows] for t in outputs[:-1]), outputs[-1][:rows, :-1])
        for actual, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 7, 20, 56, 60, 120])
@pytest.mark.parametrize("topk", [8, 16])
def test_fused_route_quant_matches_separate_ops(ops, rows: int, topk: int):
    torch.manual_seed(123)
    scores = torch.randn(rows, 256, dtype=torch.float32, device="cuda")
    bias = torch.randn(256, dtype=torch.float32, device="cuda")
    hidden = torch.randn(rows, 6144, dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor([448.0 * 6.0 / 8.0], dtype=torch.float32, device="cuda")
    values = torch.empty(rows, topk, dtype=torch.float32, device="cuda")
    indices = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
    packed = torch.empty(rows, 6144 // 2, dtype=torch.uint8, device="cuda")
    scales = torch.empty(rows, 6144 // 16, dtype=torch.uint8, device="cuda")

    def fused():
        ops.glm_route_quant_nvfp4(scores, bias, hidden, scale, 2.5, values, indices, packed, scales)

    with validating(ops.glm_route_quant_nvfp4):
        fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused()
    # Replay with new inputs; zeros also exercise routing tie handling.
    for tied in (False, True):
        scores.copy_(torch.zeros_like(scores) if tied else torch.randn_like(scores))
        bias.copy_(torch.zeros_like(bias) if tied else torch.randn_like(bias))
        hidden.copy_(torch.randn_like(hidden))
        graph.replay()
        expected_values, expected_indices = torch.ops.trtllm.noaux_tc_op(
            scores, bias, 1, 1, topk, 2.5
        )
        expected_packed, expected_scales = torch.ops.trtllm.fp4_quantize(
            hidden, scale, 16, False, False
        )
        torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
        torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
        torch.testing.assert_close(packed, expected_packed.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(
            scales.reshape(-1), expected_scales.view(torch.uint8).reshape(-1), rtol=0, atol=0
        )


def test_deferred_topk_add_and_norm(ops):
    op = ops.glm_topk_reduce_add_rmsnorm
    for cell in op.CELLS:
        rows, k, h = (cell.spec[key] for key in ("rows", "topk", "hidden"))
        rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

        plane, shared, residual, weight = rand(rows, k, h), rand(rows, h), rand(rows, h), rand(h)
        ref_shared, ref_residual = shared.clone(), residual.clone()
        op.reference(plane, ref_shared, ref_residual, weight, 1e-6, enable_pdl=True)
        with validating(op):
            with pytest.raises(AssertionError, match="alias"):
                op(plane, shared, shared, weight, 1e-6, enable_pdl=True)
            op(plane, shared, residual, weight, 1e-6, enable_pdl=True)
        torch.testing.assert_close(residual, ref_residual, rtol=0, atol=0)
        torch.testing.assert_close(shared, ref_shared)
