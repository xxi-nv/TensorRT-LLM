# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM's SM107 MegaMoE kernel binding, checkpoint operands and four-rank execution."""

import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import tensorrt_llm  # noqa: F401
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import MegaMoeProblem

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
MV2_TESTS = str(Path(__file__).resolve().parents[5])
TARGET = "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The high-throughput GLM target requires SM107",
)


@pytest.mark.parametrize("bucket", [32, 64, 128, 192])
def test_runner_builds_its_phase_interleave_genphase_kernel(bucket: int) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as megamoe_op

    if not megamoe_op.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip(str(megamoe_op.MEGAMOE_OP_UNAVAILABLE_REASON))
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.ops.moe import (  # noqa: E501
        megamoe_runner as glm_runner,
    )

    problem = MegaMoeProblem(
        local_rank=0,
        world_size=4,
        top_k=8,
        local_experts=64,
        hidden=6144,
        intermediate=2048,
        apply_topk_in_fc1=True,
    )
    reduce = megamoe_op._sm107_use_in_kernel_fc2_reduce(bucket, True)
    bound = glm_runner.bind_glm_kernel(problem, bucket, reduce)
    runner = glm_runner.get_rubin_runner(
        **glm_runner._runner_args(problem, bucket, reduce), defer_topk_reduce=False
    )
    tactic = runner._default_tactic(bucket)
    assert tactic == megamoe_op._unpack_tactic(glm_runner._GLM_GENPHASE_TACTICS[bucket])
    kernel = runner._build_kernel_once(tactic)
    assert kernel.schedule_mode == "phase_interleave"
    assert bound.properties.shared_workspace_bytes == kernel.get_workspace_sizes()[1]
    assert bound.properties.supports_direct_inputs
    assert bound.in_kernel_fc2_reduce == (bucket == 32)
    if bucket == 32:
        assert bound.deferred_offset is None
    else:
        assert bound.deferred_offset == kernel.pre_reduced_activation_plane()[0]
    # The shared gen-phase table runs the decode scheduler, which GLM's kernel lacks.
    shared_tactic = megamoe_op._unpack_tactic(megamoe_op._SM107_GENPHASE_TACTICS[bucket])
    with pytest.raises(ValueError, match="no decode scheduler"):
        runner._build_kernel_once(shared_tactic)
    with pytest.raises(ValueError, match="does not support combine_dedup"):
        runner._build_kernel_once(megamoe_op._with_combine_dedup(tactic))


def _checkpoint(hidden: int, intermediate: int, experts: int):
    """All output rows use only column zero. Distinguish gate from up, and ranks from each other."""
    data = {}
    for proj, rows, width, scale in (
        ("gate_proj", intermediate, hidden, 2.25),
        ("up_proj", intermediate, hidden, 1.0),
        ("down_proj", hidden, intermediate, 1.0),
    ):
        weight = torch.zeros(rows, width // 2, dtype=torch.uint8)
        weight[:, 0] = 0x02  # e2m1: low nibble 1.0, high nibble 0.0
        sf = torch.full((rows, width // 16), scale).to(torch.float8_e4m3fn)
        for index in range(experts):
            prefix = f"mlp.experts.{index}.{proj}"
            down = proj == "down_proj"
            data[f"{prefix}.weight"] = weight
            data[f"{prefix}.weight_scale"] = sf
            data[f"{prefix}.weight_scale_2"] = torch.tensor(
                2.0 ** (index // (experts // 4)) if down else 1.0
            )
            data[f"{prefix}.input_scale"] = torch.tensor(0.5 if down and index % 2 else 1.0)
    loader = import_module(f"{TARGET}._weight_loader")
    return loader._expert_weights("mlp.experts", data)


def test_glm_experts_bind_local_scales_and_read_only_parameters():
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    weights = import_module(f"{TARGET}.weights")
    with MetaInitMode():
        experts = weights.GlmMegaMoEWeights(
            hidden=128, intermediate=64, num_experts=8, ep_size=4, ep_rank=2
        )
    assert experts.mega_fc1_weight.is_meta
    experts.to_empty(device="cuda")
    data = _checkpoint(128, 64, 8)
    # The global activation multiplier also depends on experts owned by other ranks.
    data["0.w1.input_scale"] = data["0.w3.input_scale"] = torch.tensor(4.0)
    experts.load_weights([data])
    experts.post_load_weights()
    view = experts.weight_view
    assert view.fc1_weight is experts.mega_fc1_weight
    torch.testing.assert_close(view.fc31_alpha.cpu(), torch.tensor([4.0, 4.0]))
    torch.testing.assert_close(view.fc2_alpha.cpu(), torch.tensor([4.0, 2.0]))
    torch.testing.assert_close(view.fc1_norm_const.cpu(), torch.tensor([1.0, 2.0]))
    resident = torch.nn.Parameter(view.fc2_weight.clone(), requires_grad=False)
    experts.mega_fc2_weight = resident
    experts.cache_derived_state()
    assert experts.weight_view.fc2_weight is resident
    assert torch.equal(resident, view.fc2_weight)
    with pytest.raises(TypeError, match="4.w1.weight"):
        experts.load_weights([{**data, "4.w1.weight": data["4.w1.weight"].float()}])
    with pytest.raises(ValueError, match="4.w2.input_scale"):
        experts.load_weights([{k: v for k, v in data.items() if k != "4.w2.input_scale"}])


def _config(rank: int, world: int):
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    return ModelConfig(
        pretrained_config=PretrainedConfig(
            n_group=1,
            topk_group=1,
            routed_scaling_factor=2.5,
            num_hidden_layers=78,
            hidden_size=6144,
            moe_intermediate_size=2048,
            torch_dtype=torch.bfloat16,
        ),
        mapping=Mapping(
            world_size=world,
            rank=rank,
            tp_size=world,
            moe_ep_size=world,
            moe_tp_size=1,
            enable_attention_dp=True,
        ),
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=512,
        moe_max_num_tokens=256,
    )


def _layer(config, layer_idx):
    from tensorrt_llm._torch.utils import AuxStreamType

    model = import_module(f"{TARGET}._model")
    return model.Glm52MoE(
        num_experts=256,
        top_k=8,
        hidden_size=6144,
        intermediate_size=2048,
        shared_expert_intermediate_size=2048,
        layer_idx=layer_idx,
        dtype=torch.bfloat16,
        model_config=config,
        aux_stream_dict={AuxStreamType.MoeShared: torch.cuda.Stream()},
    )


def test_draft_uses_its_own_expert_format_and_backend():
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    config = _config(0, 4)
    config.skip_create_weights_in_init = True
    config.quant_config = QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION)
    nvfp4 = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    weights = import_module(f"{TARGET}.weights")
    # A single GPU can exercise layer construction without starting a four-rank rendezvous.
    factory = import_module("tensorrt_llm._torch.moe.fused_moe.create_moe")
    with (
        MetaInitMode(),
        patch.object(factory, "create_moe", return_value=torch.nn.Identity()) as fallback,
    ):
        for prefix in ("model.layers.78", "mtp.layers.0"):
            config.quant_config_dict = {f"{prefix}.mlp.experts": nvfp4}
            assert isinstance(_layer(config, 78).experts, weights.GlmMegaMoEWeights)
        config.quant_config_dict = {"model.layers.3.mlp.experts": nvfp4}
        assert isinstance(_layer(config, 3).experts, weights.GlmMegaMoEWeights)
        assert _layer(config, 78).experts is fallback.return_value
        assert fallback.call_args.kwargs["override_quant_config"].quant_algo is None
        config.quant_config = QuantConfig(
            quant_algo=QuantAlgo.NVFP4, exclude_modules=["model.layers.78.mlp.experts"]
        )
        config.quant_config_dict = {"mtp.layers.0.mlp.experts": nvfp4}
        assert _layer(config, 78).experts is fallback.return_value
        assert fallback.call_args.kwargs["override_quant_config"].quant_algo is None
        config.quant_config = nvfp4
        config.moe_backend = "TRTLLM"
        assert _layer(config, 78).experts is fallback.return_value
        assert fallback.call_args.kwargs["override_quant_config"].quant_algo == QuantAlgo.NVFP4


def _run_glm_rank(world: int):
    from tensorrt_llm._utils import mpi_rank

    # MPI workers do not inherit pytest's extra import paths.
    with patch.object(sys, "path", [MV2_TESTS, *sys.path]):
        from _validating import validating

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    model = import_module(f"{TARGET}._model")
    op = model.megamoe_cutedsl_nvfp4
    config = _config(rank, world)
    with torch.device(f"cuda:{rank}"):
        layer = _layer(config, 3)
    layer.experts.load_weights([_checkpoint(6144, 2048, 256)])
    layer.experts.post_load_weights()
    # Positive inputs make this a known shared contribution on the normal overlap stream.
    layer.shared_experts = torch.nn.ReLU()
    picks = [0, 64, 128, 192, 1, 65, 129, 193]
    with torch.no_grad():
        layer.gate.weight.zero_()
        bias = layer.gate.e_score_correction_bias
        bias.zero_()
        bias[picks] = torch.arange(8, 0, -1, device="cuda", dtype=bias.dtype)

    def expert(slot):
        # The nonzero subproblem is one input column, a repeated 16-element
        # quantization block, and a single output repeated across hidden.
        up = torch.ones(16, 1, device="cuda")
        down = torch.zeros(1, 16, device="cuda")
        down[0, 0] = 2.0 ** (slot // 64)
        # For x=3 and x=6, FC1 requantizes to 6 and 24. Every partial sum
        # is exact in BF16, even when the 32-row kernel reduces in arbitrary order.
        return up * 2.25, up, down, 2.0 if slot % 2 else 1.0

    trace = []

    def observe(**kwargs):
        trace.append((kwargs["bucket"].kernel.capacity, kwargs["staged"]))
        return op(**kwargs)

    # Compare after all collective launches so a mismatch cannot strand a peer.
    results = []
    layer.dummy_all_reduce = lambda tensor: trace.append("fence")
    counts = [tuple(c.spec["counts"]) for c in op.CELLS]
    counts.extend([(32, 0, 7, 31), (64, 0, 32, 32), (128, 0, 65, 19), (263, 0, 1, 7)])
    with (
        torch.inference_mode(),
        validating(op, model.glm_route_quant_nvfp4, model.noaux_tc_op),
        patch.object(model, "megamoe_cutedsl_nvfp4", observe),
    ):
        for sizes in counts:
            n = sizes[rank]
            # Exercise a partial-rank padded launch using the same 64-row bucket
            # as the first direct launch, but with pre-scaled, separately routed rows.
            padded = max(sizes) == 64
            if padded:
                layer.experts.fc31_act_scale = torch.nn.Parameter(
                    torch.full((1, 6144), 2.0, device="cuda", dtype=torch.bfloat16),
                    requires_grad=False,
                )
            # Long and short chunks share the same output buffer. Give them distinct values.
            x = torch.full(
                (max(sizes) if padded else n, 6144), 6.0, device="cuda", dtype=torch.bfloat16
            )
            x[::5].fill_(3.0)
            if padded:
                x.mul_(0.5)
            trace.clear()
            out = layer(x, all_rank_num_tokens=list(sizes), defer_topk_reduce=True)
            deferred = isinstance(out, tuple)
            actual = out[0].clone() if deferred else out.clone()
            results.append((sizes, x, actual, deferred, list(trace), padded))
            if padded:
                layer.experts.fc31_act_scale = None
    torch.cuda.synchronize()
    for sizes, x, actual, deferred, events, padded in results:
        n = sizes[rank]
        largest = max(sizes)
        assert deferred == (0 < n == len(x) and 32 < largest <= 192)
        if largest > 256:
            chunks = [(192, (n + 1) // 2), (192, n // 2)]
        else:
            chunks = [(next(b for b in (32, 64, 128, 192, 256) if b >= largest), n)]
        expected = []
        for cap, local in chunks:
            expected.extend(["fence", (cap, local > 0 and cap <= 192 and not padded), "fence"])
        assert events == expected, (sizes, rank, events)
        ref = op.reference(
            x[:n, :1] * (2 if padded else 1),
            torch.tensor(picks, device="cuda").expand(n, -1),
            torch.full((n, 8), 2.5 / 8, device="cuda"),
            expert,
            apply_topk_in_fc1=True,
            deferred=deferred,
        ).bfloat16()
        if not deferred:
            shared = x[:, :1].clone()
            shared[:n].add_(ref)
            ref = shared
        torch.testing.assert_close(actual, ref.expand(*ref.shape[:-1], 6144), rtol=0, atol=0)
    return rank


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs with SM107 peer access")
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_glm_megamoe_across_ranks(mpi_pool_executor):
    import pickle

    import cloudpickle
    from mpi4py import MPI

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
    assert sorted(mpi_pool_executor.map(_run_glm_rank, [4] * 4)) == list(range(4))
