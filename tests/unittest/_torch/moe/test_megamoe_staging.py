# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests of the MegaMoE CuteDSL backend's input staging."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

pytestmark = pytest.mark.cpu_only

IMPL = mm.TrtllmCutedslMegaMoeNvfp4Impl


@pytest.fixture
def preparation_backend(monkeypatch):
    """The backend on CPU tensors, with only quantization and launch endpoints replaced."""

    class Quantize:
        def __call__(self, x, *args, **kwargs):
            return torch.zeros(len(x), 32, dtype=torch.uint8), torch.zeros(
                len(x), 4, dtype=torch.uint8
            )

        def into(self, x, scale, activation, sf, *args):
            activation.zero_()
            sf.zero_()

    def stage(x, scale, activation, sf, ids, weights, out_ids, out_weights, *args):
        activation.zero_()
        sf.zero_()
        out_ids[: len(ids)].copy_(ids)
        out_weights[: len(ids)].copy_(weights)

    monkeypatch.setattr(mm, "_MEGAMOE_PRIME_LADDER", False)
    monkeypatch.setattr(torch.ops.trtllm, "fp4_quantize", Quantize())
    monkeypatch.setattr(torch.ops.trtllm, "megamoe_stage_inputs", stage)
    backend = IMPL.__new__(IMPL)
    torch.nn.Module.__init__(backend)
    for name, value in dict(
        _active_launch_max_tokens=8,
        _active_launch_output_dtype=torch.bfloat16,
        _quantized_into=None,
        _prestaged=None,
        _handed_out_route_staging=None,
        _shared_expert=None,
        _slot_of_expert=None,
        _replicated=False,
        _padding_drop_buckets=set(),
        ep_size=2,
        ep_rank=0,
        tactic_autotune=False,
        _genphase_direct_input_buckets=set(),
        _maxt_buckets=(8, 16),
        max_num_tokens=16,
        _topk_idx_dtype=torch.int64,
        _weights_created=True,
        _symm_providers={16: object()},
        _local_staging_cache={},
        _launch_buffers={},
        dtype=torch.bfloat16,
        hidden_size=64,
        expert_size_per_partition=4,
        intermediate_size_per_partition=32,
        intermediate_size_expand_ratio=2,
        routing_method=SimpleNamespace(experts_per_token=2),
        fc31_input_scale=torch.ones(1),
        fc31_act_scale=None,
        quant_method=SimpleNamespace(cache_derived_state=lambda module: None),
        layer_load_balancer=None,
    ).items():
        setattr(backend, name, value)
    for name, shape in (
        ("mega_fc1_weight", (4, 64, 32)),
        ("mega_fc2_weight", (4, 64, 16)),
        ("mega_fc1_weight_sf", (4, 512)),
        ("mega_fc2_weight_sf", (4, 512)),
    ):
        backend.register_parameter(
            name, torch.nn.Parameter(torch.zeros(shape, dtype=torch.uint8), requires_grad=False)
        )
    for name in ("fc31_alpha", "fc2_alpha", "fc1_norm_const"):
        backend.register_parameter(name, torch.nn.Parameter(torch.ones(4), requires_grad=False))

    def build(**kwargs):
        bucket, dtype = kwargs["launch_max_T"], kwargs["output_dtype"]
        buffers = mm._MegaMoeBuffers(
            activation=torch.zeros(bucket, 32, dtype=torch.uint8),
            activation_sf=torch.zeros(bucket, 4, dtype=torch.uint8),
            topk_idx_local=torch.zeros(bucket, 2, dtype=torch.int64),
            topk_weights=torch.zeros(bucket, 2),
            combine_output=torch.zeros(bucket, 1, 64, dtype=dtype),
            shared_workspace=torch.zeros(1),
            peer_offsets=(0, 0),
        )
        backend._local_staging_cache[
            mm._StagingKey(bucket, 2, 64, str(kwargs["device"]), dtype)
        ] = {}
        return buffers

    backend._build_buffers = build
    backend._stage_inputs = lambda **kwargs: None
    backend._launch_megamoe_kernel = lambda **kwargs: kwargs["combine_output"]
    backend._acquire_buffers(
        top_k=2, hidden=64, device=torch.device("cpu"), output_dtype=torch.bfloat16, launch_max_T=8
    )
    return backend


@pytest.mark.parametrize("drops", [False, True])
@pytest.mark.parametrize("static_slots", [False, True])
def test_routes_replaced_after_the_fused_route_quant_are_staged_without_the_activation(
    preparation_backend, monkeypatch, static_slots, drops
):
    """Regression: routes replaced after the DSV4 fused route+quant (perfect router, calibrator
    replay) made run_moe raise; it now keeps the staged activation and stages only the routes."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    rows, top_k, experts = 3, 2, 4
    backend = preparation_backend
    backend._fuses_route_quant = True
    backend.routing_method = SimpleNamespace(
        experts_per_token=top_k,
        top_k=top_k,
        e_score_correction_bias=torch.zeros(experts),
        routed_scaling_factor=1.0,
    )
    if static_slots:
        backend._slot_of_expert = torch.tensor([3, 2, 1, 0], dtype=torch.int32)
    # A bucket whose kernel drops masked routes: the fused launch stages it under the word.
    backend._padding_drop_buckets = {8} if drops else set()
    word = torch.tensor([1], dtype=torch.int32)
    monkeypatch.setattr(mm.live_rows, "current_word", lambda device: word)
    words = []

    def route_quant(logits, bias, x, scale, k, scaling, dtype, *, staged, slot_of_expert, **kw):
        assert kw["native_sm103"] is False
        words.append(kw.get("live_row_word"))
        ids_out, weights_out, x_out, sf_out = staged
        ids = torch.zeros(rows, k, dtype=torch.int32)
        ids_out[:rows] = ids if slot_of_expert is None else slot_of_expert[ids.long()]
        ids_out[rows:] = -1
        weights_out[:rows] = 1.0
        weights_out[rows:] = 0.0
        x_out[:rows] = 7
        sf_out[:rows] = 5
        return ids, weights_out[:rows], x_out[:rows], sf_out[:rows], None

    staged_routes, stage_activation = [], []
    monkeypatch.setattr(mm, "dsv4_route_nvfp4_quant", route_quant, raising=False)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "megamoe_stage_routes",
        lambda ids, *args: staged_routes.append(ids.clone()),
        raising=False,
    )
    del backend._stage_inputs  # the real staging, down to the route op
    stage = backend._stage_inputs
    backend._stage_inputs = lambda **kw: (
        stage_activation.append(kw["stage_activation"]) or stage(**kw)
    )
    x = torch.zeros(rows, 64, dtype=torch.bfloat16)

    def forward(routes=None):
        backend.set_adaptive_launch_tokens(8, output_dtype=torch.bfloat16)
        fused = backend.try_fused_route_quant(x, torch.zeros(rows, experts))
        context = MoERunContext(
            x=fused.x,
            x_sf=fused.x_sf,
            token_selected_experts=fused.token_selected_experts if routes is None else routes,
            token_final_scales=fused.token_final_scales,
            output_dtype=torch.bfloat16,
        )
        backend.run_moe(context)

    forward()
    assert not staged_routes and not stage_activation  # The fused launch staged the bucket.
    assert len(words) == 1 and words[0] is (word if drops else None)
    replaced = torch.tensor([[1, 2], [3, 0], [2, 1]], dtype=torch.int32)
    forward(replaced)
    assert stage_activation == [False]
    expected = backend.slots_of_experts(replaced) if static_slots else replaced
    assert len(staged_routes) == 1 and torch.equal(staged_routes[0], expected)
    assert backend._quantized_into is None and backend._prestaged is None


def test_fused_comm_rank_plan_preserves_idle_launches_and_skips_padding():
    from tensorrt_llm._torch.moe.core.mega_moe.workspace import FusedCommChunk, plan_fused_comm

    # The largest rank fills three chunks. Even rank 2's two empty tails take part.
    counts = [7, 0, 1, 5]
    plans = [plan_fused_comm(7, counts, ep_size=4, ep_rank=rank, max_tokens=3) for rank in range(4)]
    for plan, sizes in zip(plans, ((3, 2, 2), (0, 0, 0), (1, 0, 0), (2, 2, 1)), strict=True):
        assert plan == tuple(
            FusedCommChunk(sum(sizes[:i]), sizes[i], largest) for i, largest in enumerate((3, 2, 2))
        )
    for local in (None, [], [3]):
        assert plan_fused_comm(3, local, ep_size=4, ep_rank=3, max_tokens=3) == (
            FusedCommChunk(0, 3, None),
        )
    for invalid, reason in (
        ([2, 1], "per EP rank"),
        ([2, -1, 2, 2], "counts"),
        ([4] * 4, "counts"),
    ):
        with pytest.raises(ValueError, match=reason):
            plan_fused_comm(3, invalid, ep_size=4, ep_rank=0, max_tokens=3)


def test_symmetric_workspace_sizes_and_primes_each_process_group_once(monkeypatch):
    """Probe/launch must agree, and sibling layers must not retire each other's providers."""
    from tensorrt_llm._torch.moe.core.mega_moe import workspace
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    mapping = SimpleNamespace(moe_ep_size=2, moe_ep_rank=0, moe_tp_size=1, moe_cluster_size=1)
    problem = workspace.MegaMoeProblem(
        world_size=2,
        local_rank=0,
        top_k=2,
        hidden=64,
        intermediate=32,
        local_experts=2,
        apply_topk_in_fc1=True,
    )
    providers = {}
    launches = []
    monkeypatch.setattr(op, "IS_MEGAMOE_OP_AVAILABLE", True)
    monkeypatch.setattr(workspace, "_ep_group", lambda m: m.group)

    def provider(*, process_group, max_tokens_per_rank, shared_workspace_bytes, **kwargs):
        cap = max_tokens_per_rank
        regions = SimpleNamespace(
            activation=torch.zeros(cap, 32, dtype=torch.uint8),
            activation_sf=torch.zeros(cap, 4, dtype=torch.uint8),
            topk_weights=torch.ones(cap, 2),
            combine_output=torch.empty(cap, 1, 64, dtype=torch.bfloat16),
            shared_workspace=torch.empty(shared_workspace_bytes, dtype=torch.uint8),
            peer_offsets=(0, 4096),
        )
        return providers.setdefault(
            (process_group, cap),
            SimpleNamespace(get_regions=lambda: regions, primed_ladders=set(), cute_views={}),
        )

    def bind(problem, capacity, reduce):
        props = op.MegaMoeKernelProperties(capacity * 16, True, False)
        return workspace.MegaMoeKernel(problem, capacity, reduce, props, launch)

    def launch(kernel, bufs, weights, rows, deferred):
        assert bufs.shared_workspace.numel() == kernel.properties.shared_workspace_bytes
        assert (bufs.topk_idx_local == -1).all() and (bufs.topk_weights == 0).all()
        launches.append((kernel.capacity, rows))

    monkeypatch.setattr(op, "get_megamoe_symm_provider", provider, raising=False)
    for name in ("set_active_megamoe_cute_weight_cache", "set_active_megamoe_cute_buffer_cache"):
        monkeypatch.setattr(op, name, lambda cache: None, raising=False)
    for generation in (1, 2):
        mapping.group = object()
        for _ in range(2):
            ws = workspace.SymmWorkspace(
                mapping, problem=problem, max_num_tokens=128, sm=107, bind_kernel=bind
            )
            live = ws.select_bucket(37)
            assert live.kernel.capacity == 64
            assert ws.select_bucket(None).kernel.capacity == 128
            with pytest.raises(RuntimeError, match="exceeds"):
                ws.select_bucket(129)
            ws.prime(live, object())
            assert launches == [(32, 0), (128, 0)] * generation
            assert ws.checkpoint_blocked_reason()
            ws.close()
            assert ws.checkpoint_blocked_reason() is None
            with pytest.raises(RuntimeError, match="closed"):
                ws.select_bucket(37)


def test_recreated_process_group_retires_only_its_own_symmetric_workspaces(monkeypatch):
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    if not op.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip(op.MEGAMOE_OP_UNAVAILABLE_REASON)

    group = SimpleNamespace(WORLD=None)
    monkeypatch.setattr(
        op,
        "dist",
        SimpleNamespace(
            group=group,
            is_available=lambda: True,
            is_initialized=lambda: True,
            ReduceOp=torch.distributed.ReduceOp,
            # Both simulated ranks use the same barrier protocol, so MAX preserves the probe.
            all_reduce=lambda tensor, *, op, group: None,
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        op.torch_symm_mem, "empty", lambda n, **kw: torch.empty(n, dtype=kw["dtype"])
    )
    rendezvous = []

    def map_peers(buffer, pg):
        rendezvous.append(pg)
        return SimpleNamespace(buffer_ptrs=[buffer.data_ptr(), buffer.data_ptr() + len(rendezvous)])

    monkeypatch.setattr(op.torch_symm_mem, "rendezvous", map_peers)
    for name in (
        "_MEGAMOE_SYMM_PROVIDER_CACHE",
        "_MEGAMOE_PROFILING_SCRATCH_CACHE",
        "_MEGAMOE_FENCED_KEY_WS_REFS",
        "_MEGAMOE_LAUNCH_EPOCH",
    ):
        monkeypatch.setattr(op, name, {})
    monkeypatch.setattr(op, "_MEGAMOE_FENCED_KEYS", set())
    monkeypatch.setattr(op, "_MEGAMOE_CAPTURED_SHARED_PTRS", set())

    def allocate(pg):
        group.WORLD = pg
        args = dict(
            process_group=pg,
            world_size=2,
            rank=0,
            hidden_size=128,
            max_tokens_per_rank=4,
            num_topk=2,
            output_dtype=torch.bfloat16,
            combine_format="bf16",
            shared_workspace_bytes=128,
        )
        provider = op.get_megamoe_symm_provider(**args)
        assert op.get_megamoe_symm_provider(**args) is provider
        scratch = op.get_megamoe_profiling_scratch(**args)
        assert op.get_megamoe_profiling_scratch(**args) is scratch
        keys = set()
        for p in (provider, scratch):
            ptr = p.get_regions().shared_workspace.data_ptr()
            key = (42, ptr, 2, "barrier")
            keys.add(key)
            op._MEGAMOE_FENCED_KEYS.add(key)
            op._MEGAMOE_FENCED_KEY_WS_REFS[key] = (None, None)
            op._MEGAMOE_CAPTURED_SHARED_PTRS.add(ptr)
            op._MEGAMOE_LAUNCH_EPOCH[ptr] = 1
        return provider, keys

    first_group, second_group = SimpleNamespace(group_name="0"), SimpleNamespace(group_name="0")
    first, first_keys = allocate(first_group)
    second, second_keys = allocate(second_group)
    assert first is not second and first.peer_offsets != second.peer_offsets
    assert all(pg is first_group for pg in rendezvous[:2])
    assert all(pg is second_group for pg in rendezvous[2:])
    assert len(rendezvous) == 4

    group.WORLD = first_group
    op.release_megamoe_symm_providers()
    assert list(op._MEGAMOE_SYMM_PROVIDER_CACHE.values()) == [second]
    assert len(op._MEGAMOE_PROFILING_SCRATCH_CACHE) == 1
    assert op._MEGAMOE_FENCED_KEYS == set(op._MEGAMOE_FENCED_KEY_WS_REFS) == second_keys
    assert (
        op._MEGAMOE_CAPTURED_SHARED_PTRS
        == set(op._MEGAMOE_LAUNCH_EPOCH)
        == {k[1] for k in second_keys}
    )
    assert not (first_keys & second_keys)
    group.WORLD = second_group
    op.release_megamoe_symm_providers()
    assert not op._MEGAMOE_SYMM_PROVIDER_CACHE and not op._MEGAMOE_PROFILING_SCRATCH_CACHE
