# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAD_MASK on the MiniMax-M3.1 DEP target: a generation step's padding-request rows reach the MoE backend's
``set_pad_mask`` as a uint8 row mask, only for a launch of exactly those rows and only on layers whose backend takes
the mask; with the MoE mask installed, the LC2 decode reads the padding requests' KV lengths as 0. CPU only."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        lc2_decode,
        pad_mask,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local.local_impl import (
    TrtllmCutedslMegaMoeLocalNvfp4Impl,
)

pytestmark = pytest.mark.cpu_only

ROWS = 8
DUMMY = 9


class _Backend(TrtllmCutedslMegaMoeLocalNvfp4Impl):
    """Use the real mask hand-off without allocating the launch buffers."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.apply_topk_in_fc1 = False
        self._pad_mask = None


class _Experts(torch.nn.Module):
    def __init__(self, moe_max_num_tokens: int):
        super().__init__()
        self.backend = _Backend()
        self.moe_max_num_tokens = moe_max_num_tokens

    def forward(self, hidden_states, router_logits, *, launch_rows: int | None = None):
        """Return what the first launch consumes after ADP stripping and chunking."""
        rows = hidden_states.shape[0] if launch_rows is None else launch_rows
        return self.backend._take_pad_mask(rows)


def _layer(moe_max_num_tokens: int):
    experts = _Experts(moe_max_num_tokens)
    return SimpleNamespace(block_sparse_moe=SimpleNamespace(experts=experts))


def _metadata(slots, dummy=DUMMY, num_contexts=0, counts=None):
    spec = SimpleNamespace(
        batch_slot_ids=torch.tensor(slots), dummy_slot_row=dummy, is_ragged_verify=False
    )
    return SimpleNamespace(
        num_contexts=num_contexts, num_seqs=len(slots), all_rank_num_tokens=counts
    ), spec


def test_the_mask_marks_the_padding_requests_rows():
    state = pad_mask.PadMask()
    attn, spec = _metadata([3, DUMMY, DUMMY, 1])
    state.begin(attn, spec, 4 * ROWS)
    expected = torch.tensor([0, 1, 1, 0], dtype=torch.uint8).repeat_interleave(ROWS)
    assert state.mask.dtype == torch.uint8
    assert torch.equal(state.mask, expected)
    state.end()
    assert state.mask is None


@pytest.mark.parametrize(
    "case", ["context", "uneven", "empty", "unpublished", "no_spec", "no_attn"]
)
def test_no_mask_outside_a_uniform_generation_step(case: str) -> None:
    attn, spec = _metadata(
        [3, DUMMY, DUMMY, 1],
        dummy=0 if case == "unpublished" else DUMMY,
        num_contexts=1 if case == "context" else 0,
    )
    # A context must disqualify the step even when the generation rows divide evenly.
    num_tokens = (attn.num_seqs - attn.num_contexts) * ROWS
    if case == "empty":
        num_tokens = 0
    elif case == "uneven":
        num_tokens += 1
    state = pad_mask.PadMask()
    state.begin(
        None if case == "no_attn" else attn,
        None if case == "no_spec" else spec,
        num_tokens,
    )
    assert state.mask is None
    assert state.requests is None


@pytest.mark.parametrize("counts", [None, [16], [8, 16, 8, 16]])
def test_a_launch_of_the_mask_rows_takes_it_and_others_take_none(counts):
    layer = _layer(moe_max_num_tokens=16)
    state = pad_mask.PadMask(rank=1)
    assert pad_mask.install([layer], state) == (1, None)
    state.lc2_layers = 1
    attn, spec = _metadata([DUMMY, 2], counts=counts)
    state.begin(attn, spec, 2 * ROWS)
    assert state.lc2_seq_lens(torch.tensor([8, 300])).tolist() == [0, 300]
    assert state.mask is not None
    experts = layer.block_sparse_moe.experts
    assert experts(torch.zeros(2 * ROWS, 4), None) is state.mask
    assert experts(torch.zeros(2 * ROWS + 1, 4), None) is None
    state.end()
    assert experts(torch.zeros(2 * ROWS, 4), None) is None


@pytest.mark.parametrize(
    "num_tokens,counts,first_launch_rows",
    [
        pytest.param(64, [64] * 4, 32, id="local-chunking"),
        pytest.param(32, [32, 32, 64, 32], 16, id="peer-chunking"),
        pytest.param(32, [32, 24, 32, 32], 24, id="adp-padding"),
        pytest.param(32, [32, 0, 32, 32], 0, id="idle-rank"),
        pytest.param(64, None, 32, id="chunking-without-counts"),
    ],
)
def test_partial_launch_disables_both_moe_mask_and_lc2_skip(
    num_tokens: int, counts: list[int] | None, first_launch_rows: int
) -> None:
    layer = _layer(moe_max_num_tokens=32)
    state = pad_mask.PadMask(rank=1)
    assert pad_mask.install([_layer(64), layer, _layer(64)], state) == (3, None)
    state.lc2_layers = 1
    attn, spec = _metadata([DUMMY, *range(1, num_tokens // ROWS)], counts=counts)
    seq_lens = torch.full((attn.num_seqs,), 8, dtype=torch.int32)
    state.begin(attn, spec, num_tokens)

    # Attention sees the request lengths before the experts' pre-hook runs.
    assert state.lc2_seq_lens(seq_lens) is seq_lens
    experts = layer.block_sparse_moe.experts
    assert experts(torch.zeros(num_tokens, 4), None, launch_rows=first_launch_rows) is None


def test_end_discards_the_mask_after_routing_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    state = pad_mask.PadMask()
    layer = _layer(moe_max_num_tokens=32)
    pad_mask.install([layer], state)
    experts = layer.block_sparse_moe.experts
    attn, spec = _metadata([DUMMY, 2])
    state.begin(attn, spec, 2 * ROWS)

    def fail_route(*args: object) -> None:
        assert experts.backend._pad_mask is state.mask and state.mask is not None
        raise RuntimeError("routing failed")

    monkeypatch.setattr(experts, "forward", fail_route)
    with pytest.raises(RuntimeError, match="routing failed"):
        experts(torch.zeros(2 * ROWS, 4), None)
    state.end()
    assert experts.backend._take_pad_mask(2 * ROWS) is None


def _armed(slots, lc2_layers=2):
    state = pad_mask.PadMask()
    state.lc2_layers = lc2_layers
    attn, spec = _metadata(slots)
    state.begin(attn, spec, len(slots) * ROWS)
    return state


def test_lc2_reads_zero_kv_for_the_padding_requests_once_per_forward():
    state = _armed([3, DUMMY, DUMMY, 1])
    seq_lens = torch.tensor([100, 8, 8, 50], dtype=torch.int32)
    lens = state.lc2_seq_lens(seq_lens)
    assert lens.dtype == torch.int32 and lens.is_contiguous()
    assert lens.tolist() == [100, 0, 0, 50]
    assert seq_lens.tolist() == [100, 8, 8, 50]
    assert state.lc2_seq_lens(seq_lens) is lens
    state.end()
    assert state.lc2_seq_lens(seq_lens) is seq_lens


def test_a_taken_lc2_call_reads_the_masked_lengths(monkeypatch):
    calls = []
    monkeypatch.setattr(lc2_decode, "lc2_op", lambda: lambda *args: calls.append(args))
    monkeypatch.setattr(lc2_decode, "decline_reason", lambda *args: None)
    monkeypatch.setattr(pad_mask, "LC2_PAD_SKIP", True)
    monkeypatch.setattr(lc2_decode, "_PAD_ROWS", None)
    state = pad_mask.PadMask()
    pad_mask.arm_lc2(state, 1, 1)
    attn, spec = _metadata([DUMMY, 2])
    state.begin(attn, spec, 2 * ROWS)
    q = torch.zeros((2 * ROWS, 64, 128), dtype=torch.float8_e4m3fn)
    out = torch.zeros((2 * ROWS, 64, 128), dtype=torch.bfloat16)
    seq_lens = torch.tensor([8, 300], dtype=torch.int32)
    lc2_decode.dep_lc2_decode(
        q, None, None, None, None, seq_lens, sm_scale=1.0, output=out, decode_query_len=8
    )
    assert calls[0][9].tolist() == [0, 300]
