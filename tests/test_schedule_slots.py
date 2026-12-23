"""A micro-batch of a backbone that holds a recurrent state for every prefix level (Qwen3.5's and Qwen4's Gated
DeltaNet, a float32 state per level) takes at most its `state_slots` levels: under the token budget alone a round of
many short sequences of their own put 2,114 in one. Without a cap the micro-batches are the token budget's."""
from types import SimpleNamespace

import pytest

from flide.backbones.pack import Job
from flide.backbones.qwen35.decoder import Qwen35
from flide.backbones.qwen4.decoder import Qwen4
from flide.formats.base import Plan, Read
from flide.runtime.schedule import levels, schedule


def cut(batches):
    return [[(p.request, tuple(p.branches)) for p in b.pieces] for b in batches]


def own_sequences(n, length=30):
    """n sequences of their own under block attention (a job each: the sequence and its last token)."""
    return Plan([], [[100 + j % 50] * length for j in range(n)], (Read(None),), attention="blocks")


def test_the_token_budget_alone_without_a_cap():
    got = schedule([own_sequences(5000)], 65536)
    assert [len(b.pieces) for b in got] == [2114, 2114, 772]
    assert cut(schedule([own_sequences(5000)], 65536, slots=None)) == cut(got)


def test_the_cap_cuts_the_same_pieces_more_often():
    old = schedule([own_sequences(5000)], 65536)
    new = schedule([own_sequences(5000)], 65536, slots=512)
    assert [len(b.pieces) for b in new] == [512] * 9 + [392]
    assert [x for b in cut(new) for x in b] == [x for b in cut(old) for x in b]
    assert all(b.tokens <= 65536 for b in new)


def test_one_prefix_with_many_branches_is_one_level():
    plan = Plan(list(range(1100)), [[5, 6, 7]] * 5000, (Read(None),))
    assert cut(schedule([plan], 65536, slots=1)) == cut(schedule([plan], 65536))


def test_marks_inside_a_prefix_are_levels():
    reads = [(Read(None),)]
    assert levels(Job(list(range(3000)), [[1]], reads)) == 1
    assert levels(Job(list(range(3000)), [[1]], reads, marks=(1024, 2048, 2048, 3000))) == 3
    assert levels(Job(list(range(3000)), [[1]], reads, start=1024, resume=object(), marks=(1024, 2048))) == 2


def test_requests_with_save_points_count_their_levels():
    plans = [Plan(list(range(i, i + 300)), [[1, 2]], (Read(None),)) for i in range(600)]
    sessions = {i: {"start": 0, "resume": None, "marks": (256,)} for i in range(600)}
    got = schedule(plans, 1 << 20, sessions, slots=100)
    assert [sum(levels(p.job) for p in b.pieces) for b in got] == [100] * 12


def _backbone(heads):
    """Layers of Gated DeltaNet with `heads` value heads of 128 x 128 each, full attention where heads is 0."""
    gdn = lambda h: SimpleNamespace(linear_attn=SimpleNamespace(num_v_heads=h, head_k_dim=128, head_v_dim=128))
    return SimpleNamespace(layers=[gdn(h) if h else SimpleNamespace() for h in heads],
                           layer_types=["linear_attention" if h else "full_attention" for h in heads])


@pytest.mark.parametrize("kind", [Qwen35, Qwen4])
def test_the_states_of_a_micro_batch_take_at_most_1_gib(kind):
    assert kind.state_slots.fget(_backbone([16, 16, 16, 0])) == 1024   # Qwen3.5-0.8B: 1 MiB a level
    assert kind.state_slots.fget(_backbone([32, 32, 32, 0])) == 512    # 9B: 2 MiB
    assert kind.state_slots.fget(_backbone([48, 48, 48, 0])) == 341    # 27B: 3 MiB
    assert kind.state_slots.fget(_backbone([0, 0])) is None            # no Gated DeltaNet layer: no cap

# SPDX-License-Identifier: Apache-2.0
