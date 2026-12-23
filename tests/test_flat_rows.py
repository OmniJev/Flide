"""Rounds read at more positions than the flat graphs have slots (Format.read_rows), without a GPU: the graphs of a family
that asks for them run such a round in one that leaves every row, and hand back the rows read, in order; without that the
round has no graph, as before. A replay stands in that gives each token its own embedding back."""
import random
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.qwen35.graphs import FLAT_LADDER, RequestGraphs, _flat_layout, flat_dims
from flide.backbones.qwen4.graphs import Qwen4Graphs
from flide.formats.base import Format, Plan, Read
from flide.formats.next_token import Hidden
from flide.runtime.engine import Engine
from flide.runtime.tp import MIRRORED_GRAPH_CALLS

V = 5000


def graphs(rows: bool) -> RequestGraphs:
    g = object.__new__(RequestGraphs)
    top, n = FLAT_LADDER[-1], _flat_layout(FLAT_LADDER[-1])["size"]
    g.device, g.media, g.graphs, g.failed, g.kinds, g.ran = torch.device("cpu"), False, {}, set(), {}, set()
    g.host_flat, g.flat_in = torch.zeros(n, dtype=torch.int32), torch.zeros(n, dtype=torch.int32)
    g.staged = SimpleNamespace(synchronize=lambda: None, record=lambda: None)
    g.lm = SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.arange(V).float()[:, None].repeat(1, 3)))
    g.emb_flat, g.out_whole = torch.zeros(top, 3), torch.zeros(top, 3)
    g.rows_at, g.host_rows = torch.zeros(top, dtype=torch.int32), torch.zeros(top, dtype=torch.int32)
    g.out_flat = torch.zeros(sum(flat_dims(top)[:2]), 3)

    def replay(kind, T):
        at = slice(*_flat_layout(T)["reads"])
        if kind == "flat":
            g.out_flat[: at.stop - at.start] = g.emb_flat[g.flat_in[at].long()]
        else:
            g.out_whole[:T] = g.emb_flat[:T]

    def capture(shape):
        g.graphs[shape] = SimpleNamespace(replay=lambda: replay(*shape))
        return True

    g.capture = capture
    if rows:
        g.leave_rows()
    return g


rng = random.Random(0)
seq = lambda n: [rng.randrange(1, V) for _ in range(n)]
ids = lambda h: h[:, 0].long().tolist()


def item(n, reads):
    s = seq(n)
    at = tuple(sorted(rng.sample(range(n), reads)))
    return (s, [s[-1:]], None, True, at), [s[a] for a in at]


def test_a_round_with_many_reads_leaves_every_row():
    g = graphs(True)
    made = [item(300, 170), item(90, 1), item(700, 640)]
    assert ids(g.run_flat([m[0] for m in made])) == [t for _, want in made for t in want]
    assert [k for k, _ in g.graphs] == ["flatr"]
    pre, sufs = seq(40), [seq(70), seq(90)]   # branches of one prefix, each read at every token
    assert ids(g.run_flat([(pre, sufs, None, True, [tuple(range(70)), tuple(range(90))])])) == sufs[0] + sufs[1]


def test_a_round_that_fits_the_slots_keeps_the_flat_graph():
    for rows in (False, True):
        g = graphs(rows)
        one, want = item(300, 5)
        pre, sufs = seq(200), [seq(9), seq(12)]
        assert ids(g.run_flat([one, (pre, sufs, None)])) == want + [s[-1] for s in sufs]
        assert [k for k, _ in g.graphs] == ["flat"]


def test_without_it_the_round_has_no_graph():
    g = graphs(False)
    one, _ = item(300, 170)
    assert g.flat_shape([one]) is None and g.run_flat([one]) is None and not g.graphs


def engine(g) -> Engine:
    e = object.__new__(Engine)
    e.alone_tokens = e.eager_tokens = e.sessions = None
    e.backbone, e.heads = SimpleNamespace(request_graphs=lambda: g), {"states": Hidden()}
    return e


def spans(lengths):
    """A plan of sequences of its own read at many tokens, and the tokens it is read at, a list a branch."""
    rows = [seq(n) for n in lengths]
    at = [tuple(sorted(rng.sample(range(n), n * 2 // 3))) for n in lengths]
    reads = [(Read("states", positions=tuple(a - len(s) for a in own)),) for s, own in zip(rows, at)]
    return Plan([], rows, reads, None, attention="blocks"), [[s[a] for a in own] for s, own in zip(rows, at)]


@pytest.mark.parametrize("lengths", [(200,), (150, 400, 90), (9000, 9000)])
def test_the_engine_sends_them_there(lengths):
    plan, want = spans(lengths)
    e = engine(graphs(True))
    y = e._layout(plan, e._graph_hidden(plan))
    assert [ids(own) for (own,) in y] == want
    other, more = spans((120, 60))
    got = e._run_flat([plan, other])
    assert [[ids(own) for (own,) in e._layout(p, got[i])] for i, p in enumerate((plan, other))] == [want, more]
    assert engine(graphs(False))._graph_hidden(plan) is None and engine(graphs(False))._run_flat([plan, other]) == {}


def test_words_that_share_a_token_are_each_read_at_its_row():
    """More reads than tokens, as Chinese gives them: a round holds as many as `rows_at` does, the rest go in further ones."""
    rows = [seq(2000) for _ in range(6)]
    twice = lambda s, k: tuple(a - len(s) for a in range(len(s)) for _ in range(k))
    plan = Plan([], rows, [(Read("states", positions=twice(s, 2)),) for s in rows], None, attention="blocks")
    g = graphs(True)
    assert [len(s) for s in Engine._flat_rounds(g, engine(g)._alone_items(plan, g))] == [4, 2]
    y = engine(g)._layout(plan, engine(g)._run_flat([plan])[0])
    assert [ids(own) for (own,) in y] == [[t for t in s for _ in range(2)] for s in rows]
    s = seq(2000)   # nine words a token: no graph holds them, the packed path does
    assert engine(g)._run_flat([Plan([], [s], [(Read("states", positions=twice(s, 9)),)], None, attention="blocks")]) == {}


def test_graphs_with_lora_products_stay_apart_from_those_without():
    g = graphs(True)
    one, want = item(300, 170)
    for on in (False, True):
        g.adapted(on)
        assert not g.graphs
        assert ids(g.run_flat([one])) == want
    kept = g.graphs
    g.adapted(False)
    assert list(g.graphs) == list(kept) and g.graphs is not kept
    g.adapted(True)
    assert g.graphs is kept


def test_a_length_runs_once_before_its_captures():
    """A capture runs its body first, for the kernels to compile: again only for what no graph of that length has run."""
    g, ran = object.__new__(RequestGraphs), []
    g.ran, g.kinds, g.graphs, g.failed, g.products = set(), {}, {}, set(), False
    run = lambda *shape: g._run_first(shape, lambda: ran.append((shape, g.products)))
    for T in (512, 256):
        run("flat", T)
    assert ran == [(("flat", 512), False), (("flat", 256), False)]   # a server of one kind runs every length
    run("flatr", 512), run("flatr", 256)
    g.adapted(True)
    run("flat", 512), run("flat", 256), run("flatr", 512), run("flatr", 256), run("flat", 384)
    assert ran[2:] == [(("flatr", 512), False), (("flat", 512), True), (("flatr", 512), True), (("flat", 384), True)]
    run("seq", 256), run("seq", 256)   # the others always
    assert len(ran) == 8


def test_who_asks():
    assert Format.read_rows is False and RequestGraphs.read_rows is False
    assert Qwen4Graphs.leave_rows is None   # its layers have no such graph
    assert "leave_rows" in MIRRORED_GRAPH_CALLS   # every card of a model cut over several knows

# SPDX-License-Identifier: Apache-2.0
