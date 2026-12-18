"""Multi-process CPU simulation of Rank-0 lockstep RadixKVArena broadcasts across TP > 1 worker ranks."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

from flide.runtime.radix_arena import RadixKVArena, StepPlan
from flide.runtime.tp import MIRRORED_GRAPH_CALLS, TPBackbone, _Link


def _worker_rank(conn, budget_bytes: int, page_bytes: int):
    arena = RadixKVArena(budget_bytes=budget_bytes, page_size=64, page_bytes=page_bytes)
    while True:
        msg = conn.recv()
        if msg is None:
            conn.send(list(arena.free_pages))
            break
        target, name, args, _ = msg
        assert target == "bb" and name == "radix_apply_step_plan"
        raw = args[0]
        ops, pt, wp, ms = raw[:4]
        step_id = int(raw[4]) if len(raw) > 4 else 0
        reset = bool(raw[5]) if len(raw) > 5 else False
        arena.apply_step_plan(StepPlan(ops, pt, wp, ms, step_id=step_id, reset=reset))


def test_tp_lockstep_broadcast_keeps_free_pages_identical_under_eviction():
    assert "capture_tree" in MIRRORED_GRAPH_CALLS
    assert "run_tree" not in MIRRORED_GRAPH_CALLS
    assert "radix_apply_step_plan" not in MIRRORED_GRAPH_CALLS

    budget_bytes = 8 * 100   # 8 physical pages (IDs 1..8; page 0 is dump page)
    page_bytes = 100
    rank0 = RadixKVArena(budget_bytes=budget_bytes, page_size=64, page_bytes=page_bytes, record_steps=True)

    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for _ in range(3):   # simulate TP=4 (Rank 0 + 3 worker ranks)
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_worker_rank, args=(child_c, budget_bytes, page_bytes))
        p.start()
        conns.append(parent_c)
        procs.append(p)

    link = _Link(conns, procs)
    bb = TPBackbone(local=object(), link=link)

    try:
        # Run 25 rounds including multi-insert interleaved alloc+evict before exporting StepPlan!
        rng = np.random.default_rng(123)
        shared = rng.integers(10, 5000, size=128, dtype=np.int32).tolist()
        for step in range(25):
            if step % 3 == 0:
                toks = shared + rng.integers(10, 5000, size=128, dtype=np.int32).tolist()
                rank0.insert_prefix(toks)
                # Interleave a second insert before exporting to stress chronological op-log ordering!
                rank0.insert_prefix(rng.integers(10, 5000, size=128, dtype=np.int32).tolist())
            else:
                toks = rng.integers(10, 5000, size=192, dtype=np.int32).tolist()
                rank0.insert_prefix(toks)
            sp = rank0.export_step_plan(page_table=[1, 2], write_pages=[3], mark_slots=[0])
            bb.radix_apply_step_plan(sp)

        worker_free = []
        for c in conns:
            c.send(None)
            worker_free.append(c.recv())
        for p in procs:
            p.join(timeout=15)
            assert p.exitcode == 0

        expected = list(rank0.free_pages)
        assert 0 not in expected
        for r_idx, wf in enumerate(worker_free, start=1):
            assert wf == expected, f"rank {r_idx} free_pages diverged: {wf} != {expected}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()


def test_tp_plugin_launcher_prefix_tree_kwarg_compat(monkeypatch):
    """tp.launch preserves legacy 6-arg flide.tp plugins and forwards prefix-tree kwargs when supported."""
    from flide.runtime import tp as flide_tp

    legacy_calls = []
    aware_calls = []

    def _legacy_plugin(model_type, model_dir, device, dtype, size, options):
        legacy_calls.append((model_type, device, size, options))
        return "legacy_ok"

    def _aware_plugin(
        model_type, model_dir, device, dtype, size, options,
        experimental_prefix_tree=False, session_mark_dtype="fp32",
    ):
        aware_calls.append((model_type, device, size, experimental_prefix_tree, session_mark_dtype))
        return "aware_ok"

    monkeypatch.setattr(flide_tp, "plugin_launcher", lambda _kind: _legacy_plugin)
    assert flide_tp.launch("qwen3_5", "m", "cpu", "bfloat16", 2, {}) == "legacy_ok"
    assert flide_tp.launch(
        "qwen3_5", "m", "cpu", "bfloat16", 2, {},
        experimental_prefix_tree=True, session_mark_dtype="bf16",
    ) == "legacy_ok"
    assert len(legacy_calls) == 2

    monkeypatch.setattr(flide_tp, "plugin_launcher", lambda _kind: _aware_plugin)
    assert flide_tp.launch(
        "qwen3_5", "m", "cpu", "bfloat16", 2, {},
        experimental_prefix_tree=True, session_mark_dtype="bf16",
    ) == "aware_ok"
    assert aware_calls == [("qwen3_5", "cpu", 2, True, "bf16")]

# SPDX-License-Identifier: Apache-2.0
