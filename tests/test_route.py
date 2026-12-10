"""Replica routing (`flide.api.route`) on the CPU, no model: front ends in separate processes share one table.

1. affinity: the steps of 16 agents (each state extends the last, past a shared 5,000-character opening) go
   through two front-end processes in turn, one request in flight at a time; every step after an agent's first lands
   on the replica of its first step, and the agents spread evenly over the replicas.
2. spread: 64 agents send their first steps at once (none answered yet); no replica gets more than its share plus the
   slack.
3. fallback: with an agent's replica busy beyond the slack, its next step goes elsewhere.
4. drop: a front end that exited has its in-flight counts zeroed, the other front ends' kept.

Pass: all four hold.

    python tests/test_route.py
"""
from __future__ import annotations

import multiprocessing as mp
import random
import sys

from flide.api.route import Router, drop, shared

REPLICAS, FRONTS, SLACK = 4, 2, 8


def worker(fid, table, loads, jobs, out):
    r = Router(table, loads, fid, REPLICAS, FRONTS, SLACK)
    while True:
        job = jobs.get()
        if job is None:
            return
        kind, state = job
        k = r.pick(state)
        if kind == "step":   # answered before the next request
            r.done(k)
        out.put(k)


def agents(n, steps, seed=0):
    rng = random.Random(seed)
    opening = "".join(rng.choice("abcdefgh ") for _ in range(5000))
    runs = []
    for a in range(n):
        s, states = opening + f"\nagent {a}\n", []
        for _ in range(steps):
            s += "".join(rng.choice("abcdefgh \n") for _ in range(rng.randint(300, 3000)))
            states.append(s)
        runs.append(states)
    return runs


def main():
    ctx = mp.get_context("spawn")
    table, loads = shared(ctx, REPLICAS, FRONTS)
    jobs = [ctx.Queue() for _ in range(FRONTS)]
    outs = [ctx.Queue() for _ in range(FRONTS)]
    procs = [ctx.Process(target=worker, args=(f, table, loads, jobs[f], outs[f])) for f in range(FRONTS)]
    for p in procs:
        p.start()

    def ask(f, kind, state):
        jobs[f].put((kind, state))
        return outs[f].get()

    ok = True
    runs = agents(16, 12)
    where = {}
    moved = 0
    turn = 0
    for step in range(12):
        for a, states in enumerate(runs):
            k = ask(turn % FRONTS, "step", states[step])
            turn += 1
            if a in where and where[a] != k:
                moved += 1
            where.setdefault(a, k)
    first = [list(where.values()).count(r) for r in range(REPLICAS)]
    print(f"1. affinity: {moved} of {16 * 11} later steps moved; agents per replica {first}")
    ok &= moved == 0 and max(first) - min(first) <= 1

    fresh = agents(64, 1, seed=1)
    count = [0] * REPLICAS
    for i, states in enumerate(fresh):
        count[ask(i % FRONTS, "hold", states[0])] += 1
    print(f"2. spread: 64 first steps in flight per replica {count}")
    ok &= max(count) <= 64 // REPLICAS + SLACK

    busy = where[0]
    loads[busy] += 3 * SLACK   # front end 0's row: that replica now holds many more requests than the rest
    k = ask(0, "step", runs[0][-1] + "\nnext step")
    loads[busy] -= 3 * SLACK
    print(f"3. fallback: agent 0's replica {busy} made busy, its next step went to {k}")
    ok &= k != busy
    k = ask(1, "step", runs[0][-1] + "\nnext step\n" + "x" * 2000)
    print(f"   load restored, the step after went to {k} (its latest saved prefix)")
    for q in jobs:
        q.put(None)
    for p in procs:
        p.join()

    _, loads2 = shared(mp.get_context("spawn"), REPLICAS, FRONTS)
    for i in range(len(loads2)):
        loads2[i] = i + 1
    drop(loads2, 1, REPLICAS)
    left = list(loads2)
    print(f"4. drop: front end 1 zeroed {left}")
    ok &= left == [i + 1 if i // REPLICAS != 1 else 0 for i in range(REPLICAS * FRONTS)]
    # every part of a live stream goes to one replica, from every front end, whatever its state and the loads
    table3, loads3 = shared(mp.get_context("spawn"), REPLICAS, FRONTS)
    fronts = [Router(table3, loads3, f, REPLICAS, FRONTS, SLACK) for f in range(FRONTS)]
    names = [f"stream-{i}" for i in range(64)]
    picks = [{fronts[k % FRONTS].pick(f"part {k}", stream=n) for k in range(6)} for n in names]
    one = all(len(p) == 1 for p in picks)
    spread = len({next(iter(p)) for p in picks})
    counted = sum(loads3) == 6 * len(names)
    print(f"5. streams: each stream on one replica {one}, {spread} of {REPLICAS} replicas used, in flight counted {counted}")
    ok &= one and spread == REPLICAS and counted
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
