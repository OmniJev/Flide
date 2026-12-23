"""Online serving: many clients, one GPU.

Requests are planned on a pool of CPU threads (each with its own copy of the family, since tokenizers keep
mutable state), then queued for the GPU thread. The GPU thread takes everything waiting, optionally after
a short window, and runs it as one round:

A round runs as one replay of a flat graph: every prefix and branch of the round in one stream with no padding
between them, graphs captured at start; a request alone runs this way too. Rounds that do not fit the flat graphs
run as a packed eager forward.

With the session cache, a request that resumes a saved state (an agent's next step) computes a small part of its
tokens. The GPU thread then takes the waiting requests in order of when each would be done if it ran alone from its
arrival (arrival plus its tokens to compute at the rate the GPU has computed so far), so such a request goes ahead of
long ones that came shortly before it, and a long one waits at most about its own run time longer than in arrival
order (`_take_ordered`).

Head outputs go back to the request's thread, which finishes the answer. Planning and finishing of other
requests overlap the GPU round.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from ..states import ROUND_ROWS
from .merge import _key, shared_tokens
from .session import chain, hashed, prefix_key

log = logging.getLogger("flide.online")


def _fail(future: cf.Future, exc: BaseException) -> None:
    """End `future` with `exc`, or with a RuntimeError in place of one the server that awaits it could not answer with: an
    asyncio future takes no StopIteration, so it would never end, and a cancellation or an exit would stop the server's
    own task, or the server."""
    if isinstance(exc, (StopIteration, cf.CancelledError)) or not isinstance(exc, Exception):
        told = RuntimeError(f"{type(exc).__name__}: {exc}")
        told.__cause__ = exc
        exc = told
    future.set_exception(exc)


class PlannerPool:
    """CPU work that can be removed from the waiting queue as soon as its future is cancelled."""

    def __init__(self, workers: int, initializer: Callable):
        self._workers = workers
        self._draining = 0
        self._lock = threading.Lock()
        self._pending: OrderedDict[cf.Future, Callable] = OrderedDict()
        self._pool = cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="flide-plan", initializer=initializer)
        barrier = threading.Barrier(workers + 1)
        for _ in range(workers):
            self._pool.submit(barrier.wait)
        barrier.wait()

    def submit(self, work: Callable) -> cf.Future:
        future: cf.Future = cf.Future()
        future.add_done_callback(self._discard)
        with self._lock:
            self._pending[future] = work
            if self._draining < self._workers:
                try:
                    self._pool.submit(self._drain)
                except RuntimeError:
                    del self._pending[future]
                    raise
                self._draining += 1
        return future

    def _discard(self, future: cf.Future) -> None:
        if future.cancelled():
            with self._lock:
                self._pending.pop(future, None)

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._draining -= 1
                    return
                future, work = self._pending.popitem(last=False)
            if future.set_running_or_notify_cancel():
                try:
                    result = work()
                except BaseException as exc:
                    _fail(future, exc)
                else:
                    future.set_result(result)
                    del result
            del future, work


def _adds(plan, seen: set, keep: bool = True) -> int:
    """Tokens a plan adds to a round: its branches alone when a plan of the round already has its prefix, as the
    engine runs those as one plan, the prefix once (merge.py; with the session cache rounds are `_take_ordered`); `keep`
    records its prefix in `seen`."""
    key = _key(plan) if getattr(plan, "prefix", None) else None
    if key is not None and key in seen:
        return plan.tokens - len(plan.prefix)
    if key is not None and keep:
        seen.add(key)
    return plan.tokens


@dataclass
class _Item:
    plan: Any
    future: cf.Future
    t_in: float = field(default_factory=time.perf_counter)
    # set when the GPU thread first sees it in an ordered batcher:
    cost: int = 0          # tokens to compute (`Engine.cost`)
    shares: bool = False   # whether a round runs a start it has in common with others once (`Engine.shares_starts`)
    key: tuple | None = None   # then what stands for its whole prefix (session.prefix_key)


class _Pending:
    def __init__(self):
        self._condition = threading.Condition()
        self._items: OrderedDict[cf.Future, _Item] = OrderedDict()

    def put(self, item: _Item) -> None:
        with self._condition:
            self._items[item.future] = item
            self._condition.notify()

    def discard(self, future: cf.Future) -> None:
        with self._condition:
            self._items.pop(future, None)

    def get(self, timeout: float | None = None) -> _Item:
        with self._condition:
            if not self._condition.wait_for(lambda: self._items, timeout):
                raise queue.Empty
            return self._items.popitem(last=False)[1]


class Batcher:
    def __init__(self, engine, planners: int = 4, window_ms: float = 0.0, max_round_tokens: int | None = None,
                 gather_ms: float | None = None):
        self.engine = engine
        self.window = window_ms / 1000
        # while requests are still being planned, a round waits up to `gather_ms` for them (under load the answers
        # of a round go out together and the next requests come back one by one; taking only what is queued would
        # split them into rounds too small to batch)
        self.gather = (2.0 if gather_ms is None else gather_ms) / 1000
        self._planning = 0
        self._count = threading.Lock()
        self.max_round_tokens = max_round_tokens or engine.budget
        replay = getattr(engine, "capture_rounds", lambda: None)()
        # a round is at most one flat replay: under load the next round is queued while this one runs, so small rounds
        # keep requests in arrival order instead of waiting behind several replays
        if replay is not None and max_round_tokens is None:
            self.max_round_tokens = replay
        self._carry: _Item | None = None   # the request that did not fit the last round: first in the next
        self.ordered = getattr(engine, "sessions", None) is not None
        self._waiting: list[_Item] = []   # requests the ordered GPU thread has taken off the queue, with their cost
        self._computed = 0                # tokens the rounds so far computed, and the GPU time they took
        self._busy = 0.0
        self._last = 0.0
        self.q = _Pending()
        self._parts: dict = {}   # a live stream's key -> the future of its last part handed in
        self._parts_lock = threading.Lock()
        self._local = threading.local()
        self._planners = PlannerPool(planners, self._init_planner)
        self.rounds = 0
        self.requests = 0
        self.queue_s = 0.0
        self.forward_s = 0.0
        self.max_round = 0
        self._thread = threading.Thread(target=self._loop, name="flide-gpu", daemon=True)
        self._thread.start()

    def _init_planner(self):
        self._local.format = self.engine.format.for_thread()
        self._local.format.prepare()

    def _format(self):
        f = getattr(self._local, "format", None)
        return f if f is not None else self.engine.format

    # ---- caller side ----------------------------------------------------------------------------

    def _planned(self, n: int) -> None:
        with self._count:
            self._planning += n

    def plan(self, request, **options) -> cf.Future:
        """Plan a request; the caller passes the plan to `forward` (a plan that fails is no longer counted)."""
        self._planned(1)
        fut = self._planners.submit(lambda: self._hashed(self._format().plan(request, **options)))
        fut.add_done_callback(lambda f: (f.cancelled() or f.exception() is not None) and self._planned(-1))
        return fut

    def _hashed(self, plan):
        """`plan`, with the session cache on its prefix's block hashes made here, on the planner's thread."""
        return hashed(plan) if self.ordered else plan

    def follow_up(self, request, plan, branches, **options) -> cf.Future:
        """The family's next plan for a request after `plan`, or None; a next plan is counted until its `forward`."""
        def run():
            nxt = self._format().follow_up(request, plan, branches, **options)
            if nxt is not None:
                self._hashed(nxt)
                self._planned(1)
            return nxt

        return self._planners.submit(run)

    def finish(self, request, plan, branches, **options) -> cf.Future:
        return self._planners.submit(lambda: self._format().finish(request, plan, branches, **options))

    def discard_plan(self, plan) -> None:
        self._planned(-1)

    def forward(self, plan) -> cf.Future:
        """Head outputs of one plan, as `Format.finish` takes them. A live stream's part goes into the queue once the
        parts of its stream handed in before it are done, so the parts run in the order they reach the batcher,
        however many front ends they came through."""
        item = _Item(plan, cf.Future())
        item.future.add_done_callback(lambda f: f.cancelled() and self.q.discard(f))
        key = plan.stream.key if getattr(plan, "stream", None) is not None else None
        if key is None:
            self.q.put(item)
        else:
            self._after_parts(key, item)
        self._planned(-1)
        return item.future

    def _after_parts(self, key, item: _Item) -> None:
        """Queue a stream's part when its stream's gate opens; its own gate opens when it is done (or, cancelled while
        it waited, at once): the part after a cancelled one still waits for the one before."""
        gate: cf.Future = cf.Future()
        with self._parts_lock:
            before, self._parts[key] = self._parts.get(key), gate

        def open_gate(_=None):
            with self._parts_lock:
                if self._parts.get(key) is gate:
                    del self._parts[key]
            gate.set_result(None)

        def start(_=None):
            if item.future.cancelled():
                open_gate()
            else:
                item.future.add_done_callback(open_gate)
                self.q.put(item)

        if before is None:
            start()
        else:
            before.add_done_callback(start)

    def cancel_forward(self, future: cf.Future) -> None:
        future.cancel()

    def stats(self) -> dict:
        """What this batcher has served since start, and where the GPU thread's time went."""
        return {"rounds": self.rounds, "requests": self.requests, "planning": self._planning,
                "queue_s": round(self.queue_s, 3), "forward_s": round(self.forward_s, 3),
                "max_round": self.max_round, "avg_round": round(self.requests / self.rounds, 2) if self.rounds else 0.0,
                "streams": streams.stats() if (streams := getattr(self.engine, "streams", None)) is not None else None}

    # ---- GPU thread ------------------------------------------------------------------------------

    def _take(self, wait: bool) -> list[_Item]:
        if self._carry is not None:
            items, self._carry = [self._carry], None
        else:
            try:
                items = [self.q.get(timeout=None if wait else 0)]
            except queue.Empty:
                return []
        seen: set = set()
        tokens = _adds(items[0].plan, seen)
        start = time.perf_counter()
        while tokens < self.max_round_tokens:
            try:
                item = self.q.get(timeout=0)
            except queue.Empty:
                waited = time.perf_counter() - start
                limit = max(self.window, self.gather if self._planning > 0 else 0.0)
                if waited >= limit:
                    break
                try:
                    item = self.q.get(timeout=min(limit - waited, 0.0005))
                except queue.Empty:
                    continue
            add = _adds(item.plan, seen, keep=False)
            if tokens + add > self.max_round_tokens:
                self._carry = item
                break
            items.append(item)
            tokens += _adds(item.plan, seen)
        return items

    def _pull(self, timeout: float | None = None) -> None:
        """Move the queued requests to the waiting list with their cost: waits for one up to `timeout` (None: as long
        as it takes, 0: not at all). One the engine cannot cost gets the error."""
        try:
            item = self.q.get(timeout=timeout)
        except queue.Empty:
            return
        while True:
            try:
                item.cost, item.shares = self.engine.cost(item.plan), self.engine.shares_starts(item.plan)
                item.key = prefix_key(item.plan) if item.shares else None
                self._waiting.append(item)
            except Exception as exc:
                log.exception("a request failed before its round")
                if item.future.set_running_or_notify_cancel():
                    _fail(item.future, exc)
            try:
                item = self.q.get(timeout=0)
            except queue.Empty:
                return

    @staticmethod
    def _takes(item: _Item, seen: set) -> tuple[int, int]:
        """What a request takes of a round of the session cache: the tokens the round computes for it, past what the
        cache holds and the start an earlier one of the round (`seen`, which it joins) runs for both; and the rows of
        its prefix, none when an earlier one has the same to its last token. A request the session graphs do not take
        counts whole: the packed path lays its saved keys and values out beside the tokens it computes."""
        plan = item.plan
        if not item.shares:
            return plan.tokens, 0
        tokens = item.cost - shared_tokens(plan, plan.tokens - item.cost, seen)
        rows = 0 if item.key in seen else len(plan.prefix)
        seen.update(chain(plan))
        seen.add(item.key)
        return tokens, rows

    def _take_ordered(self, wait: bool) -> list[_Item]:
        """A round from the waiting requests, the soonest done first (arrival plus cost over the rate computed so far;
        arrival order until a round has run). A request costing more than twice what the round holds so far waits
        for the next round, so a long one does not hold back the short ones ahead of it. Requests cancelled while
        they waited leave the list; without `wait`, nothing waiting gives an empty round."""
        if not self._waiting:
            self._pull(None if wait else 0)
        start = time.perf_counter()
        ready, held, counted, seen = 0, 0, 0, set()   # what the waiting requests take, how many are in, their hashes
        while True:
            for it in self._waiting[counted:]:
                add, rows = self._takes(it, seen)
                ready, held = ready + add, held + rows
            counted = len(self._waiting)
            if ready >= self.max_round_tokens or held >= ROUND_ROWS:
                break
            self._pull(0)
            waited = time.perf_counter() - start
            limit = max(self.window, self.gather if self._planning > 0 else 0.0)
            if waited >= limit:
                break
            self._pull(min(limit - waited, 0.0005))
        self._waiting = [it for it in self._waiting if not it.future.cancelled()]
        rate = self._computed / self._busy if self._busy > 0 else 0.0
        self._waiting.sort(key=(lambda it: it.t_in + it.cost / rate) if rate > 0 else (lambda it: it.t_in))
        n = tokens = held = cost = 0
        seen = set()
        for it in self._waiting:
            add, rows = self._takes(it, seen)
            if n and (tokens + add > self.max_round_tokens or held + rows > ROUND_ROWS or it.cost > 2 * cost):
                break
            n += 1
            tokens += add
            held += rows
            cost += it.cost
        items, self._waiting = self._waiting[:n], self._waiting[n:]
        return items

    def _loop(self):
        device = self.engine.backbone.device
        platform = getattr(self.engine, "platform", None)
        if platform is not None:   # a device a package adds: its platform picks it for this thread
            platform.set_device(self.engine.device)
        elif getattr(device, "type", None) == "cuda":   # an engine on another device (mlx) runs its own way
            torch.cuda.set_device(device)
        inflight = None   # (items, launched round, start): queued on the GPU, outputs not yet collected
        while True:
            wait = inflight is None
            items = self._take_ordered(wait) if self.ordered else self._take(wait)
            items = [item for item in items if item.future.set_running_or_notify_cancel()]
            if not items:
                if inflight is not None:
                    self._deliver(*inflight)
                    inflight = None
                continue
            t0 = time.perf_counter()
            launched, failed = self._launch(items)
            # the next round is on the GPU behind this one: now wait for the previous round's outputs
            if inflight is not None:
                self._deliver(*inflight)
            inflight = (items, launched, t0) if failed is None else None
            if failed is not None:
                self._apart(items, [failed] * len(items))

    def _launch(self, items):
        """(the round of `items`, launched, None), or (None, why it failed): one bad round must not take the server down.
        The error comes without its frames, which hold on to the memory the round had."""
        try:
            return self.engine.forward_launch([it.plan for it in items], mode="batch"), None
        except Exception as exc:
            log.exception("round of %d requests failed", len(items))
            return None, exc.with_traceback(None)

    def _apart(self, items, outs) -> None:
        """The requests of a round that got an error (`outs`: what each got), each in a round of its own, so one that
        cannot run (a picture the card has no memory for) fails alone. A live stream's part gets the error: its stream
        refused it, or it may have run already."""
        for it, why in zip(items, outs):
            if not isinstance(why, Exception):
                continue
            t0 = time.perf_counter()
            if len(items) > 1 and getattr(it.plan, "stream", None) is None:
                launched, why = self._launch([it])
            if why is None:
                self._deliver([it], launched, t0)
            else:
                _fail(it.future, why)

    def _deliver(self, items, launched, t0):
        try:
            outs, paths = self.engine.forward_collect(launched)
        except Exception as exc:
            log.exception("round of %d requests failed", len(items))
            for it in items:
                _fail(it.future, exc)
            return
        now = time.perf_counter()
        dt = now - t0
        ran = [it for it, out in zip(items, outs) if not isinstance(out, Exception)]
        if self.ordered:   # GPU time of this round: from its launch or the previous round's end, whichever is later
            self._busy += now - max(t0, self._last)
            self._computed += sum(it.cost for it in ran)
            self._last = now
        self.rounds += 1
        self.requests += len(ran)
        self.queue_s += sum(t0 - it.t_in for it in ran)
        self.forward_s += dt
        self.max_round = max(self.max_round, len(items))
        for it, out, path in zip(items, outs, paths):
            if not isinstance(out, Exception):   # those with an error once the others have their answers
                it.future.set_result((out, {"path": path, "round": len(items), "queue_s": t0 - it.t_in,
                                            "forward_s": dt}))
        self._apart(items, outs)

# SPDX-License-Identifier: Apache-2.0
