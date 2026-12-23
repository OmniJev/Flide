"""What the CUDA graphs of the backbones without recurrent state share (gemma4, lfm2, lfm3). A round of requests (each a
prefix and its branches) is one packed stream, and one graph per length rung serves every round: here are the lengths,
what a request costs, the rung that holds a round, the buffers the stream is staged in and the capture of a graph. A
backbone's own graphs.py adds its buffers, stages the round and runs its decoder over it."""
from __future__ import annotations

import bisect
import logging

import torch

from .parallel import capturing

log = logging.getLogger("flide.graphs")

# stream lengths: the padding at the end is under 32 tokens below 512, under 64 below 4096 and at most 1/32 of the
# round from there on (every token of padding costs as much as a real one in the matrix products)
LADDER = (tuple(range(64, 512, 32)) + tuple(range(512, 4096, 64)) + tuple(range(4096, 8192, 128))
          + tuple(range(8192, 16385, 256)))
BMAX = 1024   # reads per replay (the branches of a round), at most an eighth of its length
REQUESTS = 64   # requests per replay, at most one per 32 tokens of its length


class FlatGraphs:
    def __init__(self, bb, ladder, bmax: int, meta: int, host: int):
        """`meta`: the values of attention metadata a token has (job, branch, position, then the backbone's own);
        `host`: the rows of the host buffer a round is written in before its copy to the device."""
        self.bb = bb
        self.media = bb.vlm is not None
        self.ladder = tuple(ladder)
        self.bmax = bmax
        self.flat_max = n = self.ladder[-1]
        dev = bb.device
        self.ids = torch.zeros(n, dtype=torch.long, device=dev)
        self.pos = torch.zeros(n, dtype=torch.long, device=dev)
        self.meta = torch.zeros(meta, n, dtype=torch.int32, device=dev)
        self.ranges = torch.zeros(n, 4, dtype=torch.int32, device=dev)
        self.reads = torch.zeros(bmax, dtype=torch.long, device=dev)
        # embeddings of the round, vision features in place, filled before each replay
        self.emb = torch.zeros(n, bb.config.hidden_size, device=dev, dtype=bb.dtype)
        self.host = torch.zeros(host, n, dtype=torch.long, pin_memory=True)
        self.host_reads = torch.zeros(bmax, dtype=torch.long, pin_memory=True)
        self.out = torch.zeros(bmax, bb.config.hidden_size, device=dev, dtype=bb.dtype)
        self.staged = torch.cuda.Event()
        self.staged.record()
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.failed: set[int] = set()

    def nread(self, L: int) -> int:
        """Read rows a replay of length L holds (Gemma 4's last layer runs at those rows only)."""
        return min(self.bmax, max(8, L // 8))

    @staticmethod
    def nreq(L: int) -> int:
        """Requests a replay of length L holds: each is a run of prefix rows and one of branch rows in the attention
        tiles, so the tile table has room for 2 nreq + 1 runs (the padding one)."""
        return min(REQUESTS, max(1, L // 32))

    def _rung(self, tokens: int, reads: int, requests: int = 1) -> int | None:
        i = bisect.bisect_left(self.ladder, tokens)
        while i < len(self.ladder) and (self.nread(self.ladder[i]) < reads or self.nreq(self.ladder[i]) < requests):
            i += 1
        return self.ladder[i] if i < len(self.ladder) else None

    def fits(self, prefix_len: int, suffix_lens: list[int]) -> bool:
        return self._rung(prefix_len + sum(suffix_lens), max(1, len(suffix_lens))) is not None

    def shapes(self):
        return list(self.ladder)

    def flat_shapes(self):
        return [("flat", L) for L in self.ladder]

    @staticmethod
    def flat_cost(req) -> tuple[int, int, int]:
        """(tokens, branch reads beyond one, 0) a (prefix, branches) request takes in a stream."""
        pre, sufs = req[0], req[1]
        return len(pre) + sum(map(len, sufs)), (len(sufs) - 1 if len(sufs) > 1 else 0), 0

    def flat_rung(self, requests: int, tokens: int, branches: int, chunks: int = 0) -> int | None:
        return self._rung(tokens, requests + branches, requests) if requests else None

    def flat_shape(self, reqs) -> int | None:
        cost = [self.flat_cost(r) for r in reqs]
        return self.flat_rung(len(reqs), sum(c[0] for c in cost), sum(c[1] for c in cost))

    @torch.inference_mode()
    def _record(self, graphs: dict, failed: set, key, stage, body, lost: str, mode: str = "global") -> bool:
        """Whether `graphs[key]` holds the graph of `body()`, captured now if it was not tried yet: over the round
        `stage()` writes, once `body()` has run on it outside a graph (which compiles its kernels). A capture that
        fails is logged as `lost`, a format of the key, the error's type and its text, and goes into `failed`."""
        if key in graphs:
            return True
        if key in failed:
            return False
        try:
            stage()
            body()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with capturing(g, self.pool, mode):
                body()
            torch.cuda.synchronize()
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            log.warning(lost, key, type(exc).__name__, str(exc)[:200])
            failed.add(key)
            torch.cuda.empty_cache()
            return False
        graphs[key] = g
        return True

    def capture_flat(self, log_fn=None, max_tokens: int | None = None) -> None:
        self.capture_all(log_fn, max_tokens)

    def _stage_dummy(self, L: int) -> None:
        """A round of padding alone: every token a job of its own that sees itself only."""
        ar = torch.arange(L, device=self.ids.device)
        self.ids[:L].fill_(0)
        self.pos[:L].copy_(ar)
        self.meta[0, :L].copy_(-1 - ar)
        self.meta[1, :L].fill_(-2)
        self.meta[2, :L].zero_()
        self.emb[:L].zero_()
        self.ranges[:L, :2].zero_()
        self.ranges[:L, 2].copy_(ar)
        self.ranges[:L, 3].copy_(ar + 1)
        self.reads.zero_()

    @torch.inference_mode()
    def run(self, prefix: list[int], suffixes: list[list[int]], lazy: bool = True):
        """Final-norm hidden states [n_branches, hidden] at the last token of every branch, or None (with
        `lazy=False` also when its graph was not captured already)."""
        if not lazy:
            L = self.flat_shape([(prefix, suffixes)])
            if L is None or L not in self.graphs:
                return None
        return self.run_flat([(prefix, suffixes)])

# SPDX-License-Identifier: Apache-2.0
