"""Requests from CUDA graphs (lfm2), one or several per replay.

LFM2 keeps no recurrent state either, so a round is one packed stream as on gemma4 (backbones/flat.py): every prefix,
then every branch, then padding, with the attention metadata (job, branch, position, key ranges) and the
convolution's gather indices (each token's earlier inputs in its own sequence: a branch's first tokens read the end
of its prefix) staged next to the tokens. One graph per length rung serves every round; a one-branch request runs as
one sequence. Padding tokens are jobs of their own that see themselves only and read zeros before them, so they never
touch a real token. The graph gathers the final-norm hidden state at every branch's last token. Image features are
computed before the replay and written into the round's embeddings.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..base import capture_progress
from ..flat import BMAX, LADDER, FlatGraphs, log
from .meta import _Meta


class Lfm2Graphs(FlatGraphs):
    block_attention = False
    prefix_attention = False

    def __init__(self, bb, ladder=LADDER, bmax: int = BMAX):
        self.keep = bb.decoder().keep
        k = max(1, self.keep)
        # meta: job, branch, position; host: ids, pos, those three, 4 ranges, each token's k earlier inputs
        super().__init__(bb, ladder, bmax, meta=3, host=9 + k)
        self.prev = torch.zeros(self.flat_max, k, dtype=torch.long, device=bb.device)

    def _body(self, L: int):
        dec = self.bb.decoder()
        meta = _Meta((self.meta[0, :L], self.meta[1, :L], self.meta[2, :L]), self.ranges[:L],
                     groups=2 * self.nreq(L) + 1)
        h, _ = dec(self.emb[:L], self.pos[:L], meta, self.prev[:L])
        n = self.nread(L)
        self.out[:n].copy_(dec.final(h.index_select(0, self.reads[:n])))

    def capture(self, L: int) -> bool:
        return self._record(self.graphs, self.failed, L, lambda: self._stage_dummy(L), lambda: self._body(L),
                            "CUDA graph (lfm2, %d tokens) not captured (%s: %s); that length runs eagerly")

    def capture_all(self, log_fn=None, max_tokens: int | None = None) -> None:
        t0 = time.perf_counter()
        lengths = sorted((x for x in self.ladder if max_tokens is None or x <= max_tokens), reverse=True)
        for i, L in enumerate(lengths, 1):
            self.capture(L)
            capture_progress(i, len(lengths), t0, "CUDA graphs (lfm2)", log_fn or log.info)
        (log_fn or log.info)(f"captured {len(self.graphs)} CUDA graphs (lfm2) in {time.perf_counter() - t0:.1f}s")

    def _stage_dummy(self, L: int) -> None:
        super()._stage_dummy(L)
        self.prev[:L].fill_(L)

    @torch.inference_mode()
    def run_flat(self, reqs):
        """Final-norm hidden states at the last token of every branch of a round of (prefix, branches) requests, in
        request and branch order, one replay; None when the round does not fit."""
        if any(len(r) > 3 and r[3] for r in reqs) or any(len(r) > 4 and r[4] is not None for r in reqs):
            return None   # causal requests read at their branches' last tokens only
        L = self.flat_shape(reqs)
        if L is None or not self.capture(L):
            return None
        self._stage(reqs, L)
        self.graphs[L].replay()
        return self.out[: sum(max(1, len(r[1])) for r in reqs)].clone()

    def _stage(self, reqs, L: int) -> None:
        self.staged.synchronize()
        K = self.keep
        h = self.host.numpy()[:, :L]
        ids, pos, job, br, mpos = h[0], h[1], h[2], h[3], h[4]
        r = h[5:9]
        prev = h[9: 9 + max(1, K)]
        reads = self.host_reads.numpy()
        items = []
        for req in reqs:
            media = req[2] if len(req) > 2 else None
            items.append((req[0] + req[1][0], [], media) if len(req[1]) == 1 else (req[0], req[1], media))
        ks = np.arange(1, max(1, K) + 1)[:, None]
        at, starts = 0, []
        for j, (seq, _, _) in enumerate(items):
            n = len(seq)
            s = slice(at, at + n)
            ar = np.arange(n)
            ids[s] = seq
            pos[s] = ar
            job[s] = j
            br[s] = -1
            r[0, s] = at
            r[1, s] = ar + at + 1
            r[2:, s] = 0
            back = ar[None] - ks
            prev[:, s] = np.where(back >= 0, at + back, L)
            starts.append(at)
            at += n
        nread = b = 0
        for j, (seq, sufs, _) in enumerate(items):
            n, p0 = len(seq), starts[j]
            if not sufs:
                reads[nread] = p0 + n - 1
                nread += 1
            for sfx in sufs:
                m = len(sfx)
                s = slice(at, at + m)
                ar = np.arange(m)
                ids[s] = sfx
                pos[s] = ar + n
                job[s] = j
                br[s] = b
                r[0, s] = p0
                r[1, s] = p0 + n
                r[2, s] = at
                r[3, s] = ar + at + 1
                back = ar[None] - ks
                pre = n + back
                prev[:, s] = np.where(back >= 0, at + back, np.where(pre >= 0, p0 + pre, L))
                reads[nread] = at + m - 1
                nread += 1
                at += m
                b += 1
        s = slice(at, L)
        ar = np.arange(at, L)
        ids[s] = 0
        pos[s] = 0
        job[s] = -1 - ar
        br[s] = -2
        r[0:2, s] = 0
        r[2, s] = ar
        r[3, s] = ar + 1
        prev[:, s] = L
        mpos[:] = pos
        reads[nread:] = 0
        t = self.host[:, :L]
        self.ids[:L].copy_(t[0], non_blocking=True)
        self.pos[:L].copy_(t[1], non_blocking=True)
        self.meta[:, :L].copy_(t[2:5], non_blocking=True)
        self.ranges[:L].copy_(t[5:9].T, non_blocking=True)
        self.prev[:L].copy_(t[9: 9 + max(1, K)].T, non_blocking=True)
        self.reads.copy_(self.host_reads, non_blocking=True)
        self.staged.record()
        self.emb[:L] = self.bb.lm.embed_tokens(self.ids[:L])
        for j, (seq, _, media) in enumerate(items):
            if media is not None:
                s = slice(starts[j], starts[j] + len(seq))
                self.emb[s] = self.bb.encode_vision(self.ids[s], self.emb[s], [media[0]])

# SPDX-License-Identifier: Apache-2.0
