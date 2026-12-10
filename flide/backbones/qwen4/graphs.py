"""CUDA graphs for Qwen4 decoders: Qwen3.5's flat graphs (graphs.py there: a round of requests as one stream of
prefixes, branches and padding, staged into fixed buffers and replayed) with Qwen4's layer: the four residual streams
read and written through their gated residuals, Gated DeltaNet with the checkpoint's output gate, and the n-gram
features (PLE) of the layers that have them. With the n-gram tables on the device the graph computes those features
itself (the n-gram ids from the token and its predecessors along its own sequence, as decoder.ngram_ids, the table's
rows and the rows the dilated convolution reads, from the stream's predecessor rows `src`); with a table in host
memory the staging gathers the rows there and copies them in beside the convolution's rows.

A round whose sequences are all at most `causal_len` tokens replays a "flat" graph (QSA is causal attention there); one
with a longer sequence replays a "flats" graph of the same length, whose attention layers also run QSA's choice and
sparse attention for the far queries (qsa.py), every row of the last layer included. Block attention (a request's
fourth field True) needs nothing more: the staged key ranges say how far each query sees, and QSA reads that from them
(qsa.QsaMeta.last). Sessions, media and requests read at every position take the packed forward."""
from __future__ import annotations

import numpy as np
import torch

from ... import settings
from ...kernels import attention as attn_kernel
from ...kernels.fp8 import mm
from ..base import norm_eps
from ..qwen35.graphs import _flat_layout, RequestGraphs, flat_dims
from ..qwen35.ops import ffn, last_qkv, qk_norm_rope, rows_ranges
from ..qwen35.ops import gate as gate_out
from .ops import gated_residual, inject, ngram_ids, ple


class Qwen4Graphs(RequestGraphs):
    block_attention = True
    prefix_attention = False
    branch_media = False

    def __init__(self, bb):
        super().__init__(bb)
        # the per-layer states of the sequence, branch and session graphs, which Qwen4 does not run (about 0.7 GiB)
        for name in ("K", "V", "conv", "S", "conv_mark", "S_mark", "conv_mark2", "S_mark2"):
            setattr(self, name, {})
        self.media = False
        self.ple_layers = list(bb.ple_layers)
        self.ple_emb, self.ple_rows, self.host_emb, self.host_rows = {}, None, {}, None
        # the tables where they are now (load placed them): on the device the graph reads them itself
        self.ngram_inside = all(bb.ngram[i] is None or bb.ngram[i].device.type != "cpu" for i in self.ple_layers)
        if self.ple_layers:
            first = bb.layers[self.ple_layers[0]].ple
            K, dil = first.conv1d.kernel_size[0], first.conv1d.dilation[0]
            self.conv_back = [(K - 1 - k) * dil for k in range(K)]   # oldest first, the token itself last
            mod = bb.layers[self.ple_layers[0]].ple.ple_embedding
            self.ngram = {i: tuple(b.cpu().numpy().astype(np.int64) for b in (
                bb.layers[i].ple.ple_embedding.layer_multipliers, bb.layers[i].ple.ple_embedding.ngram_heads_vocab_sizes,
                bb.layers[i].ple.ple_embedding.ngram_heads_offsets)) for i in self.ple_layers}
            self.eos, self.ngram_size, self.per_ngram = int(mod.eos_token_id), int(mod.ngram_size), int(mod.heads_per_ngram)
            if not self.ngram_inside:
                self._host_buffers()
        self.ple_staged = torch.cuda.Event()
        self.ple_staged.record()

    # ---- what runs here -----------------------------------------------------------------------

    def fits(self, prefix_len, suffix_lens) -> bool:   # no sequence or branch graphs
        return False

    def flat_shape(self, reqs):
        for r in reqs:
            if len(r) > 2 and r[2] is not None or len(r) > 3 and r[3] == "prefix" or self.whole(r):
                return None
        return super().flat_shape(reqs)

    def flat_shapes(self) -> list[tuple]:
        """Qwen3.5's flat graphs, and the "flats" graph of every length past causal_len, so a long round finds its
        graph captured at start (captured on first use, it cost that round about 130 ms)."""
        shapes = super().flat_shapes()
        return shapes + [("flats", T) for _, T in shapes if T > self.bb.causal_len]

    def _long(self, r) -> bool:
        """A request with a sequence past causal_len: some query sees more keys than QSA keeps."""
        return len(r[0]) + max((len(s) for s in r[1]), default=0) > self.bb.causal_len

    def run_flat(self, reqs, media=None):
        if not any(self._long(r) for r in reqs):
            return super().run_flat(reqs, media)
        T = self.flat_shape(reqs)
        if T is None or any(media or ()) or not self.capture(("flats", T)):
            return None
        self._stage_flat(reqs, T, media)
        self.graphs[("flats", T)].replay()
        n = sum(max(1, len(r[1])) if len(r) < 5 else len(r[4]) if len(r[1]) == 1 else sum(map(len, r[4])) for r in reqs)
        return self.out_flat[:n].clone()

    def _body(self, shape):
        if shape[0] == "flats":
            return lambda: self._flat(shape[1], sparse=True)
        return super()._body(shape)

    def capture_all(self, log_fn=None, max_tokens=None) -> None:
        return None

    def capture_sessions(self, log_fn=None) -> None:
        return None

    def capture_sflat(self, log_fn=None) -> None:
        return None

    def run(self, *a, **k):
        return None

    def run_media(self, *a, **k):
        return None

    def run_session(self, *a, **k):
        return None

    def run_sflat(self, *a, **k):
        return None

    def sflat_shape(self, reqs):
        return None

    # ---- staging --------------------------------------------------------------------------------

    def _host_buffers(self) -> None:
        """The buffers the staging fills when a table is in host memory: the features and convolution rows, pinned
        on the host and on the device."""
        if self.ple_rows is not None:
            return
        T, K = self.flat_max, len(self.conv_back)
        self.ple_rows = torch.full((T, K), -1, dtype=torch.long, device=self.device)
        self.host_rows = torch.full((T, K), -1, dtype=torch.long, pin_memory=True)
        for i in self.ple_layers:
            dim = self.bb.layers[i].ple.key_proj.weight.shape[1]
            self.ple_emb[i] = torch.zeros(T, dim, device=self.device, dtype=self.dtype)
            self.host_emb[i] = torch.zeros(T, dim, dtype=self.dtype, pin_memory=True)

    def _stage_flat(self, reqs, T: int, branch_media=None) -> None:
        super()._stage_flat(reqs, T, branch_media)
        if not self.ple_layers or self.ngram_inside:
            return
        self._host_buffers()
        lay = _flat_layout(T)
        buf = self.host_flat.numpy()
        col = lambda k: buf[lay[k][0]: lay[k][1]].astype(np.int64)
        ids, pos, job, br = col("ids"), col("pos"), col("job"), col("branch")
        r = col("ranges").reshape(4, T)
        real = job >= 0
        # each real token's row by (owner, position): a prefix (or one merged sequence) is owned by its request, a
        # branch by itself; a branch token past its prefix looks back in its own rows, else in its prefix's
        J = int(job[real].max()) + 1 if real.any() else 1
        L = int(pos[real].max()) + 1 if real.any() else 1
        owner = np.where(br >= 0, J + br, job)
        table = np.full((J + int(br.max()) + 1 + 1) * L if real.any() else 1, -1, np.int64)
        table[(owner * L + pos)[real]] = np.nonzero(real)[0]
        plen = r[1] - r[0]

        def back(s):
            q = pos - s
            own = (br >= 0) & (q >= plen)
            at = np.where(own, owner * L + q, job * L + q)
            ok = real & (q >= 0)
            out = np.full(T, -1, np.int64)
            out[ok] = table[at[ok]]
            return out

        self.ple_staged.synchronize()
        rows = self.host_rows.numpy()
        for k, s in enumerate(self.conv_back):
            rows[:T, k] = np.where(real, np.arange(T), -1) if s == 0 else back(s)
        # the n-gram ids: the token and its predecessors, end-of-text cutting the history (decoder.ngram_ids)
        shifted, cut = [ids], np.zeros(T, bool)
        for s in range(1, self.ngram_size):
            prev = back(s)
            t = np.where(prev >= 0, ids[np.maximum(prev, 0)], self.eos)
            cut |= t == self.eos
            shifted.append(np.where(cut, self.eos, t))
        for i in self.ple_layers:
            mult, sizes, offs = self.ngram[i]
            blocks = []
            for n in range(2, self.ngram_size + 1):
                a = (n - 2) * self.per_ngram
                mixed = shifted[0] * mult[0]
                for k in range(1, n):
                    mixed = np.bitwise_xor(mixed, shifted[k] * mult[k])
                blocks.append(np.remainder(mixed[:, None], sizes[None, a: a + self.per_ngram])
                              + offs[None, a: a + self.per_ngram])
            ng = torch.from_numpy(np.concatenate(blocks, axis=1).reshape(-1))
            tab = self.bb.ngram[i]
            if tab is not None and tab.device.type != "cpu":   # the table on the device: its rows read there
                got = self.bb.ngram_rows(i, ng.to(tab.device)).view(T, -1).to(self.dtype)
                got.masked_fill_(~torch.from_numpy(real).to(tab.device)[:, None], 0)
                self.ple_emb[i][:T].copy_(got)
                continue
            out = self.host_emb[i][:T]
            if tab is None:
                out.zero_()
            else:
                out.copy_(self.bb.ngram_rows(i, ng).view(T, -1).to(self.dtype))
                out[~torch.from_numpy(real)] = 0
            self.ple_emb[i][:T].copy_(out, non_blocking=True)
        self.ple_rows[:T].copy_(self.host_rows[:T], non_blocking=True)
        self.ple_staged.record()

    def _ple_inputs(self, f, T: int):
        """The PLE layers' n-gram features {layer: [T, dim]} and the convolution's rows [T, K] for the staged round,
        on the device: each token's predecessors along its own sequence from `src` (1, 2 and 3 back; further ones by
        steps of 3), then the staging's ids, table rows and zeros at the padding."""
        src = f["src"].view(3, T).long()
        real = f["job"][:T] >= 0
        done = {}

        def back(s):
            if s not in done:
                d = min(s, 3)
                p = src[d - 1] if s == d else back(s - d)
                done[s] = p if s == d else torch.where(p >= 0, src[d - 1][p.clamp(min=0)], -1)
            return done[s]

        here = torch.arange(T, device=src.device)
        rows = torch.stack([torch.where(real, here if s == 0 else back(s), -1) for s in self.conv_back], dim=1)
        ids = f["ids"][:T].long()
        prev = torch.stack([torch.where(real, back(s), -1) for s in range(1, self.ngram_size)], dim=1)
        embs = {}
        for i in self.ple_layers:
            tab, dim = self.bb.ngram[i], self.bb.layers[i].ple.key_proj.weight.shape[1]
            if tab is None:
                embs[i] = torch.zeros(T, dim, device=src.device, dtype=self.dtype)
                continue
            ng = ngram_ids(self.bb.layers[i].ple.ple_embedding, ids, prev).flatten()
            embs[i] = self.bb.ngram_rows(i, ng).view(T, -1).to(self.dtype).masked_fill(~real[:, None], 0)
        return embs, rows

    # ---- the flat graph's body ------------------------------------------------------------------

    def _flat(self, T: int, sess: bool = False, whole: bool = False, sparse: bool = False):
        """Qwen4's layers over the staged round (the stream in its four residual streams); the final mixer's output at
        every read lands in `out_flat`."""
        assert not sess and not whole
        bb, lm = self.bb, self.lm
        P, B, C = flat_dims(T)
        f = self._flat_inputs(T)
        h = self.emb_flat[:T]
        cos, sin = lm.rotary_emb(h[None], f["pos3"].view(3, 1, T))
        cos, sin = cos[0], sin[0]
        tok = (f["job"], f["branch"], f["pos"])
        r = f["ranges"].view(4, T)
        # tiles never span two requests: at most 2P + 1 runs of one group, P + B + 1 with tiles of one branch each
        # (batch-invariant products), as qwen35/graphs.py counts them
        R = attn_kernel.block_ranges(r[0], r[1], r[2], r[3], self.attn_cfg["BLOCK_M"], self.attn_cfg["BLOCK_N"],
                                     exact=True, groups=P + B + 1 if settings.batch_invariant else 2 * P + 1)
        src = f["src"].view(3, T)
        slots = (f["cu"], f["chunks"].view(C, 2), (P,), f["h0"])
        reads = f["reads"]
        top = self._last_layer()
        if sparse:   # the causal kernel for the near queries only (their tiles end where the far ones start: at most
            # two runs a request's prefix and two a branch, and the padding), the far ones through QSA
            from .qsa import QsaMeta, near_ranges, qsa_far

            qmeta = QsaMeta(f["pos"], f["branch"], r[0], r[1], r[2], r[3], r.stride(1), bb.qsa[0], bb.causal_len,
                            P + B + 1, T // bb.qsa[0] + 1, bb.config.head_dim, self.dtype, job=f["job"])
            r_near = near_ranges(r, qmeta.last, bb.causal_len)
            R_near = attn_kernel.block_ranges(r_near[0], r_near[1], r_near[2], r_near[3], self.attn_cfg["BLOCK_M"],
                                              self.attn_cfg["BLOCK_N"], exact=True, groups=2 * (P + B) + 1)
        if not self.ple_layers:
            embs, conv_rows = {}, None
        elif self.ngram_inside:
            embs, conv_rows = self._ple_inputs(f, T)
        else:
            embs, conv_rows = {i: e[:T] for i, e in self.ple_emb.items()}, self.ple_rows[:T]
        H = h.repeat(1, bb.streams)
        Hn = None   # the streams' norm for the next gated residual, made by the injection before it
        L = len(bb.layers)
        for i, layer in enumerate(bb.layers):
            w = bb._w[i]
            if i in embs:
                H = H + ple(layer.ple, H, embs[i], conv_rows)
            x, H, g = gated_residual(layer.attn_hyper_connection, H, Hn=Hn)
            if bb.layer_types[i] == "linear_attention":
                d = self._gdn_flat(layer.linear_attn, w, x, src, slots, i)
            else:
                m = layer.self_attn
                if i == top and not sparse:   # queries at the reads only
                    q, gate, k, v = last_qkv(m, w, x, reads, cos, sin)
                    Rq, rq = rows_ranges(r, reads, self.attn_cfg)
                    tq = tuple(t.index_select(0, reads) for t in tok)
                    H, g = H.index_select(0, reads), g.index_select(0, reads)
                else:
                    q, gate, k, v = self._qkv(m, w, x)
                    q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
                    Rq, rq, tq = (R_near, r_near, tok) if sparse else (R, r, tok)
                o = attn_kernel.attention(q, k, v, k, v, tq, tok, tok, Rq, m.scaling, 0, self.attn_cfg, qranges=rq)
                if sparse:   # the far queries over the groups their indexer keeps; the last layer then at the reads
                    qsa_far(m.indexer, x, q, k, v, o, cos, sin, qmeta, m.scaling)
                    if i == top:
                        o, gate = o.index_select(0, reads), gate.index_select(0, reads)
                        H, g = H.index_select(0, reads), g.index_select(0, reads)
                d = mm(gate_out(o, gate), w["o"])
            H, Hn = inject(H, d, g, norm=layer.mlp_hyper_connection.hc_norm)
            x, H, g = gated_residual(layer.mlp_hyper_connection, H, Hn=Hn)
            nxt = (bb.layers[i + 1].attn_hyper_connection.hc_norm if i + 1 < L and i + 1 not in embs
                   else lm.hyper_connection_mixer.hc_norm if i + 1 == L and top >= 0 else None)
            if nxt is None:
                H, Hn = inject(H, ffn(w, x), g), None
            else:
                H, Hn = inject(H, ffn(w, x), g, norm=nxt)
        out = (gated_residual(lm.hyper_connection_mixer, H, Hn=Hn) if top >= 0
               else gated_residual(lm.hyper_connection_mixer, H.index_select(0, reads)))
        self.out_flat[: out.shape[0]].copy_(out)

# SPDX-License-Identifier: Apache-2.0
