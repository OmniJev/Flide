"""One request at a time from CUDA graphs (qwen3_5).

A request is a prefix and n branches, read at the last token of each branch.

- n = 1: prefix and branch are one causal sequence. It runs through a *sequence graph*: the tokens sit
  right-aligned in a buffer of the next length on a ladder, and the slots before them are padding.
- n > 1: the prefix runs through the sequence graph of its length, which also leaves every layer's state
  in fixed buffers (Gated DeltaNet recurrent state and convolution window, full-attention keys and values
  in a cache of `kmax` slots, the prefix's keys at slots 0..P-1). Then the branches run, up to 16 at a time,
  through a *branch graph* chosen by (branch count, branch width) on two ladders: right-padded rows that
  start from the prefix state.

Several requests at once go through a *flat graph* (one replay per round): every prefix, then every branch, then
padding to a length on a ladder, in one stream with no padding between them, the layout of the packed eager forward.
Requests with block attention (formats.base.Plan) take flat graphs only: their key ranges run to the end of each
block, as in runtime/pack.py.
Gated DeltaNet layers run over sequence slots whose lengths, chunk lists and initial-state indices are filled before
the replay (kernels/gdn.py), full attention reads per-token key ranges, so a graph of length T takes any round of up
to T tokens, 64 requests and T / 32 + 16 sequences and chunks. It is read at as many positions as it has sequences; for
a family that reads more of them (formats.base.Format.read_rows) a second graph of each length leaves every row, and the
rows read are taken after the replay.

Sessions. A *continuation graph* (one right-padded row of a width on a ladder) takes the tokens after the
cached P, starting from the state in the buffers, and leaves the state after its last real token: padding
tokens get a decay gate of exactly 0 and an update gate of exactly 0, so they leave the recurrent state as it
is; the convolution window is gathered from the last real inputs; keys are appended at slots P..; P moves on.
A *two-segment continuation graph* runs segment A (up to a save point) and segment B (what follows it) in one
pass: Gated DeltaNet layers run A and B as two calls, so the exact state at the save point is copied out between
them, and every other layer runs once over both. A request that resumes from a saved state (or starts from
nothing) restores it into the buffers and runs A to its save point together with B: the rest of its prefix and,
with one branch, the branch itself (its last token is the readout); with several branches, the branch graph
follows from the end of the prefix.

Padding is exact. Left padding enters as zero embeddings; a zero vector stays zero through every layer
(RMSNorm, projections without bias, the convolution, the delta rule and attention all map zero to zero,
and a padding token attends only to itself), so the recurrent state reaches the first real token as it
would with no padding, and real tokens never attend to padding. Right padding comes after the readout.

Everything that depends on the request (lengths, positions, masks, key ranges) is computed inside the
graphs from small device buffers, so one graph serves every request of its shape. A shape that fails to
capture or does not fit falls back to the packed eager forward.
"""
from __future__ import annotations

import bisect
import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ...kernels import attention as attn_kernel, context, gdn, gpu
from ...kernels.fp8 import mm
from ..parallel import capture_mode, capturing
from ... import settings
from ..base import capture_progress, norm_eps
from ...states import BLOCK, MARK_STRIDE, SessionItem, Views
from .ops import add_rms, ffn, final_norm, last_qkv, qk_norm_rope, rms, rows_ranges
from .ops import gate as gate_out
from .session_round import (FLAT_LADDER, SESSION_CTX, SESSION_REQUESTS, SessionRound, chunk_list, session_dims,
                            session_fields)
from .vision import after

log = logging.getLogger("flide.graphs")

SEQUENCE_LADDER = (64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048,
                   2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384)
WIDTH_LADDER = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
BATCH_LADDER = (2, 3, 4, 6, 8, 12, 16)
CONT_LADDER = (64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072,
               3584, 4096)
# two-segment continuation: segment A runs between save points, which sit on multiples of 256, so its widths are the
# continuation rungs that are multiples of 256; padding segment B costs little (60 tokens in 64 or 256 rows: +2%)
TAIL_LADDER = (256, 512, 1024)
FLAT_REQUESTS = 64
SHARE_MEDIA_HEAD = True   # the tower runs once per media in a flat replay; False runs it per sequence
KMAX = 32768
BRANCH_TOKENS = 16384
_OFF = -1.0e4   # gate inputs of continuation padding: softplus and sigmoid of it are exactly 0 in float32


def _causal(q, k, v, scale: float):
    """Causal attention over one sequence from position 0, q [T, H, D], k and v [T, Hkv, D] -> [T, H, D]: PyTorch's
    attention, which needs no key metadata (a round of one sequence has no other request to mask), with the key heads
    read in groups rather than copied per query head. cuDNN's first on Hopper (H200, 256-dim heads: 2.2 times flash
    attention at 3.7k tokens, the same distance from float32), flash attention's first elsewhere."""
    order = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    if gpu.hopper_or_later(q.device):
        order[:2] = order[1::-1]
    heads = lambda x: x.transpose(0, 1)[None]
    with sdpa_kernel(order, set_priority=True):
        o = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True, scale=scale, enable_gqa=True)
    return o[0].transpose(0, 1)


def _rung(ladder, n: int) -> int | None:
    i = bisect.bisect_left(ladder, n)
    return ladder[i] if i < len(ladder) else None


class _Copies:
    """dst.copy_(src) pairs gathered for one go (`run`): the contiguous ones grouped by dtype into one foreach copy each
    (a few multi-tensor kernels instead of a copy per tensor), the rest one by one."""

    def __init__(self):
        self.groups, self.rest = {}, []

    def add(self, d, s_) -> None:
        if d.is_contiguous() and s_.is_contiguous():
            self.many([d], [s_])
        else:
            self.rest.append((d, s_))

    def many(self, ds, ss) -> None:
        """Pairs known contiguous, all of `ds[0]`'s dtype."""
        if ds:
            got = self.groups.setdefault(ds[0].dtype, ([], []))
            got[0].extend(ds)
            got[1].extend(ss)

    def run(self) -> None:
        for ds, ss in self.groups.values():
            torch._foreach_copy_(ds, ss)
        for d, s_ in self.rest:
            d.copy_(s_)


def _blocks(ts: list) -> list[list[int]]:
    """Indices of the tensors `ts` grouped by dtype and shape, the first seen first."""
    got: dict = {}
    for n, t in enumerate(ts):
        got.setdefault((t.dtype, tuple(t.shape)), []).append(n)
    return list(got.values())


def _views(device, specs: list, blocks: list[list[int]]) -> list:
    """Empty tensors of `specs` ((shape, dtype) each) in one device allocation, those of each of `blocks` (one dtype and
    shape, as `_blocks` groups them) the rows of one block, each block 256-byte aligned (a block of rows of another size
    one block a tensor). In the order of `specs`."""
    spans, at = [], 0
    for b in blocks:
        shape, dtype = specs[b[0]]
        row = int(np.prod(shape)) * dtype.itemsize
        for one in ([b] if row % 256 == 0 or len(b) == 1 else [[n] for n in b]):
            spans.append((one, at))
            at += (row * len(one) + 255) // 256 * 256
    mem = torch.empty(at, dtype=torch.uint8, device=device)
    out = [None] * len(specs)
    for one, o in spans:
        shape, dtype = specs[one[0]]
        rows = mem[o: o + int(np.prod(shape)) * dtype.itemsize * len(one)].view(dtype).view(len(one), *shape).unbind(0)
        for n, v in zip(one, rows):
            out[n] = v
    return out


def _carve(device, ts: list, blocks: list[list[int]], copies: _Copies) -> list:
    """Copies of the contiguous tensors `ts` in one device allocation laid out by `_views`; their copies go to
    `copies`. The copies in the order of `ts`."""
    out = _views(device, [(t.shape, t.dtype) for t in ts], blocks)
    for b in blocks:
        copies.many([out[n] for n in b], [ts[n] for n in b])
    return out


def flat_dims(T: int) -> tuple[int, int, int]:
    """Prefix slots, branch slots and chunk-list length of the flat graph of length T."""
    chunks = T // 32 + 16
    return min(FLAT_REQUESTS, chunks), chunks, chunks


def _flat_layout(T: int, sess: bool = False) -> dict:
    """Offsets of the per-round int32 inputs of the flat graph of length T in one staging buffer."""
    P, B, C = flat_dims(T)
    S = P + B
    fields = session_fields(T) if sess else [
        ("ids", T), ("pos", T), ("pos3", 3 * T), ("job", T), ("branch", T), ("ranges", 4 * T), ("src", 3 * T),
        ("cu", S + 1), ("offsets", S + 1), ("h0", S - P), ("chunks", 2 * C), ("reads", S)]
    out, at = {}, 0
    for name, n in fields:
        out[name] = (at, at + n)
        at += n
    out["size"] = at
    return out


class RequestGraphs:
    block_attention = True   # in flat graphs
    prefix_attention = True   # in flat graphs
    read_spots = True        # flat graphs read a request at the positions its fifth field lists
    read_rows = False        # rounds read at more positions than flat graphs have slots run too (`leave_rows`)
    branch_media = True      # flat graphs write media inside branches before the replay (run_flat's `media`)
    shared_starts = True     # a request of a session round may start where another ends a segment (SessionItem.trunk)
    session_media = True     # session rounds take prefixes that hold pictures and clips (SessionItem.media)

    def __init__(self, bb, sequence_ladder=SEQUENCE_LADDER, width_ladder=WIDTH_LADDER, batch_ladder=BATCH_LADDER,
                 kmax: int = KMAX, branch_tokens: int = BRANCH_TOKENS, cont_ladder=CONT_LADDER,
                 tail_ladder=TAIL_LADDER):
        self.bb = bb
        self.lm = bb.lm
        self.seq_ladder = tuple(sequence_ladder)
        self.width_ladder = tuple(width_ladder)
        self.batch_ladder = tuple(batch_ladder)
        self.kmax = kmax
        self.branch_tokens = branch_tokens
        self.cont_ladder = tuple(cont_ladder)
        self.tail_ladder = tuple(tail_ladder)
        # every multiple of the mark stride: a session's save point must be a static boundary of the graph, so the
        # ladder cannot round the request's own length up past it
        self.mark_ladder = tuple(range(MARK_STRIDE, self.cont_ladder[-1] + 1, MARK_STRIDE))
        self.bmax = self.batch_ladder[-1]
        dev, dt = bb.device, bb.dtype
        self.device, self.dtype = dev, dt
        cfg = bb.config
        smax = max(self.seq_ladder[-1], self.branch_tokens, kmax + 1)
        self.ar = torch.arange(smax, device=dev)
        self.ids_seq = torch.zeros(self.seq_ladder[-1], dtype=torch.long, device=dev)
        self.ids_branch = torch.zeros(self.branch_tokens, dtype=torch.long, device=dev)
        self.lens = torch.ones(self.bmax, dtype=torch.long, device=dev)
        self.P = torch.zeros((), dtype=torch.long, device=dev)
        self.pos_start = torch.zeros((), dtype=torch.long, device=dev)   # rotary position of the first branch token
        self.media = bb.vlm is not None
        if self.media:
            # Requests with images or videos enter as embeddings with M-RoPE positions instead of token ids.
            self.emb_seq = torch.zeros(self.seq_ladder[-1], cfg.hidden_size, device=dev, dtype=dt)
            self.pos3_seq = torch.zeros(3, self.seq_ladder[-1], dtype=torch.long, device=dev)
        ncont = self.cont_ladder[-1] + self.tail_ladder[-1]
        self.ids_cont = torch.zeros(ncont, dtype=torch.long, device=dev)
        self.clen = torch.ones((), dtype=torch.long, device=dev)
        self.clen2 = torch.ones((), dtype=torch.long, device=dev)
        self.host_cont = torch.zeros(ncont, dtype=torch.long, pin_memory=True)
        self.host_seq = torch.zeros(self.seq_ladder[-1], dtype=torch.long, pin_memory=True)
        self.host_branch = torch.zeros(self.branch_tokens, dtype=torch.long, pin_memory=True)
        self.host_lens = torch.ones(self.bmax, dtype=torch.long, pin_memory=True)
        # Host-to-device copies from the pinned buffers are asynchronous; the buffers are rewritten only after
        # the last copy that reads them has finished.
        self.staged = torch.cuda.Event()
        self.staged.record()
        odt = torch.float32 if bb.float32_residual else dt   # the final norm's output: float32 with a float32 stream
        self.out = torch.zeros(self.bmax, cfg.hidden_size, device=dev, dtype=odt)
        self.k1_branch = torch.full((kmax,), -1, dtype=torch.int32, device=dev)
        hd = cfg.head_dim
        self.attn_cfg = attn_kernel.config(dev, dt, hd)
        self.K, self.V, self.conv, self.S = {}, {}, {}, {}
        self.conv_mark, self.S_mark = {}, {}    # the state at the end of segment A of a three-segment continuation
        self.conv_mark2, self.S_mark2 = {}, {}  # and at the end of A1, one stride before it
        for i, layer in enumerate(bb.layers):
            if bb.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                kd, vd = m.key_dim, m.value_dim
                W = m.conv1d.weight.shape[-1]
                self.conv[i] = [torch.zeros(1, n, W, device=dev, dtype=dt) for n in (kd, kd, vd)]
                self.S[i] = torch.zeros(1, m.num_v_heads, m.head_k_dim, m.head_v_dim, device=dev, dtype=torch.float32)
                self.conv_mark[i] = [torch.zeros_like(c) for c in self.conv[i]]
                self.S_mark[i] = torch.zeros_like(self.S[i])
                self.conv_mark2[i] = [torch.zeros_like(c) for c in self.conv[i]]
                self.S_mark2[i] = torch.zeros_like(self.S[i])
            else:
                nkv = bb._w[i]["heads"][1]
                # slot kmax takes the writes of padding tokens
                self.K[i] = torch.zeros(kmax + 1, nkv, hd, device=dev, dtype=dt)
                self.V[i] = torch.zeros(kmax + 1, nkv, hd, device=dev, dtype=dt)
        nflat = max(_flat_layout(FLAT_LADDER[-1])["size"], _flat_layout(FLAT_LADDER[-1], True)["size"])
        self.flat_in = torch.zeros(nflat, dtype=torch.int32, device=dev)
        self.host_flat = torch.zeros(nflat, dtype=torch.int32, pin_memory=True)
        P, B, _ = flat_dims(FLAT_LADDER[-1])
        self.out_flat = torch.zeros(P + B, cfg.hidden_size, device=dev, dtype=odt)
        self.flat_max = FLAT_LADDER[-1]
        self.out_whole = None   # final-norm hidden states of the whole stream ("flatw" and "flatr" graphs)
        # token embeddings of the round (vision features in place for requests with media), filled before each replay
        self.emb_flat = torch.zeros(FLAT_LADDER[-1], cfg.hidden_size, device=dev, dtype=dt)
        self.sess = None   # session flat buffers, made with the first session graph
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self.failed: set[tuple] = set()
        self.kinds = {}   # the two of them with LoRA products and without, where a server switches them (`adapted`)
        self.products = False   # whether those of now run the products
        self.ran = set()   # the lengths and the kinds of flat graph whose body ran before a capture (`_run_first`)

    # ---- what fits ----------------------------------------------------------------------------

    def leave_rows(self) -> None:
        """From here on a round read at more positions than the flat graphs have slots runs too, in a graph that leaves
        every row of its stream (a family that says `read_rows`, formats.base.Format)."""
        self.read_rows = True

    def fits(self, prefix_len: int, suffix_lens: list[int]) -> bool:
        if len(suffix_lens) == 1:
            return _rung(self.seq_ladder, prefix_len + suffix_lens[0]) is not None
        return prefix_len <= self.kmax and all(self._branch_shape(1, s) is not None for s in suffix_lens)

    def _branch_shape(self, n: int, width: int):
        w = _rung(self.width_ladder, width)
        b = _rung(self.batch_ladder, max(n, 2))
        if w is None or b is None or b * w > self.branch_tokens:
            return None
        return b, w

    def shapes(self) -> list[tuple]:
        out = [("seq", L) for L in self.seq_ladder]
        if self.media:
            out += [("mseq", L) for L in self.seq_ladder]
        out += [("branch", b, w) for w in self.width_ladder for b in self.batch_ladder if b * w <= self.branch_tokens]
        out += [("cont", w) for w in self.cont_ladder]
        return out

    def flat_shapes(self) -> list[tuple]:
        return [("flat", T) for T in FLAT_LADDER]

    # ---- forward bodies (captured) ------------------------------------------------------------

    def _sequence(self, L: int, media: bool = False):
        """Sequence graph body: tokens right-aligned in the last L slots of `ids_seq` (or, with media, their
        embeddings in `emb_seq` and M-RoPE positions in `pos3_seq`), `P` real tokens. Leaves the final-norm
        hidden state of the last token in `out[0]`; at L <= kmax also every layer's state for branches."""
        bb, lm = self.bb, self.lm
        N = self.ids_seq.shape[0]
        ar = self.ar[:L]
        pad = L - self.P
        valid = ar >= pad
        pos = torch.where(valid, ar - pad, 0)
        if media:
            h = self.emb_seq[N - L:] * valid[:, None].to(self.dtype)
            rope = torch.where(valid[None], self.pos3_seq[:, N - L:], 0).view(3, 1, L)
        else:
            h = lm.embed_tokens(self.ids_seq[N - L:]) * valid[:, None].to(self.dtype)
            rope = pos.view(1, 1, L).expand(3, 1, L)
        cos, sin = lm.rotary_emb(h[None], rope)
        cos, sin = cos[0], sin[0]
        tok = (torch.where(valid, 0, -1 - ar).int(), torch.where(valid, -1, -2).int(), pos.int())
        zero = torch.zeros_like(ar)
        R = attn_kernel.block_ranges(zero, zero, torch.where(valid, pad, ar), ar + 1, self.attn_cfg["BLOCK_M"],
                                     self.attn_cfg["BLOCK_N"], exact=True)
        keep = L <= self.kmax
        self._valid = valid
        last = self._last_layer()
        h = bb.stream(h)
        n0 = bb.layers[0].input_layernorm
        x = rms(h, n0.weight, norm_eps(n0), bb.xdtype)
        for i, layer in enumerate(bb.layers):
            w = bb._w[i]
            if bb.layer_types[i] == "linear_attention":
                d = self._gdn(layer.linear_attn, w, x, i, None, keep)
            elif i == last:
                rows = ar[L - 1:]
                qr = torch.stack([zero, zero, torch.where(valid, pad, ar), ar + 1])
                d = self._attn_seq(layer.self_attn, w, x, cos, sin, tok, R, i, L, keep, rows, qr)
                h = h.index_select(0, rows)
            else:
                d = self._attn_seq(layer.self_attn, w, x, cos, sin, tok, R, i, L, keep)
            h, x = self._mlp(i, layer, w, h, d)
        self.out[:1].copy_(final_norm(lm.norm, h[-1:]))

    def _branches(self, B: int, Wd: int):
        """Branch graph body: B rows of width Wd in `ids_branch`, real lengths in `lens`, after a prefix of
        `P` tokens whose state the last sequence graph left in the buffers."""
        bb, lm = self.bb, self.lm
        T = B * Wd
        ids = self.ids_branch[:T]
        ar = self.ar[:T]
        rows = ar // Wd
        offs = ar - rows * Wd
        real = offs < self.lens[:B][rows]
        pos = self.P + offs
        h = lm.embed_tokens(ids)
        rope = self.pos_start + offs
        cos, sin = lm.rotary_emb(h[None], rope.view(1, 1, T).expand(3, 1, T))
        cos, sin = cos[0], sin[0]
        tok = (torch.where(real, 0, -(2 ** 20) - ar).int(), torch.where(real, rows, -2).int(),
               torch.where(real, pos, 0).int())
        ak = self.ar[: self.kmax]
        k1 = (torch.where(ak < self.P, 0, -1 - ak).int(), self.k1_branch, ak.int())
        R = attn_kernel.block_ranges(torch.zeros_like(ar), torch.where(real, self.P, 0),
                                     torch.where(real, rows * Wd, ar), ar + 1, self.attn_cfg["BLOCK_M"],
                                     self.attn_cfg["BLOCK_N"], exact=True)
        last = self.ar[:B] * Wd + self.lens[:B] - 1
        top = self._last_layer()
        h = bb.stream(h)
        n0 = bb.layers[0].input_layernorm
        x = rms(h, n0.weight, norm_eps(n0), bb.xdtype)
        for i, layer in enumerate(bb.layers):
            w = bb._w[i]
            if bb.layer_types[i] == "linear_attention":
                d = self._gdn(layer.linear_attn, w, x, i, B, False)
            elif i == top:
                qr = torch.stack([torch.zeros_like(ar), torch.where(real, self.P, 0), torch.where(real, rows * Wd, ar),
                                  ar + 1])
                d = self._attn_branch(layer.self_attn, w, x, cos, sin, tok, k1, R, i, last, qr)
                h = h.index_select(0, last)
            else:
                d = self._attn_branch(layer.self_attn, w, x, cos, sin, tok, k1, R, i)
            h, x = self._mlp(i, layer, w, h, d)
        self.out[:B].copy_(final_norm(lm.norm, h if top >= 0 else h[last]))

    def _flat_inputs(self, T: int, sess: bool = False) -> dict:
        lay = _flat_layout(T, sess)
        return {k: self.flat_in[v[0]: v[1]] for k, v in lay.items() if k != "size"}

    def _session_buffers(self) -> dict:
        """Per layer, what session flat graphs read and leave besides the stream: saved states of the resumed requests
        (a last row of zeros for the others), their saved convolution windows (rows 1, 2, 3 back from the resume point;
        a last row of zeros), the states and convolution inputs at the save points, and a context buffer holding every
        request's prefix keys and values (saved ones first)."""
        if self.sess is None:
            bb, dev, dt, R = self.bb, self.device, self.dtype, SESSION_REQUESTS
            sb = {"S": {}, "conv": {}, "snapS": {}, "snapconv": {}, "snapconvT": {}, "snapS2": {}, "snapconv2": {},
                  "snapconvT2": {}, "convT": {}, "K": {}, "V": {}}
            for i, layer in enumerate(bb.layers):
                if bb.layer_types[i] == "linear_attention":
                    m = layer.linear_attn
                    cd = 2 * m.key_dim + m.value_dim
                    sb["S"][i] = torch.zeros(R + 1, m.num_v_heads, m.head_k_dim, m.head_v_dim, device=dev,
                                             dtype=torch.float32)
                    sb["conv"][i] = torch.zeros(3 * R + 1, cd, device=dev, dtype=dt)
                    sb["snapS"][i] = torch.zeros(R, *sb["S"][i].shape[1:], device=dev, dtype=torch.float32)
                    sb["snapconv"][i] = torch.zeros(4 * R, cd, device=dev, dtype=dt)
                    # the save points' windows and the resumed ones in the Entry layout ([cd, 4], oldest input first),
                    # so a round's saves and restores are contiguous copies grouped by dtype
                    sb["snapconvT"][i] = torch.zeros(R, cd, 4, device=dev, dtype=dt)
                    sb["snapS2"][i] = torch.zeros(R, *sb["S"][i].shape[1:], device=dev, dtype=torch.float32)
                    sb["snapconv2"][i] = torch.zeros(4 * R, cd, device=dev, dtype=dt)
                    sb["snapconvT2"][i] = torch.zeros(R, cd, 4, device=dev, dtype=dt)
                    sb["convT"][i] = torch.zeros(R, cd, 4, device=dev, dtype=dt)
                else:
                    shape = (SESSION_CTX, bb._w[i]["heads"][1], bb.config.head_dim)
                    sb["K"][i] = torch.zeros(shape, device=dev, dtype=dt)
                    sb["V"][i] = torch.zeros(shape, device=dev, dtype=dt)
            self.sess = sb
        return self.sess

    def _flat(self, T: int, sess: bool = False, whole: bool = False, rows: bool = False):
        """Flat graph body: the round staged by `_stage_flat` (prefixes, branches, padding in one stream of T tokens).
        Leaves the final-norm hidden state at every read in `out_flat`, or with `rows`, or `whole` (a round of one
        causal request), at every token of the stream in `out_whole`. Session flat graphs (`sess`, session_round.py) run
        prefixes in three levels, read prefix keys from the context buffer and leave the states at the save points."""
        bb, lm = self.bb, self.lm
        P, B, C = (session_dims if sess else flat_dims)(T)
        f = self._flat_inputs(T, sess)
        h = self.emb_flat[:T]
        cos, sin = lm.rotary_emb(h[None], f["pos3"].view(3, 1, T))
        cos, sin = cos[0], sin[0]
        tok = (f["job"], f["branch"], f["pos"])
        r = f["ranges"].view(4, T)
        # tiles never span two requests: a round's prefixes, branches (grouped by request) and padding are at most
        # 2P + 1 runs of one group (session rounds: 3 * SESSION_REQUESTS + 1 <= 2P + 1); with tiles of one branch each,
        # at most P + B + 1
        R = None if whole else attn_kernel.block_ranges(r[0], r[1], r[2], r[3], self.attn_cfg["BLOCK_M"],
                                                        self.attn_cfg["BLOCK_N"], exact=True,
                                                        groups=P + B + 1 if settings.batch_invariant else 2 * P + 1)
        src = f["src"].view(3, T)
        slots = (f["cu"], f["chunks"].view(C, 2), (P // 3, P // 3, P // 3) if sess else (P,), f["h0"])
        if sess:
            sb = self._session_buffers()
            ctx_idx = f["ctx"].long()
            for i in sb["convT"]:   # resumed windows: rows 1, 2, 3 back from the resume point, from the staged Entry layout
                sb["conv"][i][: 3 * SESSION_REQUESTS].view(SESSION_REQUESTS, 3, -1).copy_(
                    sb["convT"][i][:, :, 1:].flip(2).transpose(1, 2))
        reads = f["reads"]
        top = -1 if whole or rows else self._last_layer()
        h = bb.stream(h)
        n0 = bb.layers[0].input_layernorm
        x = rms(h, n0.weight, norm_eps(n0), bb.xdtype)
        order, start = bb.layer_order(len(bb.layers)), None
        for p, (i, first, end) in enumerate(order):
            layer = bb.layers[i]
            if first:
                start = h
            w = bb._w[i]
            if bb.layer_types[i] == "linear_attention":
                # a whole round is one sequence: its outputs after the recurrence, over every chunk at once (split)
                d = self._gdn_flat(layer.linear_attn, w, x, src, slots, i, f if sess else None, split=whole)
            else:
                m = layer.self_attn
                if i == top:   # queries at the reads only
                    q, gate, k, v = last_qkv(m, w, x, reads, cos, sin)
                    Rq, rq = rows_ranges(r, reads, self.attn_cfg)
                    tq = tuple(t.index_select(0, reads) for t in tok)
                else:
                    q, gate, k, v = self._qkv(m, w, x)
                    q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
                    Rq, rq, tq = R, r, tok
                if sess:   # prefix keys into the context buffer, after the saved ones; branches read both
                    Kc, Vc = sb["K"][i], sb["V"][i]
                    Kc.index_copy_(0, ctx_idx, k)
                    Vc.index_copy_(0, ctx_idx, v)
                    context.copy_rows(Kc, Vc, f["copies"].view(3, -1))   # the starts requests of the round share
                    o = attn_kernel.attention(q, Kc, Vc, k, v, tq, tok, tok, Rq, m.scaling, 0, self.attn_cfg,
                                              qranges=rq)
                elif whole:
                    o = _causal(q, k, v, m.scaling)
                else:
                    o = attn_kernel.attention(q, k, v, k, v, tq, tok, tok, Rq, m.scaling, 0, self.attn_cfg, qranges=rq)
                d = mm(gate_out(o, gate), w["o"])
                if i == top:
                    h = h.index_select(0, reads)
            h, x = self._mlp(i, layer, w, h, d, (order[p + 1][0] if p + 1 < len(order) else None, start if end else None))
        if whole or rows:
            self.out_whole[:T].copy_(final_norm(lm.norm, h))
        else:
            self.out_flat[: reads.shape[0]].copy_(final_norm(lm.norm, h if top >= 0 else h[reads]))

    def _gdn_flat(self, m, w, x, src, slots, i: int = -1, sess=None, split: bool = False):
        T = x.shape[0]
        kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
        cd = 2 * kd + vd
        p = mm(x, w["in"])
        z = p[:, cd: cd + vd]
        a, beta = gdn.gates(p, nv)
        sb = self.sess if sess is not None else None
        q, k, v = gdn.conv(p, w["conv"], src, kd, vd, saved=None if sb is None else sb["conv"][i],
                           l2norm_heads=m.head_k_dim)
        cu, chunks, levels, h0 = slots
        o, ht = gdn.flat(q.view(1, T, m.num_k_heads, m.head_k_dim), k.view(1, T, m.num_k_heads, m.head_k_dim),
                         v.view(1, T, nv, m.head_v_dim), a, beta, m.A_log, m.dt_bias, cu, chunks, levels, h0,
                         resume=None if sb is None else sb["S"][i],
                         resume_idx=None if sb is None else sess["resume"], split=split)
        if sb is not None:   # the state and the last four convolution inputs at both save points
            for key, conv_key, convt_key, state_key in (("snap", "snapconv", "snapconvT", "snapS"),
                                                         ("snap2", "snapconv2", "snapconvT2", "snapS2")):
                sb[state_key][i].copy_(ht.index_select(0, sess[key]))
                idx = sess[conv_key]   # rows of p (< T) or of the resumed windows (T + row)
                rows = torch.where((idx < T)[:, None], p[:, :cd].index_select(0, idx.clamp(max=T - 1)),
                                   sb["conv"][i].index_select(0, (idx - T).clamp(min=0)))
                sb[conv_key][i].copy_(rows)
                sb[convt_key][i].copy_(rows.view(SESSION_REQUESTS, 4, cd).flip(1).transpose(1, 2))
        y = self.bb._gdn_out(o.reshape(T, nv, m.head_v_dim), z, m)
        return mm(y, w["out"])

    def _continue(self, W: int, Wb: int = 0, W1: int | None = None):
        """Continuation graph body. Segment A: `clen` real tokens at the start of `ids_cont[:W]`, after the `P` cached
        ones. With Wb, segment B: `clen2` real tokens at the start of `ids_cont[W:W + Wb]`, next in the sequence after
        A's real tokens; the recurrent state and convolution window at the end of A go to `S_mark` / `conv_mark`.
        Updates every layer's state, appends keys and values at slots P.., advances P, and leaves the final-norm
        hidden state of the last real token in `out[0]`."""
        bb, lm = self.bb, self.lm
        T = W + Wb
        ids = self.ids_cont[:T]
        ar = self.ar[:T]
        if Wb:
            in_b = ar >= W
            real = torch.where(in_b, ar - W < self.clen2, ar < self.clen)
            pos = self.P + torch.where(in_b, self.clen + ar - W, ar)
            last = W + self.clen2 - 1
        else:
            real = ar < self.clen
            pos = self.P + ar
            last = self.clen - 1
        h = lm.embed_tokens(ids)
        cos, sin = lm.rotary_emb(h[None], pos.view(1, 1, T).expand(3, 1, T))
        cos, sin = cos[0], sin[0]
        tok = (torch.where(real, 0, -(2 ** 20) - ar).int(), torch.where(real, 0, -2).int(), torch.where(real, pos, 0).int())
        ak = self.ar[: self.kmax]
        k1 = (torch.where(ak < self.P, 0, -1 - ak).int(), self.k1_branch, ak.int())
        zero = torch.zeros_like(ar)
        # B's queries also span A's padding keys; those carry their own job ids, so the kernel masks them (the
        # ranges are exact with one segment only)
        R = attn_kernel.block_ranges(zero, torch.where(real, self.P, 0), zero, torch.where(real, ar + 1, 0),
                                     self.attn_cfg["BLOCK_M"], self.attn_cfg["BLOCK_N"], exact=not Wb)
        dst = torch.where(real, pos, self.kmax)
        top = self._last_layer()
        h = bb.stream(h)
        n0 = bb.layers[0].input_layernorm
        x = rms(h, n0.weight, norm_eps(n0), bb.xdtype)
        for i, layer in enumerate(bb.layers):
            w = bb._w[i]
            if bb.layer_types[i] == "linear_attention":
                d = self._gdn_continue(layer.linear_attn, w, x, i, real, W, Wb, W1)
            else:
                m = layer.self_attn
                if i == top:   # the query of the last real token only
                    rows = last.view(1)
                    q, gate, k, v = last_qkv(m, w, x, rows, cos, sin)
                    qr = torch.stack([zero, torch.where(real, self.P, 0), zero, torch.where(real, ar + 1, 0)])
                    Rq, rq = rows_ranges(qr, rows, self.attn_cfg, exact=not Wb)
                    tq = tuple(t.index_select(0, rows) for t in tok)
                else:
                    q, gate, k, v = self._qkv(m, w, x)
                    q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
                    Rq, rq, tq = R, None, tok
                o = attn_kernel.attention(q, self.K[i][: self.kmax], self.V[i][: self.kmax], k, v, tq, k1, tok, Rq,
                                          m.scaling, 0, self.attn_cfg, qranges=rq)
                self.K[i].index_copy_(0, dst, k)
                self.V[i].index_copy_(0, dst, v)
                d = mm(gate_out(o, gate), w["o"])
                if i == top:
                    h = h.index_select(0, last.view(1))
            h, x = self._mlp(i, layer, w, h, d)
        self.out[:1].copy_(final_norm(lm.norm, h if top >= 0 else h.index_select(0, last.view(1))))
        self.P.add_(self.clen + self.clen2 if Wb else self.clen)
        self.pos_start.copy_(self.P)

    def _gdn_continue(self, m, w, x, i, real, W: int, Wb: int = 0, W1: int | None = None):
        """Gated DeltaNet over one, two or three right-padded segments from the state in the buffers, each a level of
        kernels/gdn.py's stream that starts from the one before. Padding rows get gate inputs whose decay and update
        are exactly 0, so the recurrent state after a segment is the state after its last real token; a token's
        convolution reads the real inputs before it, the window in the buffers before the first. With two or three
        segments the states at the save points are copied to the save-point buffers."""
        T = x.shape[0]
        cd = 2 * m.key_dim + m.value_dim
        if W1:
            segs = [(0, W1, self.clen - MARK_STRIDE), (W1, W, MARK_STRIDE)] + ([(W, T, self.clen2)] if Wb else [])
        else:
            segs = [(0, W, self.clen)] + ([(W, T, self.clen2)] if Wb else [])
        G = len(segs)
        # the real inputs as one sequence after the window: its four rows (T + r), then each segment's real tokens
        ends, pieces, before = [], [], 0
        for lo, hi, n in segs:
            pieces.append(4 + before + self.ar[: hi - lo])
            before = before + n
            ends.append(4 + before)
        vpos = torch.cat(pieces)
        vrow = torch.full((T + 5,), T + 4, dtype=torch.long, device=x.device)
        vrow[:4] = T + self.ar[:4]
        vrow.index_copy_(0, torch.where(real, vpos, T + 4), self.ar[:T])
        src = torch.where(real, vrow[vpos - self.ar[1:4, None]], -1).int()
        saved = torch.cat([c[0] for c in self.conv[i]]).T.contiguous()
        cu = torch.zeros(G + 2, dtype=torch.int32, device=x.device)
        for g, (_, hi, _) in enumerate(segs):
            cu[g + 1:] = hi
        chunks = self._chunk_list([hi - lo for lo, hi, _ in segs])
        p, o, ht, z = self._gdn_stream(m, w, x, src, saved, cu, chunks, (1,) * G, self.ar[:G].int(), self.S[i],
                                       torch.zeros(1, dtype=torch.int32, device=x.device), real)

        def window(g):   # the last four inputs up to the end of segment g, the latest last ([cd, 4])
            idx = vrow[ends[g] - 4 + self.ar[:4]]
            rows = torch.where((idx >= T)[:, None], saved.index_select(0, (idx - T).clamp(min=0, max=3)),
                               p[:, :cd].index_select(0, idx.clamp(max=T - 1)))
            return rows.T

        def keep(S, conv, g):
            S.copy_(ht[g: g + 1])
            win, at = window(g), 0
            for c in conv:
                c[0].copy_(win[at: at + c.shape[1]])
                at += c.shape[1]

        if Wb and W1:   # the end of A1: the earlier save point
            keep(self.S_mark2[i], self.conv_mark2[i], 0)
        if Wb:          # the end of A: the last save point
            keep(self.S_mark[i], self.conv_mark[i], 1 if W1 else 0)
        keep(self.S[i], self.conv[i], G - 1)
        y = self.bb._gdn_out(o.reshape(T, m.num_v_heads, m.head_v_dim), z, m)
        return mm(y, w["out"])

    def _mlp(self, i, layer, w, h, d, step=None):
        """`step` (next layer or None, the stream a midloop pass ending here started from): layers run in the
        backbone's layer_order (flat graphs); without it, layer i + 1 follows."""
        bb = self.bb
        n2 = layer.post_attention_layernorm
        h, x = add_rms(h, d, n2.weight, norm_eps(n2), bb.xdtype)
        d = ffn(w, x)
        if step is not None:
            return bb.next_input(h, d, *step)
        if i + 1 < len(bb.layers):
            n1 = bb.layers[i + 1].input_layernorm
            return add_rms(h, d, n1.weight, norm_eps(n1), bb.xdtype)
        return h + d, None

    def _gdn(self, m, w, x, i, B, keep):
        """Gated DeltaNet over one sequence (B None: from zero state, final state and convolution window kept when
        `keep`) or over B right-padded rows of equal width, each from the kept state and window."""
        T = x.shape[0]
        rows = 1 if B is None else B
        width = T // rows
        ar = self.ar[:T]
        off = ar - (ar // width) * width
        back = self.ar[1:4, None]
        # predecessors 1, 2, 3 back: in the row, else (rows) the kept window, rows T + 0..3 with the latest last
        src = torch.where(off >= back, ar - back, -1 if B is None else T + 4 - back + off).int()
        saved = None if B is None else torch.cat([c[0] for c in self.conv[i]]).T.contiguous()
        cu = (self.ar[: rows + 2].clamp(max=rows) * width).int()   # the rows, then an empty slot
        chunks = self._chunk_list([width] * rows)
        zeros = torch.zeros(rows, dtype=torch.int32, device=x.device)
        p, o, ht, z = self._gdn_stream(m, w, x, src, saved, cu, chunks, (rows,), zeros[:1],
                                       None if B is None else self.S[i], None if B is None else zeros)
        if keep:
            self.S[i].copy_(ht[:1])
            win, at = p[T - 4:, : 2 * m.key_dim + m.value_dim].T, 0
            for conv in self.conv[i]:
                conv[0].copy_(win[at: at + conv.shape[1]])
                at += conv.shape[1]
        y = self.bb._gdn_out(o.reshape(T, m.num_v_heads, m.head_v_dim), z, m)
        return mm(y, w["out"])

    def _chunk_list(self, widths) -> torch.Tensor:
        """kernels/gdn.py's chunk list (slot, chunk) [n, 2] of slots of these widths, built on the device."""
        out = []
        for g, n in enumerate(widths):
            c = self.ar[: -(-n // BLOCK)]
            out.append(torch.stack([torch.full_like(c, g), c], 1))
        return torch.cat(out).int()

    def _gdn_stream(self, m, w, x, src, saved, cu, chunks, levels, h0, resume, resume_idx, real=None):
        """The input projection, convolution and recurrence of a Gated DeltaNet layer over the slots `cu` of a graph's
        stream (kernels/gdn.py, split: outputs of all chunks in parallel after the recurrences, as a few long slots
        want); rows outside `real` (when given) neither decay nor update the state. -> (projection, outputs, final
        states of the level slots, gate z)."""
        T = x.shape[0]
        kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
        cd = 2 * kd + vd
        p = mm(x, w["in"])
        z = p[:, cd: cd + vd]
        a, beta = gdn.gates(p, nv)
        if real is not None:
            a = torch.where(real[None, :, None], a, _OFF)
            beta = torch.where(real[None, :, None], beta, 0.0)
        q, k, v = gdn.conv(p, w["conv"], src, kd, vd, saved=saved, l2norm_heads=m.head_k_dim)
        o, ht = gdn.flat(q.view(1, T, m.num_k_heads, m.head_k_dim), k.view(1, T, m.num_k_heads, m.head_k_dim),
                         v.view(1, T, nv, m.head_v_dim), a, beta, m.A_log, m.dt_bias, cu, chunks, levels, h0,
                         resume=resume, resume_idx=resume_idx, split=True)
        return p, o, ht, z

    def _qkv(self, m, w, x):
        T = x.shape[0]
        hd = m.head_dim
        nh, nkv = w["heads"]
        p = mm(x, w["qkv"])
        qg = p[:, : nh * 2 * hd].view(T, nh, 2 * hd)
        k = p[:, nh * 2 * hd: nh * 2 * hd + nkv * hd].view(T, nkv, hd)
        v = p[:, nh * 2 * hd + nkv * hd:].view(T, nkv, hd)
        return qg[..., :hd], qg[..., hd:], k, v

    def _last_layer(self) -> int:
        """Index of the last layer when it runs at the read rows only (once, after any midloop), else -1."""
        bb = self.bb
        i = len(bb.layers) - 1
        return i if bb.layer_types[i] != "linear_attention" and not bb.layer_order(i + 1)[-1][2] else -1

    def _rows_qkv(self, m, w, x, cos, sin, tok, R, rows, qr):
        """q, gate, k, v and the query side of the kernel call (metadata, tiles, exact ranges): every row, or
        queries at `rows` only from their key ranges qr [4, T]."""
        if rows is None:
            q, gate, k, v = self._qkv(m, w, x)
            q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
            return q, gate, k, v, tok, R, None
        q, gate, k, v = last_qkv(m, w, x, rows, cos, sin)
        Rq, rq = rows_ranges(qr, rows, self.attn_cfg)
        return q, gate, k, v, tuple(t.index_select(0, rows) for t in tok), Rq, rq

    def _attn_seq(self, m, w, x, cos, sin, tok, R, i, L, keep, rows=None, qr=None):
        q, gate, k, v, tq, Rq, rq = self._rows_qkv(m, w, x, cos, sin, tok, R, rows, qr)
        if keep:
            dst = torch.where(self._valid, self.ar[:L] - (L - self.P), self.kmax)
            self.K[i].index_copy_(0, dst, k)
            self.V[i].index_copy_(0, dst, v)
        o = attn_kernel.attention(q, k, v, k, v, tq, tok, tok, Rq, m.scaling, 0, self.attn_cfg, qranges=rq)
        return mm(gate_out(o, gate), w["o"])

    def _attn_branch(self, m, w, x, cos, sin, tok, k1, R, i, rows=None, qr=None):
        q, gate, k, v, tq, Rq, rq = self._rows_qkv(m, w, x, cos, sin, tok, R, rows, qr)
        o = attn_kernel.attention(q, self.K[i][: self.kmax], self.V[i][: self.kmax], k, v, tq, k1, tok, Rq, m.scaling,
                                  0, self.attn_cfg, qranges=rq)
        return mm(gate_out(o, gate), w["o"])

    # ---- capture and replay -------------------------------------------------------------------

    def adapted(self, on: bool) -> None:
        """From here on, capture and replay the graphs that run a LoRA's products, or those that do not (lora.Slots)."""
        self.graphs, self.failed = self.kinds.setdefault(on, ({}, set()))
        self.products = on

    def _run_first(self, shape, body) -> None:
        """Run a shape's body before its capture: that compiles what is not compiled yet and allocates the libraries'
        scratch memory. Graphs of one length run the same kernels whether they leave every row and run a LoRA's
        products or not, so one of the kinds runs per length, and each kind once."""
        if shape[0] in ("flat", "flatr"):
            new = {shape[1], (shape[0], self.products)} - self.ran
            if not new:
                return
            self.ran |= new
        body()

    def _body(self, shape):
        if shape[0] == "branch":
            return lambda: self._branches(*shape[1:])
        if shape[0] == "cont":
            return lambda: self._continue(shape[1])
        if shape[0] == "cont2":
            return lambda: self._continue(shape[1], shape[2])
        if shape[0] == "cont3":
            return lambda: self._continue(shape[1], shape[2], shape[1] - MARK_STRIDE)
        if shape[0] == "flat":
            return lambda: self._flat(shape[1])
        if shape[0] in ("flatw", "flatr"):
            if self.out_whole is None:
                n = FLAT_LADDER[-1]
                self.out_whole = torch.zeros(n, self.out_flat.shape[1], device=self.device, dtype=self.out_flat.dtype)
                self.rows_at = torch.zeros(n, dtype=torch.int32, device=self.device)   # a round's reads, of any number
                self.host_rows = torch.zeros(n, dtype=torch.int32, pin_memory=True)
            return lambda: self._flat(shape[1], whole=shape[0] == "flatw", rows=shape[0] == "flatr")
        if shape[0] == "sflat":
            return lambda: self._flat(shape[1], sess=True)
        return lambda: self._sequence(shape[1], media=shape[0] == "mseq")

    def _have(self, shape, lazy: bool) -> bool:
        return self.capture(shape) if lazy else shape in self.graphs

    @torch.inference_mode()
    def capture(self, shape) -> bool:
        if shape in self.graphs:
            return True
        if shape in self.failed:
            return False
        body = self._body(shape)
        try:
            self.P.fill_(64 if shape[0] in ("branch", "cont", "cont2", "cont3") else shape[1])
            self.pos_start.fill_(64)
            self.lens.fill_(1)
            self.clen.fill_(shape[1] if shape[0] == "cont3" else 1)   # A1 = clen - one stride must stay positive
            self.clen2.fill_(1)
            if shape[0] in ("flat", "flatw", "flatr", "flats"):   # a valid round: one sequence of every token
                self._stage_flat([(list(range(shape[1])), [])], shape[1])
                torch.cuda.synchronize()
            if shape[0] == "sflat":
                self._stage_sflat(SessionRound([SessionItem(list(range(shape[1])), [])]), shape[1])
                torch.cuda.synchronize()
            self._run_first(shape, body)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with capturing(g, self.pool, capture_mode()):
                body()
            torch.cuda.synchronize()
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            log.warning("CUDA graph %s not captured (%s: %s); that shape runs eagerly", shape, type(exc).__name__,
                        str(exc)[:200])
            self.failed.add(shape)
            torch.cuda.empty_cache()
            return False
        self.graphs[shape] = g
        return True

    def capture_all(self, log_fn=None, max_tokens: int | None = None) -> None:
        """Capture every shape up to `max_tokens` (all when None), largest first so the shared pool is sized
        once. Shapes left out are captured on first use."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return
        t0 = time.perf_counter()
        size = lambda s: s[1] * s[2] if s[0] == "branch" else s[1]
        shapes = sorted((s for s in self.shapes() if max_tokens is None or size(s) <= max_tokens), key=lambda s: -size(s))
        for i, s in enumerate(shapes, 1):
            self.capture(s)
            capture_progress(i, len(shapes), t0, "CUDA graphs", log_fn or log.info)
        msg = f"captured {len(self.graphs)} CUDA graphs in {time.perf_counter() - t0:.1f}s"
        (log_fn or log.info)(msg)

    def _capture_each(self, shapes: list[tuple], what: str, log_fn) -> None:
        """Capture these shapes, the longest first."""
        t0 = time.perf_counter()
        for i, s in enumerate(sorted(shapes, key=lambda s: -s[1]), 1):
            self.capture(s)
            capture_progress(i, len(shapes), t0, what, log_fn or log.info)
        (log_fn or log.info)(f"captured {len(shapes)} {what} in {time.perf_counter() - t0:.1f}s")

    def capture_flat(self, log_fn=None, max_tokens: int | None = None) -> None:
        """Capture the flat graphs up to `max_tokens` (all when None)."""
        self._capture_each([s for s in self.flat_shapes() if max_tokens is None or s[1] <= max_tokens], "flat graphs", log_fn)

    def capture_rows(self, log_fn=None, max_tokens: int | None = None) -> None:
        """Capture the flat graphs that leave every row (`leave_rows`), up to `max_tokens` (all when None)."""
        self._capture_each([("flatr", T) for T in FLAT_LADDER if max_tokens is None or T <= max_tokens],
                           "flat graphs that leave every row", log_fn)

    def capture_whole(self, log_fn=None, max_tokens: int | None = None) -> None:
        """Capture the whole-stream flat graphs (a request read at every position or past the flat graphs' read
        slots) that requests of up to `max_tokens` tokens run in (all when None)."""
        top = None if max_tokens is None else self.flat_rung(1, max_tokens, 0, -(-max_tokens // BLOCK))
        self._capture_each([("flatw", T) for T in FLAT_LADDER if top is None or T <= top], "whole-stream graphs", log_fn)

    def capture_sessions(self, log_fn=None) -> None:
        """Capture the two-segment continuation graphs that sessions use (only when the session cache is on)."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return
        t0 = time.perf_counter()
        shapes = [("cont3", a, b) for a in self.mark_ladder for b in self.tail_ladder]
        for s in sorted(shapes, key=lambda s: -(s[1] + s[2])):
            self.capture(s)
        (log_fn or log.info)(f"captured {len(shapes)} session graphs in {time.perf_counter() - t0:.1f}s")

    @torch.inference_mode()
    def run(self, prefix: list[int], suffixes: list[list[int]], lazy: bool = True):
        """Final-norm hidden states [n_branches, hidden] at the last token of every branch, or None when a
        shape is not available (the caller runs the request eagerly). `lazy=False` takes only graphs captured
        already: a capture in the middle of serving compiles and runs the shape first and stalls every request
        behind it.

        Every graph the request needs is captured before any of its data is staged: capturing runs the
        graph body on the shared buffers and would overwrite the request's lengths and the prefix state."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return None
        n = len(suffixes)
        if n == 1:
            seq = prefix + suffixes[0]
            L = _rung(self.seq_ladder, len(seq))
            if L is None or not self._have(("seq", L), lazy):
                return None
            self._stage_sequence(seq, L)
            self.graphs[("seq", L)].replay()
            return self.out[:1].clone()
        L = _rung(self.seq_ladder, len(prefix))
        if L is None or L > self.kmax:
            return None
        chunks = [suffixes[i: i + self.bmax] for i in range(0, n, self.bmax)]
        shapes = [self._branch_shape(len(c), max(len(s) for s in c)) for c in chunks]
        if any(sh is None for sh in shapes):
            return None
        if not all(self._have(s, lazy) for s in [("seq", L)] + [("branch", B, Wd) for B, Wd in shapes]):
            return None
        self._stage_sequence(prefix, L)
        self.graphs[("seq", L)].replay()
        return self._run_branches(chunks, shapes)

    def _stage_sequence(self, seq: list[int], L: int) -> None:
        self.staged.synchronize()
        N = self.host_seq.shape[0]
        self.host_seq[N - len(seq):] = torch.tensor(seq, dtype=torch.long)
        self.ids_seq[N - L:].copy_(self.host_seq[N - L:], non_blocking=True)
        self.staged.record()
        self.P.fill_(len(seq))
        self.pos_start.fill_(len(seq))

    def _run_branches(self, chunks, shapes) -> torch.Tensor:
        out = []
        for chunk, (B, Wd) in zip(chunks, shapes):
            self.staged.synchronize()
            host = self.host_branch[: B * Wd].view(B, Wd)
            for r, s in enumerate(chunk):
                host[r, : len(s)] = torch.tensor(s, dtype=torch.long)
                self.host_lens[r] = len(s)
            self.host_lens[len(chunk): B] = 1
            self.ids_branch[: B * Wd].copy_(self.host_branch[: B * Wd], non_blocking=True)
            self.lens[:B].copy_(self.host_lens[:B], non_blocking=True)
            self.staged.record()
            self.graphs[("branch", B, Wd)].replay()
            out.append(self.out[: len(chunk)].clone())
        return torch.cat(out)

    # ---- several requests: flat graphs ----------------------------------------------------------

    @staticmethod
    def whole(req) -> bool:
        """Whether a request is one sequence read at every position in order (the whole-stream flat graphs)."""
        return (len(req) > 4 and len(req[1]) == 1 and not settings.batch_invariant
                and len(req[4]) == len(req[0]) + len(req[1][0]) and req[4] == tuple(range(len(req[4]))))

    @staticmethod
    def flat_cost(req) -> tuple[int, int, int, int, int]:
        """(tokens, branch slots, chunks, reads, those of the reads that take a branch slot) of a (prefix, branches[,
        media]) request in a flat stream; one branch runs with its prefix as one sequence (with the batch-invariant
        products a branch of its own, as when it has siblings), and its reads past the first take branch slots; a
        request read at every position takes none (`whole`)."""
        pre, sufs = req[0], req[1]
        if not sufs or len(sufs) == 1 and not settings.batch_invariant:
            n = len(pre) + sum(map(len, sufs))
            if RequestGraphs.whole(req):
                return n, 0, -(-n // BLOCK), 0, 0
            reads = len(req[4]) if len(req) > 4 else 1
            return n, 0, -(-n // BLOCK), reads, reads - 1
        return (len(pre) + sum(map(len, sufs)), len(sufs),
                -(-len(pre) // BLOCK) + sum(-(-len(x) // BLOCK) for x in sufs),
                sum(map(len, req[4])) if len(req) > 4 else len(sufs), 0)

    @staticmethod
    def _slots(T: int, branches: int, reads: int, extra: int) -> bool:
        """Whether the flat graph of length T has slots for a round's reads."""
        P, B, _ = flat_dims(T)
        return branches + extra + 2 <= B and reads <= P + B

    def flat_rung(self, requests: int, tokens: int, branches: int, chunks: int, reads: int = 0, extra: int = 0) -> int | None:
        """Length of the flat graph a round of that size fits, or None."""
        if not requests or requests > FLAT_REQUESTS:
            return None
        for T in FLAT_LADDER:
            if T < tokens:
                continue
            if T > 2 * tokens + 256:   # many short branches: slots would cost more padding than the request holds
                return None
            P, B, C = flat_dims(T)
            # a branch slot for the padding and one empty slot for the padded chunk list; `rows_at` holds the longest
            # stream's rows, and a round can name more of them: words that share a token are each read at its row
            if (requests <= P and branches + 2 <= B and chunks + -(-(T - tokens) // BLOCK) <= C
                    and (reads <= FLAT_LADDER[-1] if self.read_rows else self._slots(T, branches, reads, extra))):
                return T
        return None

    def _round(self, reqs) -> tuple[int, ...]:
        """What the requests of a round cost together (`flat_cost`)."""
        return tuple(map(sum, zip(*map(self.flat_cost, reqs))))

    def flat_shape(self, reqs) -> int | None:
        """Length of the flat graph a round of (prefix, branches[, media]) requests fits, or None."""
        return self.flat_rung(len(reqs), *self._round(reqs)) if reqs else None

    def _stage_flat(self, reqs, T: int, branch_media=None) -> list[int]:
        """Write a round into the flat graph's inputs, and give the stream's rows it is read at: per-token ids, positions (sequence order for attention, M-RoPE for
        the rotary embedding), attention metadata and key ranges, convolution predecessors; per-slot lengths, chunk
        offsets and initial-state indices; the chunk list; reads. Then the token embeddings, with the vision features
        of requests that carry media (vision inputs, prefix M-RoPE positions, offset of the branches), and the media
        inside branches `branch_media` lists per request (formats.base.Plan.branch_media) written over their rows."""
        P, B, C = flat_dims(T)
        S = P + B
        lay = _flat_layout(T)
        self.staged.synchronize()
        buf = self.host_flat.numpy()
        col = lambda k: buf[lay[k][0]: lay[k][1]]
        ids, pos, job, br = col("ids"), col("pos"), col("job"), col("branch")
        pos3 = col("pos3").reshape(3, T)
        r = col("ranges").reshape(4, T)
        src = col("src").reshape(3, T)
        cu, offsets, h0, slots, reads = col("cu"), col("offsets"), col("h0"), col("reads"), []
        chunks = col("chunks").reshape(C, 2)
        lens = np.zeros(S, np.int64)
        items = []
        for req in reqs:
            pre, sufs = req[0], req[1]
            media = req[2] if len(req) > 2 else None
            blk = len(req) > 3 and req[3]
            spots = req[4] if len(req) > 4 else None
            items.append((pre + sufs[0], [], media, len(pre), blk, spots) if len(sufs) == 1 and not settings.batch_invariant
                         else (pre, sufs, media, len(pre), blk, spots if len(sufs) > 1 else None))
        at = 0
        starts = []
        branch_at = {}   # (request, branch) -> stream row of the branch's first token
        for j, (seq, _, media, p, blk, _) in enumerate(items):
            n = len(seq)
            s = slice(at, at + n)
            ar = np.arange(n)
            ids[s] = seq
            pos[s] = ar
            if media is None:
                pos3[:, s] = ar
            else:
                _, rope, offset = media
                pos3[:, at: at + p] = np.asarray(rope).reshape(3, p)
                pos3[:, at + p: at + n] = np.arange(p + offset, n + offset)
            job[s] = j
            br[s] = -1
            r[0, s] = at
            # blocks: the branch part of a merged sequence sees all of itself; prefix: it stays one-way
            r[1, s] = np.where(ar < p, at + p, ar + at + 1 if blk == "prefix" else at + n) if blk else ar + at + 1
            r[2:, s] = 0
            for d in (1, 2, 3):
                src[d - 1, s] = np.where(ar >= d, ar + at - d, -1)
            lens[j] = n
            starts.append(at)
            if not items[j][1]:   # one branch run with its prefix as one sequence
                branch_at[(j, 0)] = at + p
            at += n
        b = 0
        for j, (seq, sufs, media, _, blk, spots) in enumerate(items):
            n, p0 = len(seq), starts[j]
            if not sufs:
                reads += [p0 + a for a in spots or (n - 1,)]
            off = media[2] if media is not None else 0
            for k, sfx in enumerate(sufs):
                m = len(sfx)
                s = slice(at, at + m)
                ar = np.arange(m)
                branch_at[(j, k)] = at
                ids[s] = sfx
                pos[s] = ar + n
                pos3[:, s] = ar + n + off
                job[s] = j
                br[s] = b
                r[0, s] = p0
                r[1, s] = p0 + n
                r[2, s] = at
                r[3, s] = at + m if blk and blk != "prefix" else ar + at + 1
                for d in (1, 2, 3):
                    back = ar - d
                    src[d - 1, s] = np.where(back >= 0, at + back, np.where(n + back >= 0, p0 + n + back, -1))
                lens[P + b] = m
                h0[b] = j
                reads += [at + a for a in (spots[k] if spots else (m - 1,))]
                at += m
                b += 1
        if at < T:   # padding: its own sequence (zero ids), each token its own job attending only to itself
            s = slice(at, T)
            ar = np.arange(at, T)
            ids[s] = 0
            pos[s] = 0
            pos3[:, s] = 0
            job[s] = -1 - ar
            br[s] = -2
            r[0:2, s] = 0
            r[2, s] = ar
            r[3, s] = ar + 1
            src[:, s] = -1
            lens[P + b] = T - at
            h0[b] = 0
            b += 1
        h0[b:] = 0
        slots[:] = 0
        slots[: len(reads)] = reads[: len(slots)]   # (a "flatr" graph reads none of them)
        cu[0] = 0
        cu[1:] = np.cumsum(lens)
        chunk_list(lens, offsets, chunks)   # (the last branch slot is never used)
        n = lay["size"]
        self.flat_in[:n].copy_(self.host_flat[:n], non_blocking=True)
        self.staged.record()
        dev_ids = self.flat_in[lay["ids"][0]: lay["ids"][1]]
        torch.index_select(self.lm.embed_tokens.weight, 0, dev_ids, out=self.emb_flat[:T])
        heads = {}   # sequences of one plan carry the same media in the head they share: its tower runs once
        tower = {}   # with the backbone's share_vision, an object's features for every sequence that carries it
        for j, (seq, _, media, _, _, _) in enumerate(items):
            if media is not None:
                first = heads.get(id(media[0])) if SHARE_MEDIA_HEAD else None
                if first is not None:
                    k, end = first
                    if len(seq) >= end and seq[:end] == items[k][0][:end]:
                        self.emb_flat[starts[j]: starts[j] + end] = self.emb_flat[starts[k]: starts[k] + end]
                        continue
                s = slice(starts[j], starts[j] + len(seq))
                self.emb_flat[s] = self.bb.encode_vision(dev_ids[s], self.emb_flat[s], [media[0]],
                                                          graphs=self.bb.vision_graphs(), host_ids=seq, memo=tower)
                if first is None and SHARE_MEDIA_HEAD:
                    marks = self.bb.vision_token_ids()
                    end = 1 + max((i for i, t in enumerate(seq) if t in marks), default=-1)
                    if end > 0:   # the head through its last vision token
                        heads[id(media[0])] = (j, end)
        rows, values = [], []
        for j, per in enumerate(branch_media or ()):
            for k, entry in enumerate(per or ()):
                if entry is not None:
                    spans, value = entry
                    a0 = branch_at[(j, k)]
                    for a, n in spans:
                        rows.extend(range(a0 + a, a0 + a + n))
                    values.append(value)
        if values:
            self.bb.place_media(self.emb_flat, torch.tensor(rows, dtype=torch.long).to(self.emb_flat.device), values)
        return reads

    @torch.inference_mode()
    def run_flat(self, reqs, media=None):
        """Final-norm hidden states at the reads of a round of (prefix, branches[, media]) requests, one replay: per
        request in order, the last token of each branch, or the positions its fifth field lists (in its one sequence
        for a one-branch request, else per branch in that branch). `media`: per request its media inside branches
        (formats.base.Plan.branch_media) or None. A one-branch request with media read at more positions than the flat
        graph holds runs in the whole-stream graph; with `read_rows` any round read at more runs in a graph that leaves
        every row. None when it does not fit."""
        T = self.flat_shape(reqs)
        whole = [self.whole(r) for r in reqs]
        spots = None
        if (T is None and len(reqs) == 1 and media and media[0] is not None and len(reqs[0]) > 4
                and len(reqs[0][1]) == 1 and not settings.batch_invariant):
            # one sequence with media inside it, read at more positions than the flat graph has read slots (a stream
            # read at every chunk): the whole-stream graph, its rows at the reads
            n = len(reqs[0][0]) + len(reqs[0][1][0])
            spots, whole = reqs[0][4], [True]
            T = self.flat_rung(1, n, 0, -(-n // BLOCK))
        if any(whole):   # a round read at every position: one request (the engine runs each in a round of its own)
            if T is None or len(reqs) > 1 or not self.capture(("flatw", T)):
                return None
            self._stage_flat([r[:4] for r in reqs], T, media)
            self.graphs[("flatw", T)].replay()
            if spots is not None:
                return self.out_whole.index_select(0, torch.tensor(spots, dtype=torch.long).to(self.device))
            return self.out_whole[: sum(len(r[0]) + len(r[1][0]) for r in reqs)].clone()
        _, branches, _, reads, extra = self._round(reqs)
        shape = None if T is None else ("flat" if self._slots(T, branches, reads, extra) else "flatr", T)
        if shape is None or not self.capture(shape):
            return None
        at = self._stage_flat(reqs, T, media)
        n = len(at)
        if shape[0] == "flat":
            self.graphs[shape].replay()
            return self.out_flat[:n].clone()
        self.host_rows.numpy()[:n] = at   # on their way before the replay, so that the host waits for nothing
        self.rows_at[:n].copy_(self.host_rows[:n], non_blocking=True)
        self.staged.record()
        self.graphs[shape].replay()
        return self.out_whole.index_select(0, self.rows_at[:n])

    # ---- sessions in flat graphs -----------------------------------------------------------------

    def sflat_shape(self, items) -> int | None:
        """Length of the session flat graph a round of session requests (states.SessionItem) fits, or None."""
        return SessionRound(items).fits()

    def _stage_sflat(self, rnd: SessionRound, T: int, spots=None, media=None) -> None:
        """Write a session round into the inputs of the session flat graph of length T (`SessionRound.fill`), then its
        token embeddings with the features of pictures and clips in place, then the saved states, convolution windows
        and keys of the requests that resume from an entry. `spots`: per request without branches of its own the
        positions of its sequence read in place of its last token, or None; `media`: per request the media inside its
        sequence ((position, rows) spans and the value `embed_media` turns into them) written over their rows, or
        None."""
        sb, lay = self._session_buffers(), _flat_layout(T, True)
        self.staged.synchronize()
        buf = self.host_flat.numpy()
        rnd.fill(T, {k: buf[v[0]: v[1]] for k, v in lay.items() if k != "size"}, spots)
        self.flat_in[: lay["size"]].copy_(self.host_flat[: lay["size"]], non_blocking=True)
        self.staged.record()
        dev_ids = self.flat_in[lay["ids"][0]: lay["ids"][1]]
        torch.index_select(self.lm.embed_tokens.weight, 0, dev_ids, out=self.emb_flat[:T])
        tower = {}
        for j, it in enumerate(rnd.items):
            vision = after(it.media[0], it.start, self.bb.vlm) if it.media is not None else None
            if vision is not None:   # what the prefix holds past its start, over the rows that run it
                rows = torch.from_numpy(rnd.rows(j)).to(self.device)
                h = self.bb.encode_vision(dev_ids[rows], self.emb_flat[rows], [vision], graphs=self.bb.vision_graphs(),
                                          host_ids=rnd.seq(j)[it.start:], memo=tower)
                self.emb_flat.index_copy_(0, rows, h)
        rows, values = [], []
        for j, held in enumerate(media or ()):
            if held is not None:
                rows += [rnd.row(j, a + t, T) for a, k in held[0] for t in range(k)]
                values.append(held[1])
        if values:
            self.bb.place_media(self.emb_flat, torch.tensor(rows, dtype=torch.long).to(self.emb_flat.device), values)
        copies = _Copies()
        for j, it in enumerate(rnd.items):
            if it.entry is None:
                continue
            start, c0, kv = it.start, rnd.ctx[j], it.entry.kv
            st = it.entry.states[start]
            if isinstance(st["conv"], Views):   # saved by `_sflat_entry`: the pieces of slot j's windows in order
                sids, dS, wids, dconv = self._entry_slots(j, False)[4]
                copies.many(dS, [st["S"][i] for i in sids])
                copies.many(dconv, [c for i in wids for c in st["conv"][i]])
            else:
                for i in sb["S"]:
                    copies.add(sb["S"][i][j], st["S"][i].view_as(sb["S"][i][j]))
                    at = 0
                    for c in st["conv"][i]:   # [rows, W] pieces of the window, right-aligned into [cd, 4]
                        c2 = c.reshape(c.shape[-2], c.shape[-1])
                        copies.add(sb["convT"][i][j, at: at + c2.shape[0], 4 - c2.shape[1]:], c2)
                        at += c2.shape[0]
            if isinstance(kv, Views):
                copies.many([t[c0: c0 + start] for i in sb["K"] for t in (sb["K"][i], sb["V"][i])],
                            [t[:start] for i in sb["K"] for t in kv[i]])
            else:
                for i in sb["K"]:
                    K0, V0 = kv[i]
                    copies.add(sb["K"][i][c0: c0 + start], K0[:start])
                    copies.add(sb["V"][i][c0: c0 + start], V0[:start])
        copies.run()

    def _entry_slots(self, j: int, second: bool) -> tuple:
        """Save slot j's sources in the session buffers (the same rows every round): the layers with states, their
        states, the layers with windows, the windows' pieces ([kd, 4], [kd, 4], [vd, 4], oldest input first), their
        blocks (`_blocks`) and bytes, and where a resume writes each piece back (`_stage_sflat`)."""
        sb = self.sess
        got = sb.setdefault("entry_slots", {}).get((j, second))
        if got is None:
            states = sb["snapS2"] if second else sb["snapS"]
            windows = sb["snapconvT2"] if second else sb["snapconvT"]
            sids, wids = list(states), list(windows)
            conv, back = [], []
            for i in wids:
                win, kd = windows[i][j], self.conv[i][0].shape[1]
                conv += [win[:kd], win[kd: 2 * kd], win[2 * kd:]]
                back += [sb["convT"][i][j, :kd], sb["convT"][i][j, kd: 2 * kd], sb["convT"][i][j, 2 * kd:]]
            S = [states[i][j] for i in sids]
            nb = lambda ts: sum(t.numel() * t.element_size() for t in ts)
            resume = (sids, [sb["S"][i][j] for i in sids], wids, back)
            got = sb["entry_slots"][(j, second)] = (sids, S, wids, conv, resume, _blocks(S + conv), nb(S), nb(conv))
        return got

    def _sflat_entry(self, j: int, cstart: int, mark: int, copies: _Copies, second: bool = False,
                     upto: int | None = None):
        """(states, kv) at request j's save point, in the Entry layout, as views of one device allocation: the states,
        each piece of the windows and the keys and values of every layer the rows of a block (`_carve`, `Views`), so a
        round's saves are a few grouped copies (`copies`) and a resume from it the same (`_stage_sflat`). `second`: the
        earlier of the two save points, whose state and window come from level 1's end."""
        sb = self.sess
        sids, S, wids, conv, _, blocks, s_bytes, c_bytes = self._entry_slots(j, second)
        upto = mark if upto is None else upto   # the packed path's shape: the whole prefix, not only up to the mark
        kids = list(sb["K"])
        kv = [t[cstart: cstart + upto] for i in kids for t in (sb["K"][i], sb["V"][i])]
        fixed = len(S) + len(conv)
        out = _carve(self.device, S + conv + kv, blocks + [[fixed + n for n in b] for b in _blocks(kv)], copies)
        cv = out[len(S): fixed]
        states = {"S": Views(zip(sids, out[: len(S)]), s_bytes),
                  "conv": Views(((i, cv[3 * k: 3 * k + 3]) for k, i in enumerate(wids)), c_bytes)}
        kvs = out[fixed:]
        return {mark: states}, Views(((i, (kvs[2 * k], kvs[2 * k + 1])) for k, i in enumerate(kids)),
                                     sum(t.numel() * t.element_size() for t in kv))

    @torch.inference_mode()
    def run_sflat(self, items):
        """One replay for a round of session requests (states.SessionItem): (final-norm hidden states at the last token
        of every branch, in request and branch order; per request its save, [(last save point, (states, kv))], or [] when
        it saves nothing). None when the round does not fit."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return None
        rnd = SessionRound(items)
        T = rnd.fits()
        if T is None or not self.capture(("sflat", T)):
            return None
        self._stage_sflat(rnd, T)
        self.graphs[("sflat", T)].replay()
        hidden = self.out_flat[: sum(max(1, len(b)) for b in rnd.branches)].clone()
        copies, snaps = _Copies(), []
        for j, it in enumerate(rnd.items):
            # one entry, as the packed path saves it: the whole prefix's keys and values, with the state at both
            # marks. Two entries with the same tokens would only duplicate the prefix.
            mark, earlier = rnd.saves(j)
            if mark is None:
                snaps.append([])
                continue
            states, kv = self._sflat_entry(j, rnd.ctx[j], mark, copies, upto=len(it.prefix))
            if earlier:   # its state alone: the later mark's keys and values hold its
                states.update(self._sflat_entry(j, rnd.ctx[j], earlier, copies, second=True, upto=0)[0])
            snaps.append([(mark, (dict(sorted(states.items())), kv))])
        copies.run()
        return hidden, snaps

    @staticmethod
    def _live_round(parts) -> SessionRound:
        """Parts of live streams as a session round: each one sequence, saved at its mark alone."""
        return SessionRound([SessionItem(list(tokens), [], entry, start, mark) for tokens, start, entry, mark, _, _ in parts])

    def live_shape(self, parts) -> int | None:
        """Length of the session flat graph a round of live streams' parts fits (formats.base.Plan.stream), or None:
        each part (tokens, start, entry or None, mark or None, media or None, reads) is the stream's tokens run from
        `start`, resuming `entry` there, with `media` ((position, rows) spans and the value `embed_media` turns into
        them) written over their rows, read at the positions `reads` and saved at `mark`; reads and media lie in the
        tokens it runs."""
        if self.bb.midloop is not None or not parts:   # midloop: the flat graphs only
            return None
        T = self._live_round(parts).fits()
        if T is None or sum(len(p[5]) for p in parts) > sum(session_dims(T)[:2]):
            return None
        for tokens, start, _, _, media, reads in parts:
            inside = lambda a, n: start <= a and a + n <= len(tokens)
            if not all(inside(q, 1) for q in reads) or media is not None and not all(inside(a, n) for a, n in media[0]):
                return None
        return T

    @torch.inference_mode()
    def run_live(self, parts):
        """A round of live streams' parts (`live_shape`) in one replay: per part (final-norm hidden states at its reads,
        and with its mark (states, kv) there as the packed path saves them, the keys and values of every token, else
        None), or None when the round does not fit. A part's rows are its own: what runs beside it moves none of them
        while the graph's length stays the same."""
        T = self.live_shape(parts)
        if T is None or not self.capture(("sflat", T)):
            return None
        rnd = self._live_round(parts)
        self._stage_sflat(rnd, T, spots=[p[5] for p in parts], media=[p[4] for p in parts])
        self.graphs[("sflat", T)].replay()
        hidden = self.out_flat[: sum(len(p[5]) for p in parts)].clone()
        out, at, copies = [], 0, _Copies()
        for j, p in enumerate(parts):
            saved, _ = rnd.saves(j)
            snap = None if saved is None else self._sflat_entry(j, rnd.ctx[j], saved, copies, upto=len(p[0]))
            out.append((hidden[at: at + len(p[5])], snap))
            at += len(p[5])
        copies.run()
        return out

    def capture_sflat(self, log_fn=None) -> None:
        """Capture the session flat graphs (the session cache on)."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return
        t0 = time.perf_counter()
        for T in sorted(FLAT_LADDER, reverse=True):
            self.capture(("sflat", T))
        (log_fn or log.info)(f"captured {len(FLAT_LADDER)} session flat graphs in {time.perf_counter() - t0:.1f}s")

    # ---- sessions ---------------------------------------------------------------------------------

    def _cont_chunks(self, n: int) -> list[tuple[int, int]]:
        """(tokens, width rung) per continuation step for n tokens."""
        out, top = [], self.cont_ladder[-1]
        while n > 0:
            k = min(n, top)
            out.append((k, _rung(self.cont_ladder, k)))
            n -= k
        return out

    def reset(self) -> None:
        for i in self.S:
            self.S[i].zero_()
            for c in self.conv[i]:
                c.zero_()
        self.P.fill_(0)
        self.pos_start.fill_(0)

    def restore(self, entry, pos: int) -> None:
        """Load the state an Entry saved at `pos` into the buffers."""
        st = entry.states[pos]
        for i in self.S:
            self.S[i].copy_(st["S"][i].view_as(self.S[i]))
            for c, t in zip(self.conv[i], st["conv"][i]):
                c.copy_(t.view_as(c))
        for i in self.K:
            K0, V0 = entry.kv[i]
            self.K[i][:pos].copy_(K0[:pos])
            self.V[i][:pos].copy_(V0[:pos])
        self.P.fill_(pos)
        self.pos_start.fill_(pos)

    def snapshot(self, pos: int):
        """(states, kv) of the buffers at P = pos, in the Entry layout the packed path writes."""
        return self._saved(pos, self.S, self.conv)

    def _saved(self, pos: int, S: dict, conv: dict, upto: int | None = None):
        """Copies of a recurrent state, its convolution windows and the keys and values before `pos`, as views of one
        device allocation: the session cache grows by an entry per request, and every fresh device allocation can
        stall for 100s of ms, so an entry takes one (carved from the memory the engine reserves for the cache)."""
        parts = [S[i][0] for i in S] + [c[0] for i in conv for c in conv[i]]
        parts += [t[:pos if upto is None else upto] for i in self.K for t in (self.K[i], self.V[i])]
        offsets, at = [], 0
        for p in parts:
            offsets.append(at)
            at += (p.numel() * p.element_size() + 255) // 256 * 256
        buf = torch.empty(at, dtype=torch.uint8, device=self.device)
        views = [buf[o: o + p.numel() * p.element_size()].view(p.dtype).view(p.shape) for p, o in zip(parts, offsets)]
        torch._foreach_copy_(views, parts)
        it = iter(views)
        states = {pos: {"S": {i: next(it) for i in S}, "conv": {i: [next(it) for _ in conv[i]] for i in conv}}}
        kv = {i: (next(it), next(it)) for i in self.K}
        return states, kv

    def snapshot_mark(self, pos: int):
        """(states, kv) at the end of segment A of the last continuation, which ended at `pos`."""
        return self._saved(pos, self.S_mark, self.conv_mark)

    def snapshot_mark2(self, pos: int):
        """(states, kv) at the end of segment A1 of the last three-segment continuation, one stride before `pos`."""
        return self._saved(pos, self.S_mark2, self.conv_mark2, upto=0)   # its caller keeps the later point's kv

    def _stage_cont(self, a: list[int], W: int, b: list[int] = (), Wb: int = 0) -> None:
        self.staged.synchronize()
        if a:
            self.host_cont[: len(a)] = torch.tensor(a, dtype=torch.long)
        if b:
            self.host_cont[W: W + len(b)] = torch.tensor(b, dtype=torch.long)
        self.ids_cont[: W + Wb].copy_(self.host_cont[: W + Wb], non_blocking=True)
        self.staged.record()
        self.clen.fill_(len(a))
        self.clen2.fill_(len(b))

    def extend(self, tokens: list[int]) -> None:
        at = 0
        for n, W in self._cont_chunks(len(tokens)):
            self._stage_cont(tokens[at: at + n], W)
            self.graphs[("cont", W)].replay()
            at += n

    @torch.inference_mode()
    def run_session(self, prefix: list[int], suffixes: list[list[int]], entry, start: int, mark: int | None,
                    mark2: int | None = None):
        """A request whose prefix resumes from `entry` at `start` (entry None: from nothing, start 0) and, with `mark`,
        saves its state there. One pass where the shapes allow: the prefix up to the save point (segment A) and what
        follows it (segment B: the rest of the prefix, and with one branch the branch, whose last token is read) in
        one two-segment continuation; with several branches the branch graph follows from the end of the prefix.
        Returns (final-norm hidden states at every branch's last token, (states, kv) at the mark or None), or None
        when a shape does not fit."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return None
        upto = mark if mark else start
        if upto < start:
            return None
        one = len(suffixes) == 1
        tail = prefix[upto:] + suffixes[0] if one else prefix[upto:]
        tb = _rung(self.tail_ladder, len(tail))
        if tb is None or upto + len(tail) > self.kmax:
            return self._run_session_steps(prefix, suffixes, entry, start, mark)
        lead = self._cont_chunks(upto - start)
        if mark:
            *front, (na, _) = lead
            rung = _rung(self.mark_ladder, na)
            # three segments only when the split lands exactly on the earlier mark: the rung must be the length
            # of A itself, and one stride must fit inside it
            split = mark2 if mark2 is not None and rung == na and na > MARK_STRIDE else None
            last = ("cont3", rung, tb) if split is not None else ("cont2", rung, tb)
        else:
            front, last = lead, ("cont", _rung(self.cont_ladder, len(tail)))
        chunks, shapes = [], []
        if not one:
            chunks = [suffixes[i: i + self.bmax] for i in range(0, len(suffixes), self.bmax)]
            shapes = [self._branch_shape(len(c), max(len(s) for s in c)) for c in chunks]
            if any(sh is None for sh in shapes):
                return None
        need = [("cont", W) for _, W in front] + [last] + [("branch", B, Wd) for B, Wd in shapes]
        if not all(self.capture(s) for s in need):
            return None
        if entry is None:
            self.reset()
        else:
            self.restore(entry, start)
        at = start
        for n, W in front:
            self._stage_cont(prefix[at: at + n], W)
            self.graphs[("cont", W)].replay()
            at += n
        if mark:
            self._stage_cont(prefix[at: upto], last[1], tail, tb)
        else:
            self._stage_cont(tail, last[1])
        self.graphs[last].replay()
        snap = None
        if mark:
            states, kv = self.snapshot_mark(upto)
            if split is not None:
                earlier, _ = self.snapshot_mark2(upto - MARK_STRIDE)   # its keys and values are a prefix of these
                states = {**earlier, **states}
            snap = [(upto, (states, kv))]
        hidden = self.out[:1].clone() if one else self._run_branches(chunks, shapes)
        return hidden, snap

    def _run_session_steps(self, prefix: list[int], suffixes: list[list[int]], entry, start: int, mark: int | None):
        """run_session for tails too long for the two-segment graphs: continue to the save point, snapshot, then the
        rest of the prefix in front of the one branch (or, when that is too long for the branch graphs, through a
        continuation with the branch up to its last token), or with several branches through one more continuation."""
        upto = mark if mark else start
        if upto < start:
            return None
        rest = prefix[upto:]
        if len(suffixes) > 1:
            more, branches = rest, suffixes        # computed once, every branch from the end of the prefix
        elif self._branch_shape(1, len(rest) + len(suffixes[0])) is not None:
            more, branches = [], [rest + suffixes[0]]
        else:                                       # one long branch: continue to its last token
            seq = rest + suffixes[0]
            more, branches = seq[:-1], [seq[-1:]]
        end = upto + len(more)
        if end > self.kmax:
            return None
        chunks = [branches[i: i + self.bmax] for i in range(0, len(branches), self.bmax)]
        shapes = [self._branch_shape(len(c), max(len(s) for s in c)) for c in chunks]
        if any(sh is None for sh in shapes):
            return None
        cont = [("cont", W) for _, W in self._cont_chunks(upto - start) + self._cont_chunks(len(more))]
        if not all(self.capture(s) for s in cont + [("branch", B, Wd) for B, Wd in shapes]):
            return None
        if entry is None:
            self.reset()
        else:
            self.restore(entry, start)
        self.extend(prefix[start:upto])
        snap = self.snapshot(upto) if mark else None
        if more:
            self.extend(more)
        hidden = self._run_branches(chunks, shapes)
        return hidden, snap

    @torch.inference_mode()
    def run_media(self, prefix: list[int], suffixes: list[list[int]], vision: dict, positions, offset: int,
                  lazy: bool = True):
        """As `run`, for a prefix holding images or videos: the vision tower and the embedding run eagerly, the
        decoder from the graphs with the M-RoPE positions of the prefix; suffix tokens continue at position
        P + offset."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return None
        n, P = len(suffixes), len(prefix)
        dev = self.device
        N = self.ids_seq.shape[0]
        seq = prefix + suffixes[0] if n == 1 else prefix
        L = _rung(self.seq_ladder, len(seq))
        if L is None or (n > 1 and L > self.kmax):
            return None
        chunks = [suffixes[i: i + self.bmax] for i in range(0, n, self.bmax)] if n > 1 else []
        shapes = [self._branch_shape(len(c), max(len(s) for s in c)) for c in chunks]
        if any(sh is None for sh in shapes):
            return None
        if not all(self._have(s, lazy) for s in [("mseq", L)] + [("branch", B, Wd) for B, Wd in shapes]):
            return None
        ids = torch.tensor(seq, dtype=torch.long, device=dev)
        h = self.bb.encode_vision(ids, self.lm.embed_tokens(ids), [vision], graphs=self.bb.vision_graphs(),
                                  host_ids=seq)
        rope = torch.as_tensor(positions, dtype=torch.long).reshape(3, P)
        if n == 1:
            tail = torch.arange(P + offset, P + offset + len(suffixes[0])).expand(3, -1)
            rope = torch.cat([rope, tail], 1)
        self.emb_seq[N - len(seq):].copy_(h)
        self.pos3_seq[:, N - len(seq):].copy_(rope.to(dev))
        self.P.fill_(len(seq))
        self.graphs[("mseq", L)].replay()
        if n == 1:
            return self.out[:1].clone()
        self.pos_start.fill_(P + offset)
        return self._run_branches(chunks, shapes)

# SPDX-License-Identifier: Apache-2.0
