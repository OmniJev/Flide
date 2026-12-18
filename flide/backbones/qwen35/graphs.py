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
to T tokens, 64 requests and T / 32 + 16 sequences and chunks.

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

from ...kernels import attention as attn_kernel, gdn, gpu
from ...kernels.fp8 import mm
from ...states import PAGE
from ..parallel import capture_mode, capturing
from ... import settings
from ..base import capture_progress, norm_eps
from ...states import Views
from .ops import add_rms, ffn, final_norm, last_qkv, qk_norm_rope, rms, rows_ranges
from .ops import gate as gate_out
from ...kernels.attention_tree import attention_tree
from ...kernels.gdn_tree import gdn_tree_level_static

log = logging.getLogger("flide.graphs")

MARK_STRIDE = 256   # the session cache's mark spacing: the second save point is one stride before the last
SEQUENCE_LADDER = (64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048,
                   2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384)
WIDTH_LADDER = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
BATCH_LADDER = (2, 3, 4, 6, 8, 12, 16)
CONT_LADDER = (64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072,
               3584, 4096)
# two-segment continuation: segment A runs between save points, which sit on multiples of 256, so its widths are the
# continuation rungs that are multiples of 256; padding segment B costs little (60 tokens in 64 or 256 rows: +2%)
TAIL_LADDER = (256, 512, 1024)
# flat graphs: stream lengths; from 2048 tokens up the padding at the end is at most 1/16 of the round (every token
# of padding costs as much as a real one in the matrix products)
FLAT_LADDER = (tuple(range(128, 512, 64)) + tuple(range(512, 2048, 128)) + tuple(range(2048, 4096, 128))
               + tuple(range(4096, 8192, 256)) + tuple(range(8192, 16385, 512)))
# [experimental] prefix-tree CUDA graphs (lazily allocated): the flat graphs' lengths from 256 tokens, so a round pads
# as little as a flat one, and static limits for their 3/4-span paged attention
TREE_LADDER = tuple(T for T in FLAT_LADDER if T >= 256)
TREE_MAX_LEVELS = 4
TREE_SPAN_ROWS = 10         # 5-span [10, T]: Span 0 paged cached + Spans 1..4 live (serves 3- to 5-span plans)
TREE_MAX_PAGES = 2048       # max concatenated cached pages in tree_page_table
TREE_MAX_READS = 512        # max leaf branch readouts per tree round
TREE_MAX_SLOTS = 256        # max leaf branch slots (slot 255 stays strictly empty for padded gdn.flat chunks)
TREE_FLAT_LEVELS = (32, 64, 64)   # fixed prefix-level slot capacities for TensorCore chunked gdn.flat
TREE_MAX_INTERNAL = sum(TREE_FLAT_LEVELS)   # 160 internal prefix GDN slots
TREE_MAX_RESUMES = 16       # resumed root GDN states (row 16 is zero row; matches SESSION_REQUESTS)
TREE_MAX_STATE_SLOTS = TREE_MAX_INTERNAL + TREE_MAX_RESUMES
TREE_MAX_SNAPS = 16         # max save-node snapshots per tree round (matches SESSION_REQUESTS); a round with more keeps
# the shallowest (shared trunks first)
TREE_TOTAL_SLOTS = TREE_MAX_INTERNAL + TREE_MAX_SLOTS   # 416 total slots in gdn.flat cu
TREE_FALLBACK_PAGES = 512   # fallback paged pool size when RadixKVArena has no physical k_pools attached


def _tree_chunks_cap(T: int) -> int:
    """Fixed chunk-list capacity for TensorCore chunked gdn.flat on a tree rung of length T."""
    return T // CHUNK + TREE_TOTAL_SLOTS
FLAT_REQUESTS = 64
CHUNK = 64
SHARE_MEDIA_HEAD = True   # the tower runs once per media in a flat replay; False runs it per sequence
# session flat graphs (the session cache on): requests resuming from saved states or saving theirs, per replay, and
# the keys their prefixes may hold in all (saved ones included)
SESSION_REQUESTS = 16
SESSION_CTX = 65536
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


def sflat_dims(T: int) -> tuple[int, int, int]:
    """Session flat graph of length T: prefix slots (three levels of SESSION_REQUESTS: to the earlier save point, the
    stride to the later one, then the rest), branch slots, chunk-list length."""
    chunks = T // 32 + 16
    return 3 * SESSION_REQUESTS, chunks, chunks + SESSION_REQUESTS


def _flat_layout(T: int, sess: bool = False) -> dict:
    """Offsets of the per-round int32 inputs of the flat graph of length T in one staging buffer."""
    P, B, C = (sflat_dims if sess else flat_dims)(T)
    S = P + B
    fields = [("ids", T), ("pos", T), ("pos3", 3 * T), ("job", T), ("branch", T), ("ranges", 4 * T), ("src", 3 * T),
              ("cu", S + 1), ("offsets", S + 1), ("h0", S - P // (3 if sess else 1)), ("chunks", 2 * C), ("reads", S)]
    if sess:
        R = SESSION_REQUESTS
        fields += [("ctx", T), ("resume", R), ("snap", R), ("snapconv", 4 * R), ("snap2", R), ("snapconv2", 4 * R)]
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
    branch_media = True      # flat graphs write media inside branches before the replay (run_flat's `media`)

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
        self.out_whole = None   # final-norm hidden states of the whole stream, for rounds read at every position
        # token embeddings of the round (vision features in place for requests with media), filled before each replay
        self.emb_flat = torch.zeros(FLAT_LADDER[-1], cfg.hidden_size, device=dev, dtype=dt)
        self.sess = None   # session flat buffers, made with the first session graph
        self._tree = None  # [experimental] prefix-tree buffers, allocated lazily ONLY when flag is ON
        self._tree_arena = None
        self._tree_ladder = TREE_LADDER
        self._tree_ready = False
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self.failed: set[tuple] = set()

    # ---- what fits ----------------------------------------------------------------------------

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
            sb["meta"] = torch.zeros(3, SESSION_CTX, dtype=torch.int32, device=dev)
            sb["host_meta"] = torch.zeros(3, SESSION_CTX, dtype=torch.int32, pin_memory=True)
            self.sess = sb
        return self.sess

    def _flat(self, T: int, sess: bool = False, whole: bool = False):
        """Flat graph body: the round staged by `_stage_flat` (prefixes, branches, padding in one stream of T tokens).
        Leaves the final-norm hidden state at every read in `out_flat`, or with `whole` (a round of one request) at
        every token of the stream in `out_whole`. Session flat graphs (`sess`, staged by `_stage_sflat`) run prefixes
        in two levels from saved states, read prefix keys from the context buffer and leave the states at the save
        points."""
        bb, lm = self.bb, self.lm
        P, B, C = (sflat_dims if sess else flat_dims)(T)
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
            ctx_meta = (sb["meta"][0], sb["meta"][1], sb["meta"][2])
            ctx_idx = f["ctx"].long()
            for i in sb["convT"]:   # resumed windows: rows 1, 2, 3 back from the resume point, from the staged Entry layout
                sb["conv"][i][: 3 * SESSION_REQUESTS].view(SESSION_REQUESTS, 3, -1).copy_(
                    sb["convT"][i][:, :, 1:].flip(2).transpose(1, 2))
        reads = f["reads"]
        top = -1 if whole else self._last_layer()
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
                    o = attn_kernel.attention(q, Kc, Vc, k, v, tq, ctx_meta, tok, Rq, m.scaling, 0, self.attn_cfg,
                                              qranges=rq)
                elif whole:
                    o = _causal(q, k, v, m.scaling)
                else:
                    o = attn_kernel.attention(q, k, v, k, v, tq, tok, tok, Rq, m.scaling, 0, self.attn_cfg, qranges=rq)
                d = mm(gate_out(o, gate), w["o"])
                if i == top:
                    h = h.index_select(0, reads)
            h, x = self._mlp(i, layer, w, h, d, (order[p + 1][0] if p + 1 < len(order) else None, start if end else None))
        if whole:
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
            c = self.ar[: -(-n // CHUNK)]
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
        if shape[0] == "flatw":
            if self.out_whole is None:
                self.out_whole = torch.zeros(FLAT_LADDER[-1], self.out_flat.shape[1], device=self.device,
                                             dtype=self.out_flat.dtype)
            return lambda: self._flat(shape[1], whole=True)
        if shape[0] == "sflat":
            return lambda: self._flat(shape[1], sess=True)
        if shape[0] in ("tree", "mtree"):
            return lambda: self._tree_body(shape[1], media=shape[0] == "mtree")
        return lambda: self._sequence(shape[1], media=shape[0] == "mseq")

    def _have(self, shape, lazy: bool) -> bool:
        return self.capture(shape) if lazy else shape in self.graphs

    @torch.inference_mode()
    def capture(self, shape) -> bool:
        if shape in self.graphs:
            return True
        if shape in self.failed:
            return False
        if shape[0] in ("tree", "mtree"):
            return self.capture_tree_rung(shape[1], media=shape[0] == "mtree")
        body = self._body(shape)
        try:
            self.P.fill_(64 if shape[0] in ("branch", "cont", "cont2", "cont3") else shape[1])
            self.pos_start.fill_(64)
            self.lens.fill_(1)
            self.clen.fill_(shape[1] if shape[0] == "cont3" else 1)   # A1 = clen - one stride must stay positive
            self.clen2.fill_(1)
            if shape[0] in ("flat", "flatw", "flats"):   # a valid round: one sequence of every token
                self._stage_flat([(list(range(shape[1])), [])], shape[1])
                torch.cuda.synchronize()
            if shape[0] == "sflat":
                self._stage_sflat([(list(range(shape[1])), [], None, 0, None)], shape[1])
                torch.cuda.synchronize()
            body()      # compiles what is not compiled yet and allocates the libraries' scratch memory before capture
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

    def capture_flat(self, log_fn=None, max_tokens: int | None = None) -> None:
        """Capture the flat graphs up to `max_tokens` (all when None)."""
        t0 = time.perf_counter()
        shapes = [s for s in self.flat_shapes() if max_tokens is None or s[1] <= max_tokens]
        for i, s in enumerate(sorted(shapes, key=lambda s: -s[1]), 1):
            self.capture(s)
            capture_progress(i, len(shapes), t0, "flat graphs", log_fn or log.info)
        (log_fn or log.info)(f"captured {len(shapes)} flat graphs in {time.perf_counter() - t0:.1f}s")

    def capture_whole(self, log_fn=None, max_tokens: int | None = None) -> None:
        """Capture the whole-stream flat graphs (a request read at every position or past the flat graphs' read
        slots) that requests of up to `max_tokens` tokens run in (all when None)."""
        t0 = time.perf_counter()
        top = None if max_tokens is None else self.flat_rung(1, max_tokens, 0, -(-max_tokens // CHUNK), 0)
        shapes = [("flatw", T) for T in FLAT_LADDER if top is None or T <= top]
        for i, s in enumerate(sorted(shapes, key=lambda s: -s[1]), 1):
            self.capture(s)
            capture_progress(i, len(shapes), t0, "whole-stream graphs", log_fn or log.info)
        (log_fn or log.info)(f"captured {len(shapes)} whole-stream graphs in {time.perf_counter() - t0:.1f}s")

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
    def flat_cost(req) -> tuple[int, int, int, int]:
        """(tokens, branch slots, chunks, reads) a (prefix, branches[, media]) request takes in a flat stream; one
        branch runs with its prefix as one sequence (with the batch-invariant products a branch of its own, as when it
        has siblings), and its reads past the first take branch slots; a request read at every position takes none
        (`whole`)."""
        pre, sufs = req[0], req[1]
        if not sufs or len(sufs) == 1 and not settings.batch_invariant:
            n = len(pre) + sum(map(len, sufs))
            if RequestGraphs.whole(req):
                return n, 0, -(-n // CHUNK), 0
            return n, len(req[4]) - 1 if len(req) > 4 else 0, -(-n // CHUNK), len(req[4]) if len(req) > 4 else 1
        return (len(pre) + sum(map(len, sufs)), len(sufs),
                -(-len(pre) // CHUNK) + sum(-(-len(x) // CHUNK) for x in sufs),
                sum(map(len, req[4])) if len(req) > 4 else len(sufs))

    @staticmethod
    def flat_rung(requests: int, tokens: int, branches: int, chunks: int, reads: int = 0) -> int | None:
        """Length of the flat graph a round of that size fits, or None."""
        if not requests or requests > FLAT_REQUESTS:
            return None
        for T in FLAT_LADDER:
            if T < tokens:
                continue
            if T > 2 * tokens + 256:   # many short branches: slots would cost more padding than the request holds
                return None
            P, B, C = flat_dims(T)
            # a branch slot for the padding and one empty slot for the padded chunk list
            if requests <= P and branches + 2 <= B and chunks + -(-(T - tokens) // CHUNK) <= C and reads <= P + B:
                return T
        return None

    def flat_shape(self, reqs) -> int | None:
        """Length of the flat graph a round of (prefix, branches[, media]) requests fits, or None."""
        cost = [self.flat_cost(r) for r in reqs]
        return self.flat_rung(len(reqs), *(sum(c[k] for c in cost) for k in range(4)))

    def _stage_flat(self, reqs, T: int, branch_media=None) -> None:
        """Write a round into the flat graph's inputs: per-token ids, positions (sequence order for attention, M-RoPE for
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
        cu, offsets, h0, reads = col("cu"), col("offsets"), col("h0"), col("reads")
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
        nread = 0
        b = 0
        for j, (seq, sufs, media, _, blk, spots) in enumerate(items):
            n, p0 = len(seq), starts[j]
            if not sufs:
                for a in spots or (n - 1,):
                    reads[nread] = p0 + a
                    nread += 1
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
                for a in spots[k] if spots else (m - 1,):
                    reads[nread] = at + a
                    nread += 1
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
        reads[nread:] = 0
        cu[0] = 0
        cu[1:] = np.cumsum(lens)
        nch = -(-lens // CHUNK)
        offsets[0] = 0
        offsets[1:] = np.cumsum(nch)
        total = int(offsets[-1])
        slot = np.repeat(np.arange(S), nch)
        chunks[:total, 0] = slot
        chunks[:total, 1] = np.arange(total) - offsets[:-1][slot]
        chunks[total:, 0] = S - 1     # an empty slot (the last branch slot is never used)
        chunks[total:, 1] = 0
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

    @torch.inference_mode()
    def run_flat(self, reqs, media=None):
        """Final-norm hidden states at the reads of a round of (prefix, branches[, media]) requests, one replay: per
        request in order, the last token of each branch, or the positions its fifth field lists (in its one sequence
        for a one-branch request, else per branch in that branch). `media`: per request its media inside branches
        (formats.base.Plan.branch_media) or None. A one-branch request with media read at more positions than the flat
        graph holds runs in the whole-stream graph. None when it does not fit."""
        T = self.flat_shape(reqs)
        whole = [self.whole(r) for r in reqs]
        spots = None
        if (T is None and len(reqs) == 1 and media and media[0] is not None and len(reqs[0]) > 4
                and len(reqs[0][1]) == 1 and not settings.batch_invariant):
            # one sequence with media inside it, read at more positions than the flat graph has read slots (a stream
            # read at every chunk): the whole-stream graph, its rows at the reads
            n = len(reqs[0][0]) + len(reqs[0][1][0])
            spots, whole = reqs[0][4], [True]
            T = self.flat_rung(1, n, 0, -(-n // CHUNK), 0)
        if any(whole):   # a round read at every position: one request (the engine runs each in a round of its own)
            if T is None or len(reqs) > 1 or not self.capture(("flatw", T)):
                return None
            self._stage_flat([r[:4] for r in reqs], T, media)
            self.graphs[("flatw", T)].replay()
            if spots is not None:
                return self.out_whole.index_select(0, torch.tensor(spots, dtype=torch.long).to(self.device))
            return self.out_whole[: sum(len(r[0]) + len(r[1][0]) for r in reqs)].clone()
        if T is None or not self.capture(("flat", T)):
            return None
        self._stage_flat(reqs, T, media)
        self.graphs[("flat", T)].replay()
        n = sum(max(1, len(r[1])) if len(r) < 5 else len(r[4]) if len(r[1]) == 1 else sum(map(len, r[4])) for r in reqs)
        return self.out_flat[:n].clone()

    # ---- sessions in flat graphs -----------------------------------------------------------------

    @staticmethod
    def _sflat_parts(req):
        """(sequence the prefix part holds, branches, prefix length, entry, start, end of level 1) of a session request
        (prefix, branches, entry or None, start, mark or None); one branch runs with the prefix as one sequence (with the
        batch-invariant products a branch of its own)."""
        pre, sufs, entry, start, mark = req[:5]
        seq, sufs = (pre + sufs[0], []) if len(sufs) == 1 and not settings.batch_invariant else (pre, sufs)
        return seq, sufs, len(pre), entry, start, (mark if mark and mark > start else len(seq))

    @classmethod
    def _sflat_m2(cls, req) -> int:
        """Where a session request's level 1 ends: one stride before its save point, so the state there is kept as an
        earlier save point, else (no save point, no room for one, or a sixth field true: a request that saves at its
        mark alone, as a live stream's part does, whose levels then fall where the packed path's do) at the save point,
        or with none at the sequence's end: every level then starts on a chunk of a fresh request's."""
        _, _, _, _, start, m = cls._sflat_parts(req)
        saves = req[4] and req[4] > start
        return m if not saves or len(req) > 5 and req[5] or m - MARK_STRIDE <= start else m - MARK_STRIDE

    def sflat_shape(self, reqs) -> int | None:
        """Length of the session flat graph a round of session requests fits, or None."""
        if not reqs or len(reqs) > SESSION_REQUESTS:
            return None
        tokens = nb = chunks = ctx = 0
        for req in reqs:
            seq, sufs, _, _, start, m = self._sflat_parts(req)
            tokens += len(seq) - start + sum(map(len, sufs))
            nb += len(sufs)
            m2 = self._sflat_m2(req)
            chunks += (-(-(m2 - start) // CHUNK) + -(-(m - m2) // CHUNK) + -(-(len(seq) - m) // CHUNK)
                       + sum(-(-len(x) // CHUNK) for x in sufs))
            ctx += len(seq)
        if ctx >= SESSION_CTX:
            return None
        for T in FLAT_LADDER:
            if T < tokens:
                continue
            _, B, C = sflat_dims(T)
            if nb + 2 <= B and chunks + -(-(T - tokens) // CHUNK) <= C:
                return T
        return None

    def _stage_sflat(self, reqs, T: int, spots=None, media=None) -> list:
        """Write a session round into the session flat graph's inputs (as `_stage_flat`, with the prefixes in two levels:
        every request's tokens from its resume point to its save point, then every request's rest), the context buffer's
        metadata and saved keys, the resumed states and convolution windows. `spots`: per request without branches of
        its own the positions of its sequence read in place of its last token, or None; `media`: per request the media
        inside its sequence ((position, rows) spans and the value `embed_media` turns into them) written over their
        rows, or None. Returns per request (context start, save point or None)."""
        sb = self._session_buffers()
        R = SESSION_REQUESTS
        P, B, C = sflat_dims(T)
        S = P + B
        lay = _flat_layout(T, True)
        self.staged.synchronize()
        buf = self.host_flat.numpy()
        col = lambda k: buf[lay[k][0]: lay[k][1]]
        ids, pos, job, br = col("ids"), col("pos"), col("job"), col("branch")
        pos3 = col("pos3").reshape(3, T)
        r = col("ranges").reshape(4, T)
        src = col("src").reshape(3, T)
        cu, offsets, h0, reads = col("cu"), col("offsets"), col("h0"), col("reads")
        chunks = col("chunks").reshape(C, 2)
        ctx, resume, snap, snapconv = col("ctx"), col("resume"), col("snap"), col("snapconv")
        snap2, snapconv2 = col("snap2"), col("snapconv2")
        meta = sb["host_meta"].numpy()
        dump = SESSION_CTX - 1
        parts = [self._sflat_parts(req) for req in reqs]
        m2s = [self._sflat_m2(req) for req in reqs]
        lens = np.zeros(S, np.int64)
        c_at, starts1, starts2, starts3, cstart = 0, [], [], [], []
        at = 0
        for j, (seq, _, _, entry, start, m) in enumerate(parts):   # level 1: resume point to the earlier mark
            starts1.append(at)
            at += m2s[j] - start
            lens[j] = m2s[j] - start
        for j, (seq, _, _, entry, start, m) in enumerate(parts):   # level 2: the stride to the last mark
            starts2.append(at)
            at += m - m2s[j]
            lens[R + j] = m - m2s[j]
        for j, (seq, _, _, entry, start, m) in enumerate(parts):   # level 3: the rest of each prefix
            starts3.append(at)
            at += len(seq) - m
            lens[2 * R + j] = len(seq) - m
        for j, (seq, *_rest) in enumerate(parts):
            cstart.append(c_at)
            meta[0, c_at: c_at + len(seq)] = j
            meta[1, c_at: c_at + len(seq)] = -1
            meta[2, c_at: c_at + len(seq)] = np.arange(len(seq))
            c_at += len(seq)
        meta[0, c_at:] = -(2 ** 30)

        def where(j, q):
            """Stream index of position q of request j's prefix sequence; T + saved-window row before the resume point;
            -1 before the start."""
            seq, _, _, entry, start, m = parts[j]
            if q < 0:
                return -1
            if q < start:
                return T + 3 * j + (start - q - 1) if entry is not None and start - q <= 3 else -1
            if q < m2s[j]:
                return starts1[j] + q - start
            if q < m:
                return starts2[j] + q - m2s[j]
            return starts3[j] + q - m

        for j, (seq, _, _, entry, start, m) in enumerate(parts):
            for lo, hi, base in ((start, m2s[j], starts1[j]), (m2s[j], m, starts2[j]),
                                 (m, len(seq), starts3[j])):
                if hi <= lo:
                    continue
                s_ = slice(base, base + hi - lo)
                ar = np.arange(lo, hi)
                ids[s_] = seq[lo:hi]
                pos[s_] = ar
                pos3[:, s_] = ar
                job[s_] = j
                br[s_] = -1
                r[0, s_] = cstart[j]
                r[1, s_] = cstart[j] + ar + 1
                r[2:, s_] = 0
                ctx[s_] = cstart[j] + ar
                for d in (1, 2, 3):
                    src[d - 1, s_] = [where(j, q - d) for q in range(lo, hi)]
        nread = b = 0
        for j, (seq, sufs, Pj, entry, start, m) in enumerate(parts):
            n = len(seq)
            if not sufs:
                for q in (spots[j] if spots and spots[j] is not None else (n - 1,)):
                    reads[nread] = where(j, q)
                    nread += 1
            for sfx in sufs:
                k_ = len(sfx)
                s_ = slice(at, at + k_)
                ar = np.arange(k_)
                ids[s_] = sfx
                pos[s_] = ar + n
                pos3[:, s_] = ar + n
                job[s_] = j
                br[s_] = b
                r[0, s_] = cstart[j]
                r[1, s_] = cstart[j] + n
                r[2, s_] = at
                r[3, s_] = ar + at + 1
                ctx[s_] = dump
                for d in (1, 2, 3):
                    back = ar - d
                    src[d - 1, s_] = [at + x if x >= 0 else where(j, n + x) for x in back]
                lens[P + b] = k_
                # from the end of the prefix: the last level that has tokens, else the one before it
                h0[2 * R + b] = 2 * R + j if len(seq) > m else (R + j if m > m2s[j] else j)
                reads[nread] = at + k_ - 1
                nread += 1
                at += k_
                b += 1
        if at < T:   # padding: its own sequence, each token its own job attending only to itself
            s_ = slice(at, T)
            ar = np.arange(at, T)
            ids[s_] = 0
            pos[s_] = 0
            pos3[:, s_] = 0
            job[s_] = -1 - ar
            br[s_] = -2
            r[0:2, s_] = 0
            r[2, s_] = ar
            r[3, s_] = ar + 1
            src[:, s_] = -1
            ctx[s_] = dump
            lens[P + b] = T - at
            h0[2 * R + b] = 0
            b += 1
        h0[:R] = np.arange(R)                                 # level 2 starts from level 1's end
        # level 3 starts from level 2's end, or from level 1's when level 2 is empty (no earlier mark to split at)
        for j, (seq, _, _, entry, start, m) in enumerate(parts):
            h0[R + j] = R + j if m > m2s[j] else j
        h0[2 * R + b:] = 0
        reads[nread:] = 0
        resume[:] = R
        snap[:] = 0
        snapconv[:] = T + 3 * R                               # the zero row
        snap2[:] = 0
        snapconv2[:] = T + 3 * R
        out = []
        for j, (seq, _, _, entry, start, m) in enumerate(parts):
            if entry is not None:
                resume[j] = j
            mark = reqs[j][4] if reqs[j][4] and reqs[j][4] > start else None
            earlier = m2s[j] if mark and m2s[j] > start and m2s[j] < mark else None
            if mark:
                snap[j] = R + j if m > m2s[j] else j   # level 2's end, or level 1's when level 2 is empty
                snapconv[4 * j: 4 * j + 4] = [where(j, mark - d) if where(j, mark - d) >= 0 else T + 3 * R
                                              for d in (1, 2, 3, 4)]
            if earlier:
                snap2[j] = j             # the end of level 1, which is the earlier mark
                snapconv2[4 * j: 4 * j + 4] = [where(j, earlier - d) if where(j, earlier - d) >= 0 else T + 3 * R
                                               for d in (1, 2, 3, 4)]
            out.append((cstart[j], mark, earlier))
        cu[0] = 0
        cu[1:] = np.cumsum(lens)
        nch = -(-lens // CHUNK)
        offsets[0] = 0
        offsets[1:] = np.cumsum(nch)
        total = int(offsets[-1])
        slot = np.repeat(np.arange(S), nch)
        chunks[:total, 0] = slot
        chunks[:total, 1] = np.arange(total) - offsets[:-1][slot]
        chunks[total:, 0] = S - 1
        chunks[total:, 1] = 0
        n_in = lay["size"]
        self.flat_in[:n_in].copy_(self.host_flat[:n_in], non_blocking=True)
        sb["meta"][:, :SESSION_CTX].copy_(sb["host_meta"], non_blocking=True)
        self.staged.record()
        dev_ids = self.flat_in[lay["ids"][0]: lay["ids"][1]]
        torch.index_select(self.lm.embed_tokens.weight, 0, dev_ids, out=self.emb_flat[:T])
        rows, values = [], []
        for j, held in enumerate(media or ()):
            if held is not None:
                rows += [where(j, a + t) for a, k_ in held[0] for t in range(k_)]
                values.append(held[1])
        if values:
            self.bb.place_media(self.emb_flat, torch.tensor(rows, dtype=torch.long).to(self.emb_flat.device), values)
        copies = _Copies()
        for j, (seq, _, _, entry, start, m) in enumerate(parts):   # saved states, windows and keys of the resumed
            if entry is None:
                continue
            st = entry.states[start]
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
            kv, c0 = entry.kv, cstart[j]
            if isinstance(kv, Views):
                copies.many([t[c0: c0 + start] for i in sb["K"] for t in (sb["K"][i], sb["V"][i])],
                            [t[:start] for i in sb["K"] for t in kv[i]])
            else:
                for i in sb["K"]:
                    K0, V0 = kv[i]
                    copies.add(sb["K"][i][c0: c0 + start], K0[:start])
                    copies.add(sb["V"][i][c0: c0 + start], V0[:start])
        copies.run()
        return out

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
    def run_sflat(self, reqs):
        """One replay for a round of session requests (prefix, branches, entry or None, start, mark or None): (final-norm
        hidden states at the last token of every branch, in request and branch order; per request (states, kv) at its
        save point or None). None when the round does not fit."""
        if self.bb.midloop is not None:   # midloop: the flat graphs only
            return None
        T = self.sflat_shape(reqs)
        if T is None or not self.capture(("sflat", T)):
            return None
        where = self._stage_sflat(reqs, T)
        parts_len = [self._sflat_parts(req)[2] for req in reqs]
        self.graphs[("sflat", T)].replay()
        n = sum(max(1, len(req[1])) for req in reqs)
        hidden = self.out_flat[:n].clone()
        copies = _Copies()
        snaps = []
        for j, (c, mark, earlier) in enumerate(where):
            # one entry, as the packed path saves it: the whole prefix's keys and values, with the state at both
            # marks. Two entries with the same tokens would only duplicate the prefix.
            out = []
            plen = parts_len[j]
            if earlier:   # with a later mark only its keys and values are kept, so none for this one
                out.append(self._sflat_entry(j, c, earlier, copies, second=True, upto=0 if mark else plen))
            if mark:
                out.append(self._sflat_entry(j, c, mark, copies, upto=plen))
            if not out:
                snaps.append([])
                continue
            states, kv = {}, None
            for st, k in out:
                states.update(st)
                kv = k
            snaps.append([(mark or earlier, (states, kv))])
        copies.run()
        return hidden, snaps

    @staticmethod
    def _live_req(part):
        tokens, start, entry, mark, _, _ = part
        return (list(tokens), [], entry, start, mark, True)   # one save point: the levels of the packed path

    def live_shape(self, parts) -> int | None:
        """Length of the session flat graph a round of live streams' parts fits (formats.base.Plan.stream), or None:
        each part (tokens, start, entry or None, mark or None, media or None, reads) is the stream's tokens run from
        `start`, resuming `entry` there, with `media` ((position, rows) spans and the value `embed_media` turns into
        them) written over their rows, read at the positions `reads` and saved at `mark`; reads and media lie in the
        tokens it runs."""
        if self.bb.midloop is not None or not parts:   # midloop: the flat graphs only
            return None
        T = self.sflat_shape([self._live_req(p) for p in parts])
        if T is None or sum(len(p[5]) for p in parts) > sum(sflat_dims(T)[:2]):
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
        where = self._stage_sflat([self._live_req(p) for p in parts], T, spots=[p[5] for p in parts],
                                  media=[p[4] for p in parts])
        self.graphs[("sflat", T)].replay()
        hidden = self.out_flat[: sum(len(p[5]) for p in parts)].clone()
        out, at, copies = [], 0, _Copies()
        for j, ((c, saved, _), p) in enumerate(zip(where, parts)):
            snap = None if saved is None else self._sflat_entry(j, c, saved, copies, upto=len(p[0]))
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

    # ---- [experimental] 3/4-span paged prefix-tree graphs (--prefix-tree) ----------

    def attach_tree_arena(self, arena) -> None:
        """Bind `RadixKVArena`'s static k_pools/v_pools into the tree graphs; drops stale graphs if the pools move."""
        self._tree_arena = arena
        if self._tree is None or arena is None:
            return
        k_pools = getattr(arena, "k_pools", None) or {}
        v_pools = getattr(arena, "v_pools", None) or {}
        attn_layers = [i for i in range(len(self.bb.layers)) if self.bb.layer_types[i] != "linear_attention"]
        if attn_layers and all(i in k_pools and i in v_pools for i in attn_layers):
            new_ptrs = {i: (int(k_pools[i].data_ptr()), int(v_pools[i].data_ptr())) for i in attn_layers}
            if new_ptrs != self._tree.get("pool_ptrs"):
                for i in attn_layers:
                    self._tree["k_pools"][i] = k_pools[i]
                    self._tree["v_pools"][i] = v_pools[i]
                self._tree["using_arena_pools"] = True
                self._tree["pool_ptrs"] = new_ptrs
                for key in [k for k in self.graphs if k[0] in ("tree", "mtree")]:
                    del self.graphs[key]
                for key in [k for k in self.failed if k[0] in ("tree", "mtree")]:
                    self.failed.discard(key)

    def _tree_buffers(self, arena=None, need_emb: bool = False) -> dict:
        """Lazily allocate static device & pinned-host staging buffers for `("tree", T)` / `("mtree", T)` graphs.

        Never called when `--prefix-tree` is OFF (0 extra HBM bytes on default path).
        """
        if arena is not None:
            self._tree_arena = arena
        arena_use = self._tree_arena
        if self._tree is not None:
            if arena_use is not None:
                self.attach_tree_arena(arena_use)
            if need_emb and self._tree["tree_emb"] is None:
                self._tree["tree_emb"] = torch.zeros(
                    self._tree["T_max"], self.bb.config.hidden_size, device=self.device, dtype=self.dtype
                )
            return self._tree

        bb, dev, dt = self.bb, self.device, self.dtype
        T_max = max(self._tree_ladder)
        C_max = _tree_chunks_cap(T_max)
        pin = dev.type == "cuda"
        odt = torch.float32 if bb.float32_residual else dt
        hd = bb.config.head_dim

        k_pools_in = (getattr(arena_use, "k_pools", None) or {}) if arena_use is not None else {}
        v_pools_in = (getattr(arena_use, "v_pools", None) or {}) if arena_use is not None else {}
        attn_layers = [i for i in range(len(bb.layers)) if bb.layer_types[i] != "linear_attention"]
        has_arena_pools = bool(attn_layers) and all(i in k_pools_in and i in v_pools_in for i in attn_layers)

        # 1D staging buffers for pos3 / ranges / src / gdn_chunks guarantee contiguous (K, T) views at ANY rung T <= T_max!
        tb: dict = {
            "T_max": T_max,
            "C_max": C_max,
            "tree_ids": torch.zeros(T_max, dtype=torch.long, device=dev),
            "tree_emb": (
                torch.zeros(T_max, bb.config.hidden_size, device=dev, dtype=dt)
                if (need_emb or self.media)
                else None
            ),
            "tree_pos3": torch.zeros(3 * T_max, dtype=torch.long, device=dev),
            "tree_ranges": torch.zeros(TREE_SPAN_ROWS * T_max, dtype=torch.int32, device=dev),
            "tree_page_table": torch.zeros(TREE_MAX_PAGES, dtype=torch.int32, device=dev),
            "tree_kv_write_idx": torch.zeros(T_max, dtype=torch.long, device=dev),
            "tree_reads": torch.zeros(TREE_MAX_READS, dtype=torch.long, device=dev),
            "tree_src": torch.full((3 * T_max,), -1, dtype=torch.int32, device=dev),
            # TensorCore chunked gdn.flat static descriptors (used on CUDA inside captured graphs).
            "gdn_cu": torch.zeros(TREE_TOTAL_SLOTS + 1, dtype=torch.int32, device=dev),
            "gdn_chunks": torch.zeros(2 * C_max, dtype=torch.int32, device=dev),
            "gdn_h0": torch.zeros(TREE_TOTAL_SLOTS - TREE_FLAT_LEVELS[0], dtype=torch.int32, device=dev),
            "gdn_resume_idx": torch.full((TREE_FLAT_LEVELS[0],), TREE_MAX_RESUMES, dtype=torch.int32, device=dev),
            # Per-level static descriptors (used on CPU reference fallback).
            "lvl_cu": torch.zeros(TREE_MAX_LEVELS, TREE_MAX_SLOTS + 1, dtype=torch.int32, device=dev),
            "lvl_pos_starts": torch.zeros(TREE_MAX_LEVELS, TREE_MAX_SLOTS, dtype=torch.int32, device=dev),
            "lvl_parent_slots": torch.full((TREE_MAX_LEVELS, TREE_MAX_SLOTS), -1, dtype=torch.int32, device=dev),
            "lvl_write_slots": torch.full((TREE_MAX_LEVELS, TREE_MAX_SLOTS), -1, dtype=torch.int32, device=dev),
            "lvl_n_slots": torch.zeros(TREE_MAX_LEVELS, dtype=torch.int32, device=dev),
            "snap_state_idx": torch.zeros(TREE_MAX_SNAPS, dtype=torch.long, device=dev),
            "snap_conv_idx": torch.full((4 * TREE_MAX_SNAPS,), -1, dtype=torch.long, device=dev),
            "tree_out": torch.zeros(TREE_MAX_READS, bb.config.hidden_size, device=dev, dtype=odt),
            # Shared single-layer scratch buffers (allocated lazily on CPU only; CUDA gdn.flat uses graph pool).
            "h_buf": None,
            "gdn_o_buf": None,
            # Compact per-layer resume & snapshot buffers (TREE_MAX_RESUMES=16, TREE_MAX_SNAPS=16).
            "h_resume": {},
            "conv_saved": {},
            "snap_buf": {},
            "snap_conv_out": {},
            "k_pools": {},
            "v_pools": {},
            "using_arena_pools": has_arena_pools,
            "pool_ptrs": {},
            # Host staging mirrors (pinned on CUDA for async non_blocking=True H2D copy).
            "host_ids": torch.zeros(T_max, dtype=torch.long, pin_memory=pin),
            "host_pos3": torch.zeros(3 * T_max, dtype=torch.long, pin_memory=pin),
            "host_ranges": torch.zeros(TREE_SPAN_ROWS * T_max, dtype=torch.int32, pin_memory=pin),
            "host_page_table": torch.zeros(TREE_MAX_PAGES, dtype=torch.int32, pin_memory=pin),
            "host_kv_write_idx": torch.zeros(T_max, dtype=torch.long, pin_memory=pin),
            "host_reads": torch.zeros(TREE_MAX_READS, dtype=torch.long, pin_memory=pin),
            "host_src": torch.full((3 * T_max,), -1, dtype=torch.int32, pin_memory=pin),
            "host_gdn_cu": torch.zeros(TREE_TOTAL_SLOTS + 1, dtype=torch.int32, pin_memory=pin),
            "host_gdn_chunks": torch.zeros(2 * C_max, dtype=torch.int32, pin_memory=pin),
            "host_gdn_h0": torch.zeros(TREE_TOTAL_SLOTS - TREE_FLAT_LEVELS[0], dtype=torch.int32, pin_memory=pin),
            "host_gdn_resume_idx": torch.full((TREE_FLAT_LEVELS[0],), TREE_MAX_RESUMES, dtype=torch.int32, pin_memory=pin),
            "host_lvl_cu": torch.zeros(TREE_MAX_LEVELS, TREE_MAX_SLOTS + 1, dtype=torch.int32, pin_memory=pin),
            "host_lvl_pos_starts": torch.zeros(TREE_MAX_LEVELS, TREE_MAX_SLOTS, dtype=torch.int32, pin_memory=pin),
            "host_lvl_parent_slots": torch.full(
                (TREE_MAX_LEVELS, TREE_MAX_SLOTS), -1, dtype=torch.int32, pin_memory=pin
            ),
            "host_lvl_write_slots": torch.full(
                (TREE_MAX_LEVELS, TREE_MAX_SLOTS), -1, dtype=torch.int32, pin_memory=pin
            ),
            "host_lvl_n_slots": torch.zeros(TREE_MAX_LEVELS, dtype=torch.int32, pin_memory=pin),
            "host_snap_state_idx": torch.zeros(TREE_MAX_SNAPS, dtype=torch.long, pin_memory=pin),
            "host_snap_conv_idx": torch.full((4 * TREE_MAX_SNAPS,), -1, dtype=torch.long, pin_memory=pin),
        }

        for i, layer in enumerate(bb.layers):
            if bb.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
                cd = 2 * kd + vd
                # Last row (index TREE_MAX_RESUMES) stays strictly zero for non-resumed level-0 roots.
                tb["h_resume"][i] = torch.zeros(
                    TREE_MAX_RESUMES + 1, nv, m.head_k_dim, m.head_v_dim, device=dev, dtype=torch.float32
                )
                tb["conv_saved"][i] = torch.zeros(4 * TREE_MAX_RESUMES + 1, cd, device=dev, dtype=dt)
                tb["snap_buf"][i] = torch.zeros(
                    TREE_MAX_SNAPS, nv, m.head_k_dim, m.head_v_dim, device=dev, dtype=torch.float32
                )
                tb["snap_conv_out"][i] = torch.zeros(TREE_MAX_SNAPS, 4, cd, device=dev, dtype=dt)
            else:
                if has_arena_pools:
                    kp, vp = k_pools_in[i], v_pools_in[i]
                else:
                    nkv = bb._w[i]["heads"][1]
                    kp = torch.zeros((TREE_FALLBACK_PAGES + 1) * PAGE, nkv, hd, device=dev, dtype=dt)
                    vp = torch.zeros((TREE_FALLBACK_PAGES + 1) * PAGE, nkv, hd, device=dev, dtype=dt)
                tb["k_pools"][i] = kp
                tb["v_pools"][i] = vp
                tb["pool_ptrs"][i] = (int(kp.data_ptr()), int(vp.data_ptr()))

        self._tree = tb
        return tb

    def _gdn_tree_static(self, m, w, x, i: int, T: int):
        """Graph-safe TensorCore chunked GDN via `gdn.flat` (CUDA) or static `gdn_tree_level_static` (CPU)."""
        tb = self._tree
        kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
        cd = 2 * kd + vd
        p = mm(x, w["in"])
        z = p[:, cd : cd + vd]
        src_view = tb["tree_src"][: 3 * T].view(3, T)   # contiguous [3, T] stride (T, 1)

        if x.is_cuda:
            from ...kernels.fla.modules.norm.l2norm import l2norm_fwd
            from ...kernels.fla.utils.hardware import custom_device_ctx

            C = _tree_chunks_cap(T)
            chunks_view = tb["gdn_chunks"][: 2 * C].view(C, 2)
            fused = m.head_k_dim == 128
            with custom_device_ctx(x.device.index):
                a, beta = gdn.gates(p, nv)
                q, k, v = gdn.conv(
                    p, w["conv"], src_view, kd, vd,
                    saved=tb["conv_saved"][i], l2norm_heads=128 if fused else 0,
                )
                q = q.view(1, T, m.num_k_heads, m.head_k_dim)
                k = k.view(1, T, m.num_k_heads, m.head_k_dim)
                if not fused:
                    q, k = l2norm_fwd(q)[0], l2norm_fwd(k)[0]
                o, ht = gdn.flat(
                    q, k, v.view(1, T, nv, m.head_v_dim), a, beta, m.A_log, m.dt_bias,
                    tb["gdn_cu"], chunks_view, TREE_FLAT_LEVELS, tb["gdn_h0"],
                    resume=tb["h_resume"][i], resume_idx=tb["gdn_resume_idx"],
                )
            tb["snap_buf"][i].copy_(ht.index_select(0, tb["snap_state_idx"]))
            o_out = o.reshape(T, nv, m.head_v_dim)
        else:
            # Exact CPU reference path for unit tests without CUDA/Triton (reuses single shared h_buf & gdn_o_buf).
            w_conv = w["conv"].float()  # [cd, 4]
            x_c = p[:, :cd].float()
            saved_c = tb["conv_saved"][i].float()
            acc = x_c * w_conv[:, 3].unsqueeze(0)
            src_t = src_view.long()
            for j_tap in range(3):
                s = src_t[j_tap]
                in_live = (s >= 0) & (s < T)
                in_saved = s >= T
                xs_live = x_c.index_select(0, s.clamp(0, T - 1))
                xs_saved = saved_c.index_select(0, (s - T).clamp(0, saved_c.shape[0] - 1))
                xs = torch.where(in_saved[:, None], xs_saved, torch.where(in_live[:, None], xs_live, 0.0))
                acc = acc + xs * w_conv[:, 2 - j_tap].unsqueeze(0)
            y_conv = F.silu(acc).to(x.dtype)
            q3 = y_conv[:, :kd].view(T, m.num_k_heads, m.head_k_dim)
            k3 = y_conv[:, kd : 2 * kd].view(T, m.num_k_heads, m.head_k_dim)
            v3 = y_conv[:, 2 * kd : cd].view(T, nv, m.head_v_dim)
            q3 = F.normalize(q3.float(), dim=-1, eps=1e-6).to(x.dtype)
            k3 = F.normalize(k3.float(), dim=-1, eps=1e-6).to(x.dtype)
            beta_2d = torch.sigmoid(p[:, cd + vd : cd + vd + nv].float())
            a_raw = p[:, cd + vd + nv :].float()
            g_decay = -torch.exp(m.A_log.float()) * F.softplus(a_raw + m.dt_bias.float())

            if tb["h_buf"] is None or tb["h_buf"].shape[1:] != (nv, m.head_k_dim, m.head_v_dim):
                tb["h_buf"] = torch.zeros(
                    TREE_MAX_STATE_SLOTS, nv, m.head_k_dim, m.head_v_dim, device=x.device, dtype=torch.float32
                )
            if tb["gdn_o_buf"] is None or tb["gdn_o_buf"].shape[1:] != (nv, m.head_v_dim):
                tb["gdn_o_buf"] = torch.zeros(tb["T_max"], nv, m.head_v_dim, device=x.device, dtype=x.dtype)
            h_buf = tb["h_buf"]
            h_buf[TREE_MAX_INTERNAL:].copy_(tb["h_resume"][i][:TREE_MAX_RESUMES])
            o_buf = tb["gdn_o_buf"][:T]
            scale = m.head_k_dim ** -0.5
            for lvl in range(TREE_MAX_LEVELS):
                gdn_tree_level_static(
                    q3, k3, v3, g_decay, beta_2d, o_buf, h_buf,
                    tb["lvl_cu"][lvl],
                    tb["lvl_pos_starts"][lvl],
                    tb["lvl_parent_slots"][lvl],
                    tb["lvl_write_slots"][lvl],
                    scale=scale,
                )
            tb["snap_buf"][i].copy_(h_buf.index_select(0, tb["snap_state_idx"]))
            o_out = o_buf.reshape(T, nv, m.head_v_dim)

        # Static 4-tap convolution window extraction (no dynamic loops or .item()).
        c_idx = tb["snap_conv_idx"]
        p_rows = p[:, :cd].index_select(0, c_idx.clamp(0, T - 1))
        s_rows = tb["conv_saved"][i].index_select(0, (c_idx - T).clamp(0, tb["conv_saved"][i].shape[0] - 1))
        c_rows = torch.where((c_idx >= T)[:, None], s_rows, p_rows)
        c_rows = torch.where((c_idx >= 0)[:, None], c_rows, 0)
        tb["snap_conv_out"][i].copy_(c_rows.view(TREE_MAX_SNAPS, 4, cd))

        y = self.bb._gdn_out(o_out, z, m)
        return mm(y, w["out"])

    def _attn_tree_static(self, m, w, x, cos, sin, i: int, T: int, rows=None):
        """Graph-safe 4-span paged attention writing new K/V directly to static k_pool/v_pool via dump-page-0 safe index_copy_."""
        tb = self._tree
        ranges_view = tb["tree_ranges"][: TREE_SPAN_ROWS * T].view(TREE_SPAN_ROWS, T)   # contiguous [10, T] stride (T, 1)
        if rows is not None:
            q, gate, k, v = last_qkv(m, w, x, rows, cos, sin)
            kr = ranges_view.index_select(1, rows).contiguous()
        else:
            q, gate, k, v = self._qkv(m, w, x)
            q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
            kr = ranges_view

        k_pool = tb["k_pools"][i]
        v_pool = tb["v_pools"][i]
        o = attention_tree(
            q, k, v, kr, scale=m.scaling,
            k_pool=k_pool, v_pool=v_pool, page_table=tb["tree_page_table"], page_size=PAGE,
        )
        # Unused/cached/padded slots map to index 0 (dump page 0, eagerly committed at init) so cached pages are never touched.
        kv_w = tb["tree_kv_write_idx"][:T]
        k_pool.index_copy_(0, kv_w, k)
        v_pool.index_copy_(0, kv_w, v)
        return mm(gate_out(o, gate), w["o"])

    def _tree_body(self, T: int, media: bool = False):
        """Captured body for `("tree", T)` and `("mtree", T)` static prefix-tree CUDA graphs."""
        bb, lm = self.bb, self.lm
        tb = self._tree
        h = tb["tree_emb"][:T] if media else lm.embed_tokens(tb["tree_ids"][:T])
        pos3 = tb["tree_pos3"][: 3 * T].view(3, 1, T)
        cos, sin = lm.rotary_emb(h[None], pos3)
        cos, sin = cos[0], sin[0]
        reads = tb["tree_reads"]
        top = self._last_layer()
        use_last_rows = top >= 0 and TREE_MAX_READS < T
        h = bb.stream(h)
        n0 = bb.layers[0].input_layernorm
        x = rms(h, n0.weight, norm_eps(n0), bb.xdtype)
        for i, layer in enumerate(bb.layers):
            w = bb._w[i]
            if bb.layer_types[i] == "linear_attention":
                d = self._gdn_tree_static(layer.linear_attn, w, x, i, T)
            elif i == top and use_last_rows:
                d = self._attn_tree_static(layer.self_attn, w, x, cos, sin, i, T, rows=reads)
                h = h.index_select(0, reads)
            else:
                d = self._attn_tree_static(layer.self_attn, w, x, cos, sin, i, T)
            h, x = self._mlp(i, layer, w, h, d)
        tb["tree_out"].copy_(final_norm(lm.norm, h if use_last_rows else h.index_select(0, reads)))

    def _stage_tree_dummy(self, T: int) -> None:
        """Stage a valid single-sequence dummy tree input for warmup & CUDA-graph capture (writes only to dump page 0)."""
        tb = self._tree
        tb["tree_ids"][:T].zero_()
        if tb["tree_emb"] is not None:
            tb["tree_emb"][:T].zero_()
        tb["tree_pos3"][: 3 * T].zero_()
        tb["tree_ranges"][: TREE_SPAN_ROWS * T].zero_()
        tb["tree_page_table"].zero_()
        tb["tree_kv_write_idx"][:T].zero_()
        tb["tree_reads"].zero_()
        tb["tree_src"][: 3 * T].fill_(-1)
        # Valid gdn.flat layout: slot 0 covers [0, T), remaining slots empty at T, trailing chunks on empty slot S-1.
        C = _tree_chunks_cap(T)
        nch = -(-T // CHUNK)
        h_cu = tb["host_gdn_cu"].numpy()
        h_cu[0] = 0
        h_cu[1:] = T
        h_ch = tb["host_gdn_chunks"][: 2 * C].numpy().reshape(C, 2)
        h_ch[:nch, 0] = 0
        h_ch[:nch, 1] = np.arange(nch, dtype=np.int32)
        h_ch[nch:, 0] = TREE_TOTAL_SLOTS - 1
        h_ch[nch:, 1] = 0
        tb["gdn_cu"].copy_(tb["host_gdn_cu"])
        tb["gdn_chunks"][: 2 * C].copy_(tb["host_gdn_chunks"][: 2 * C])
        tb["gdn_h0"].zero_()
        tb["gdn_resume_idx"].fill_(TREE_MAX_RESUMES)
        tb["lvl_cu"].zero_()
        tb["lvl_pos_starts"].zero_()
        tb["lvl_parent_slots"].fill_(-1)
        tb["lvl_write_slots"].fill_(-1)
        tb["lvl_n_slots"].zero_()
        tb["snap_state_idx"].zero_()
        tb["snap_conv_idx"].fill_(-1)

    @torch.inference_mode()
    def capture_tree_rung(self, T: int, media: bool = False, arena=None) -> bool:
        """Capture one static prefix-tree CUDA graph `("tree", T)` or `("mtree", T)`."""
        key = ("mtree" if media else "tree", int(T))
        if key in self.graphs:
            return True
        if key in self.failed:
            return False
        if self.bb.midloop is not None or self.device.type != "cuda":
            return False
        if int(T) > max(self._tree_ladder):
            return False
        self._tree_buffers(arena=arena, need_emb=media)
        body = lambda: self._tree_body(int(T), media=media)
        try:
            self._stage_tree_dummy(int(T))
            torch.cuda.synchronize()
            body()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool, capture_error_mode=capture_mode()):
                body()
            torch.cuda.synchronize()
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            log.warning("CUDA graph %s not captured (%s: %s); that shape runs eagerly", key, type(exc).__name__,
                        str(exc)[:200])
            self.failed.add(key)
            torch.cuda.empty_cache()
            return False
        self.graphs[key] = g
        return True

    def capture_tree(self, ladder=TREE_LADDER, max_tokens: int | None = None, arena=None,
                     media: bool | None = None, log_fn=None) -> None:
        """Register and capture static 3/4-span paged tree graphs (called ONLY when --prefix-tree is on)."""
        self._tree_ladder = tuple(ladder)
        self._tree_ready = True
        if arena is not None:
            self.attach_tree_arena(arena)
        if self.bb.midloop is not None or self.device.type != "cuda":
            return
        rungs = [T for T in sorted(self._tree_ladder, reverse=True) if max_tokens is None or T <= max_tokens]
        if not rungs:
            return
        t0 = time.perf_counter()
        do_media = self.media if media is None else bool(media)
        n_ok = 0
        for T in rungs:
            if self.capture_tree_rung(T, media=False, arena=arena):
                n_ok += 1
            if do_media and self.capture_tree_rung(T, media=True, arena=arena):
                n_ok += 1
        (log_fn or log.info)(f"captured {n_ok} prefix-tree graphs in {time.perf_counter() - t0:.1f}s")

    def warm_tree(self) -> None:
        """The prefix tree's attention with span 0 live as well as paged, for the kernel bundles (the backbone's
        `warm_counts`): the graphs page span 0, and a round no graph takes (more reads, slots or levels than they hold)
        keeps it live when nothing in it resumes from the cache. One form each: no count of a round specializes it."""
        tb = self._tree
        if tb is None:
            return
        done = set()
        for i, kp in tb["k_pools"].items():
            nh, nkv = self.bb._w[i]["heads"]
            if (nh, nkv, kp.shape[-1], kp.dtype) in done:
                continue
            done.add((nh, nkv, kp.shape[-1], kp.dtype))
            q, kv = kp.new_zeros((1, nh, kp.shape[-1])), kp.new_zeros((1, nkv, kp.shape[-1]))
            ranges = torch.zeros((TREE_SPAN_ROWS, 1), dtype=torch.int32, device=kp.device)
            attention_tree(q, kv, kv, ranges, page_size=PAGE)
            attention_tree(q, kv, kv, ranges, k_pool=kp, v_pool=tb["v_pools"][i], page_table=tb["tree_page_table"][:1],
                           page_size=PAGE)

    def _stage_tree_host(
        self,
        plan,
        T: int,
        *,
        arena=None,
        resumes: dict | None = None,
        save_nodes=(),
        embeds=None,
    ) -> dict | None:
        """Stage a TreePlan into pinned host buffers and issue non-blocking H2D copies.

        Returns staging metadata for post-replay save extraction, or None if the plan exceeds static fallback capacity.
        """
        tb = self._tree_buffers(arena=arena, need_emb=embeds is not None)
        T_real = int(plan.packed_tokens)
        pg = int(plan.page_size)
        if pg != PAGE or T_real > T:
            return None

        # Pre-check GDN slot/empty-root layout BEFORE reserving any arena pages!
        prefix_levels = [lvl for lvl in plan.levels if not lvl.is_leaf_level]
        leaf_levels = [lvl for lvl in plan.levels if lvl.is_leaf_level]
        if len(prefix_levels) > len(TREE_FLAT_LEVELS) or len(leaf_levels) > 1:
            return None

        # Detect fully-cached L==0 internal nodes (e.g. start == len(prefix)).
        empty_internal = [nd for nd in plan.nodes if not nd.is_leaf and nd.stream_hi <= nd.stream_lo]
        promote_all_roots = False
        if empty_internal:
            # TensorCore gdn.flat requires monotonic cu and skips STORE_HT when T==0:
            # only all-empty-roots (no live L0 prefix tokens at all, children promoted cleanly to L0) fit gdn.flat;
            # mixed (L==0, L>0) batches fall back cleanly to eager forward_tree -> gdn_tree_forward.
            all_roots_empty = (
                bool(prefix_levels)
                and all(plan.nodes[nid].stream_hi <= plan.nodes[nid].stream_lo for nid in prefix_levels[0].node_ids)
                and len(prefix_levels) == 1
                and len(leaf_levels) == 1
                and len(leaf_levels[0].node_ids) <= TREE_FLAT_LEVELS[0]
            )
            if not all_roots_empty:
                return None
            promote_all_roots = True

        # Check per-level static capacities for gdn.flat.
        if not promote_all_roots:
            for k_lvl, lvl in enumerate(prefix_levels):
                if len(lvl.node_ids) > TREE_FLAT_LEVELS[k_lvl]:
                    return None
            if leaf_levels and len(leaf_levels[0].node_ids) > TREE_MAX_SLOTS - 2:
                return None

        resume_items = [(nid, entry, st) for nid, (entry, st) in (resumes or {}).items()]
        # Deduplicate root nodes resuming from the same cached (entry, pos) so shared-rubric warm bursts
        # stage the GDN state and conv window once and fit up to TREE_FLAT_LEVELS[0] (32) docs per replay.
        unique_resumes: list[tuple[object, int]] = []
        resume_key_to_idx: dict[tuple[object, int], int] = {}
        resume_by_nid = {}
        resume_slot_of: dict[int, int] = {}
        resume_idx_of: dict[int, int] = {}
        for nid, entry, st in resume_items:
            st_i = int(st)
            resume_by_nid[nid] = (entry, st_i)
            rk = getattr(entry, "_radix_key", None)
            rkey = (id(entry) if rk is None else rk, st_i)
            r_i = resume_key_to_idx.get(rkey)
            if r_i is None:
                r_i = len(unique_resumes)
                if r_i >= TREE_MAX_RESUMES:
                    return None
                resume_key_to_idx[rkey] = r_i
                unique_resumes.append((entry, st_i))
            resume_idx_of[nid] = r_i
            resume_slot_of[nid] = TREE_MAX_INTERNAL + r_i

        # Compute physical write pages for any save_nodes BEFORE graph.replay().
        using_arena = bool(tb["using_arena_pools"])
        pt_np = np.asarray(plan.page_table, dtype=np.int32)
        # B3: Guard fallback pool & arena bounds BEFORE any copy or allocation.
        if pt_np.size > 0:
            max_pt = int(pt_np.max())
            if not using_arena and max_pt > TREE_FALLBACK_PAGES:
                return None
            if using_arena and arena is not None and max_pt > getattr(arena, "max_pages", 0):
                return None
        next_fb_pg = (int(pt_np.max()) + 1) if pt_np.size > 0 else 1
        span_write_pages: dict[tuple[int, int], list[int]] = {}
        reserved_this_round: list[int] = []
        save_meta: list[dict] = []

        def _rollback_pages(pgs_to_return: list[int]) -> None:
            if not pgs_to_return or not using_arena or arena is None:
                return
            if hasattr(arena, "release_reserved_pages"):
                arena.release_reserved_pages(pgs_to_return)
            else:
                for p_id in reversed(pgs_to_return):
                    if p_id > 0:
                        arena.free_pages.append(p_id)

        in_flight: list[int] = []
        try:
            # B4: Process save_nodes in topological order (ancestors before descendants), rolling back partial allocations.
            ordered_saves = sorted(save_nodes, key=lambda nid: (plan.nodes[nid].depth, nid))
            for nid in ordered_saves:
                if len(save_meta) >= TREE_MAX_SNAPS:
                    break
                nd = plan.nodes[nid]
                chain_spans: list[tuple[int, int]] = []
                cur = nd
                res_entry = None
                while True:
                    if cur.stream_hi > cur.stream_lo:
                        chain_spans.append((cur.stream_lo, cur.stream_hi))
                    if cur.parent_id >= 0:
                        cur = plan.nodes[cur.parent_id]
                    else:
                        res_entry = resume_by_nid.get(cur.node_id)
                        break
                chain_spans.reverse()
                end_pos = int(nd.pos_start + (nd.stream_hi - nd.stream_lo))
                live_len = sum(hi - lo for lo, hi in chain_spans)
                # Require every span in the chain to be page-aligned (rejects overlapping non-aligned multi-save writes).
                if live_len <= 0 or end_pos % pg != 0 or not all((hi - lo) % pg == 0 for lo, hi in chain_spans):
                    continue

                node_live_pages: list[int] = []
                span_allocs: list[tuple[int, int, list[int]]] = []
                newly_alloc: list[tuple[tuple[int, int], list[int]]] = []
                in_flight = []
                alloc_failed = False
                fallback_overflow = False
                for lo, hi in chain_spans:
                    key_sp = (lo, hi)
                    if key_sp not in span_write_pages:
                        n_pg = (hi - lo) // pg
                        if using_arena and arena is not None:
                            pgs = arena.reserve_pages(n_pg)
                            if pgs is None:
                                alloc_failed = True
                                break
                        else:
                            if next_fb_pg + n_pg - 1 > TREE_FALLBACK_PAGES:
                                fallback_overflow = True
                                break
                            pgs = list(range(next_fb_pg, next_fb_pg + n_pg))
                            next_fb_pg += n_pg
                        span_write_pages[key_sp] = pgs
                        newly_alloc.append((key_sp, pgs))
                        in_flight.extend(pgs)
                    pgs = span_write_pages[key_sp]
                    span_allocs.append((lo, hi, pgs))
                    node_live_pages.extend(pgs)

                if alloc_failed or fallback_overflow:
                    # Roll back every span newly allocated for this failed save node!
                    rb: list[int] = []
                    for key_sp, pgs in newly_alloc:
                        span_write_pages.pop(key_sp, None)
                        rb.extend(pgs)
                    in_flight = []
                    _rollback_pages(rb)
                    if fallback_overflow:
                        to_rb = reserved_this_round
                        reserved_this_round = []
                        _rollback_pages(to_rb)
                        return None
                    continue

                reserved_this_round.extend(in_flight)
                in_flight = []
                res_pages = (
                    list(res_entry[0].kv["pages"][: int(res_entry[1]) // pg])
                    if (res_entry is not None and isinstance(res_entry[0].kv, dict) and "pages" in res_entry[0].kv)
                    else []
                )
                save_meta.append({
                    "nid": nid,
                    "end_pos": end_pos,
                    "state_slot": int(nd.write_state_slot),
                    "res_entry": res_entry,
                    "res_pages": res_pages,
                    "live_pages": node_live_pages,
                    "spans": chain_spans,
                    "span_allocs": span_allocs,
                })

            # Map each TreeNode to its exact flat slot in `gdn.flat` (L0: 0..31, L1: 32..95, L2: 96..159, leaves: 160..414).
            # Build `gdn_cu`, `gdn_h0`, `gdn_resume_idx`, `gdn_chunks` for TensorCore chunked gdn.flat!
            C = _tree_chunks_cap(T)
            gdn_lens = np.zeros(TREE_TOTAL_SLOTS, dtype=np.int64)
            gdn_h0_arr = np.zeros(TREE_TOTAL_SLOTS - TREE_FLAT_LEVELS[0], dtype=np.int32)
            gdn_res_arr = np.full(TREE_FLAT_LEVELS[0], TREE_MAX_RESUMES, dtype=np.int32)
            node_to_gdn_slot: dict[int, int] = {}

            if promote_all_roots:
                # All roots are L==0 (fully cached prefix): promote leaves directly into L0 slots starting from resume[r]!
                for si, nid in enumerate(leaf_levels[0].node_ids):
                    nd = plan.nodes[nid]
                    node_to_gdn_slot[nid] = si
                    gdn_lens[si] = nd.stream_hi - nd.stream_lo
                    gdn_res_arr[si] = resume_idx_of.get(nd.parent_id, TREE_MAX_RESUMES)
                leaf_used = 0
            else:
                lvl_bases = [0, TREE_FLAT_LEVELS[0], TREE_FLAT_LEVELS[0] + TREE_FLAT_LEVELS[1]]
                for k_lvl, lvl in enumerate(prefix_levels):
                    base = lvl_bases[k_lvl]
                    for si, nid in enumerate(lvl.node_ids):
                        nd = plan.nodes[nid]
                        slot = base + si
                        node_to_gdn_slot[nid] = slot
                        gdn_lens[slot] = nd.stream_hi - nd.stream_lo
                        if k_lvl == 0:
                            gdn_res_arr[si] = resume_idx_of.get(nid, TREE_MAX_RESUMES)
                        else:
                            gdn_h0_arr[slot - TREE_FLAT_LEVELS[0]] = node_to_gdn_slot[nd.parent_id]
                leaf_used = 0
                if leaf_levels:
                    leaf_base = TREE_MAX_INTERNAL
                    for si, nid in enumerate(leaf_levels[0].node_ids):
                        nd = plan.nodes[nid]
                        slot = leaf_base + si
                        node_to_gdn_slot[nid] = slot
                        gdn_lens[slot] = nd.stream_hi - nd.stream_lo
                        gdn_h0_arr[slot - TREE_FLAT_LEVELS[0]] = node_to_gdn_slot[nd.parent_id]
                    leaf_used = len(leaf_levels[0].node_ids)

            if T_real < T:
                # Padding tail occupies the next leaf slot (strictly < TREE_TOTAL_SLOTS - 1 so last slot stays empty).
                pad_slot = TREE_MAX_INTERNAL + leaf_used
                gdn_lens[pad_slot] = T - T_real
                gdn_h0_arr[pad_slot - TREE_FLAT_LEVELS[0]] = 0

            gdn_nch = -(-gdn_lens // CHUNK)
            total_chunks = int(gdn_nch.sum())
            if total_chunks > C:
                to_rb = reserved_this_round
                reserved_this_round = []
                _rollback_pages(to_rb)
                return None

            if self.device.type == "cuda":
                self.staged.synchronize()

            h_ids = tb["host_ids"].numpy()
            h_pos3 = tb["host_pos3"][: 3 * T].numpy().reshape(3, T)
            h_ranges = tb["host_ranges"][: TREE_SPAN_ROWS * T].numpy().reshape(TREE_SPAN_ROWS, T)
            h_pt = tb["host_page_table"].numpy()
            h_kvw = tb["host_kv_write_idx"].numpy()
            h_reads = tb["host_reads"].numpy()
            h_src = tb["host_src"][: 3 * T].numpy().reshape(3, T)
            h_gdn_cu = tb["host_gdn_cu"].numpy()
            h_gdn_ch = tb["host_gdn_chunks"][: 2 * C].numpy().reshape(C, 2)
            h_gdn_h0 = tb["host_gdn_h0"].numpy()
            h_gdn_res = tb["host_gdn_resume_idx"].numpy()
            h_cu = tb["host_lvl_cu"].numpy()
            h_pstart = tb["host_lvl_pos_starts"].numpy()
            h_parent = tb["host_lvl_parent_slots"].numpy()
            h_write = tb["host_lvl_write_slots"].numpy()
            h_nslots = tb["host_lvl_n_slots"].numpy()
            h_sidx = tb["host_snap_state_idx"].numpy()
            h_scidx = tb["host_snap_conv_idx"].numpy()

            # Zero / reset padding regions cleanly.
            h_ids[:T] = 0
            h_ids[:T_real] = plan.input_ids
            h_pos3[:, :] = 0
            if plan.pos3 is not None:
                h_pos3[:, :T_real] = plan.pos3
            else:
                h_pos3[:, :T_real] = plan.positions[None, :]

            # Unified 5-span layout: Span 0 is ALWAYS paged (K_pool/V_pool), Spans 1..4 are live.
            # Uncached plans shift their [6 or 8, T_real] live ranges into Spans 1.. leaving Span 0 empty [0, 0).
            h_ranges[:, :] = 0
            kr_rows = int(plan.key_ranges.shape[0])
            if plan.has_cached_span0:
                h_ranges[:kr_rows, :T_real] = plan.key_ranges
            else:
                h_ranges[2 : 2 + kr_rows, :T_real] = plan.key_ranges

            h_pt[:] = 0
            if pt_np.size > 0:
                h_pt[: pt_np.size] = pt_np

            # KV write indices: default 0 (dump page 0!) so unused/cached/padded slots never fault or overwrite cached pages.
            h_kvw[:T] = 0
            for sm in save_meta:
                for lo, hi, pgs in sm["span_allocs"]:
                    for local_off in range(hi - lo):
                        phys_pg = pgs[local_off // pg]
                        h_kvw[lo + local_off] = phys_pg * pg + (local_off % pg)

            flat_reads = [pos for req_reads in plan.branch_read_pos for pos in req_reads]
            h_reads[:] = 0
            if flat_reads:
                h_reads[: len(flat_reads)] = flat_reads

            # Fill TensorCore gdn.flat staging arrays.
            h_gdn_cu[0] = 0
            h_gdn_cu[1:] = np.cumsum(gdn_lens)
            gdn_offsets = np.zeros(TREE_TOTAL_SLOTS + 1, dtype=np.int64)
            gdn_offsets[1:] = np.cumsum(gdn_nch)
            ch_slots = np.repeat(np.arange(TREE_TOTAL_SLOTS, dtype=np.int32), gdn_nch)
            h_gdn_ch[:total_chunks, 0] = ch_slots
            h_gdn_ch[:total_chunks, 1] = np.arange(total_chunks, dtype=np.int32) - gdn_offsets[:-1][ch_slots]
            h_gdn_ch[total_chunks:, 0] = TREE_TOTAL_SLOTS - 1   # empty last slot
            h_gdn_ch[total_chunks:, 1] = 0
            h_gdn_h0[:] = gdn_h0_arr
            h_gdn_res[:] = gdn_res_arr

            # Per-level static GDN descriptors (CPU fallback mirrors exact node_to_gdn_slot indices!).
            h_cu[:] = 0
            h_pstart[:] = 0
            h_parent[:] = -1
            h_write[:] = -1
            h_nslots[:] = 0
            for lvl_idx, lvl in enumerate(plan.levels):
                n_s = len(lvl.node_ids)
                h_nslots[lvl_idx] = n_s
                if n_s == 0:
                    continue
                cu_abs = lvl.cu_seqlens + lvl.stream_lo
                h_cu[lvl_idx, : n_s + 1] = cu_abs
                h_cu[lvl_idx, n_s + 1 :] = cu_abs[-1]
                for si, nid in enumerate(lvl.node_ids):
                    nd = plan.nodes[nid]
                    h_pstart[lvl_idx, si] = int(nd.pos_start)
                    if nd.parent_id >= 0 and nd.parent_id in node_to_gdn_slot:
                        h_parent[lvl_idx, si] = node_to_gdn_slot[nd.parent_id]
                    elif nd.parent_id >= 0 and nd.parent_id in resume_slot_of:
                        h_parent[lvl_idx, si] = resume_slot_of[nd.parent_id]
                    else:
                        h_parent[lvl_idx, si] = resume_slot_of.get(nid, -1)
                    h_write[lvl_idx, si] = -1 if nd.is_leaf else node_to_gdn_slot.get(nid, -1)

            # 4-tap causal conv1d predecessors across tree parent->child & resume boundaries (using rung length T!).
            nodes = plan.nodes

            def tail_predecessors(nid: int, k: int) -> list[int]:
                out = [-1] * k
                rem = k
                cur_id = nid
                while rem > 0 and cur_id >= 0:
                    nd_c = nodes[cur_id]
                    L_c = nd_c.stream_hi - nd_c.stream_lo
                    take = min(rem, L_c)
                    if take > 0:
                        for j in range(take):
                            out[rem - 1 - j] = nd_c.stream_hi - 1 - j
                        rem -= take
                    if rem == 0:
                        break
                    if nd_c.parent_id >= 0:
                        cur_id = nd_c.parent_id
                    else:
                        r_i = resume_idx_of.get(cur_id)
                        if r_i is not None:
                            _, st_r = unique_resumes[r_i]
                            avail = min(rem, min(4, st_r))
                            for j in range(avail):
                                out[rem - 1 - j] = T + 4 * r_i + 3 - j
                        break
                return out

            h_src[:, :] = -1
            for lvl in plan.levels:
                for nid in lvl.node_ids:
                    nd = nodes[nid]
                    lo, hi = nd.stream_lo, nd.stream_hi
                    L = hi - lo
                    if L <= 0:
                        continue
                    if nd.parent_id >= 0:
                        pre3 = tail_predecessors(nd.parent_id, 3)
                    elif nid in resume_idx_of:
                        r_i = resume_idx_of[nid]
                        _, st_r = unique_resumes[r_i]
                        pre3 = [T + 4 * r_i + 4 - d if d <= st_r else -1 for d in (3, 2, 1)]
                    else:
                        pre3 = [-1, -1, -1]
                    for d in (1, 2, 3):
                        if L > d:
                            h_src[d - 1, lo + d : hi] = np.arange(lo, hi - d, dtype=np.int32)
                        for u in range(min(L, d)):
                            h_src[d - 1, lo + u] = pre3[3 - (d - u)]

            # Save-node GDN state & conv extraction indices (indexed into `ht` / `h_buf` via `node_to_gdn_slot`).
            h_sidx[:] = 0
            h_scidx[:] = -1
            for s_pos, sm in enumerate(save_meta):
                h_sidx[s_pos] = node_to_gdn_slot.get(sm["nid"], 0)
                h_scidx[4 * s_pos : 4 * s_pos + 4] = tail_predecessors(sm["nid"], 4)

            # Async H2D copy into static device staging buffers (1D contiguous slices for pos3 / ranges / src / chunks).
            nb = self.device.type == "cuda"
            tb["tree_ids"][:T].copy_(tb["host_ids"][:T], non_blocking=nb)
            tb["tree_pos3"][: 3 * T].copy_(tb["host_pos3"][: 3 * T], non_blocking=nb)
            tb["tree_ranges"][: TREE_SPAN_ROWS * T].copy_(tb["host_ranges"][: TREE_SPAN_ROWS * T], non_blocking=nb)
            tb["tree_page_table"].copy_(tb["host_page_table"], non_blocking=nb)
            tb["tree_kv_write_idx"][:T].copy_(tb["host_kv_write_idx"][:T], non_blocking=nb)
            tb["tree_reads"].copy_(tb["host_reads"], non_blocking=nb)
            tb["tree_src"][: 3 * T].copy_(tb["host_src"][: 3 * T], non_blocking=nb)
            tb["gdn_cu"].copy_(tb["host_gdn_cu"], non_blocking=nb)
            tb["gdn_chunks"][: 2 * C].copy_(tb["host_gdn_chunks"][: 2 * C], non_blocking=nb)
            tb["gdn_h0"].copy_(tb["host_gdn_h0"], non_blocking=nb)
            tb["gdn_resume_idx"].copy_(tb["host_gdn_resume_idx"], non_blocking=nb)
            tb["lvl_cu"].copy_(tb["host_lvl_cu"], non_blocking=nb)
            tb["lvl_pos_starts"].copy_(tb["host_lvl_pos_starts"], non_blocking=nb)
            tb["lvl_parent_slots"].copy_(tb["host_lvl_parent_slots"], non_blocking=nb)
            tb["lvl_write_slots"].copy_(tb["host_lvl_write_slots"], non_blocking=nb)
            tb["lvl_n_slots"].copy_(tb["host_lvl_n_slots"], non_blocking=nb)
            tb["snap_state_idx"].copy_(tb["host_snap_state_idx"], non_blocking=nb)
            tb["snap_conv_idx"].copy_(tb["host_snap_conv_idx"], non_blocking=nb)
            if nb:
                self.staged.record()

            if embeds is not None:
                tb["tree_emb"][:T_real].copy_(embeds.to(device=self.device, dtype=self.dtype))
                if T_real < T:
                    tb["tree_emb"][T_real:T].zero_()

            # Stage resumed GDN states into compact per-layer `h_resume[i]`, conv windows, and (compat mode) KV pages.
            if resume_items:
                copies = _Copies()
                for r_i, (entry, st_pos) in enumerate(unique_resumes):
                    st = entry.states[st_pos]
                    for i in tb["h_resume"]:
                        copies.add(
                            tb["h_resume"][i][r_i],
                            st["S"][i].to(device=self.device, dtype=torch.float32).view_as(tb["h_resume"][i][r_i]),
                        )
                        conv_cat = torch.cat(st["conv"][i]).T.to(device=self.device, dtype=self.dtype)
                        copies.add(tb["conv_saved"][i][4 * r_i : 4 * r_i + 4], conv_cat)
                if not using_arena:
                    filled_pages: set[tuple[int, ...]] = set()
                    for nid, entry, st_pos in resume_items:
                        nd = plan.nodes[nid]
                        pkey = tuple(nd.cached_pages)
                        if pkey in filled_pages:
                            continue
                        filled_pages.add(pkey)
                        # Coalesce contiguous page runs into one slice copy per layer instead of one per 64-token page.
                        runs: list[tuple[int, int, int]] = []
                        for p_idx, phys_pg in enumerate(nd.cached_pages):
                            src_lo = p_idx * pg
                            src_hi = min(st_pos, src_lo + pg)
                            if src_hi <= src_lo:
                                break
                            dst_lo = phys_pg * pg
                            length = src_hi - src_lo
                            if runs and runs[-1][0] + runs[-1][2] == dst_lo and runs[-1][1] + runs[-1][2] == src_lo:
                                runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + length)
                            else:
                                runs.append((dst_lo, src_lo, length))
                        for i in tb["k_pools"]:
                            K0, V0 = entry.kv[i]
                            for dst_lo, src_lo, length in runs:
                                copies.add(tb["k_pools"][i][dst_lo : dst_lo + length], K0[src_lo : src_lo + length])
                                copies.add(tb["v_pools"][i][dst_lo : dst_lo + length], V0[src_lo : src_lo + length])
                copies.run()

            return {
                "total_reads": len(flat_reads),
                "save_meta": save_meta,
                "using_arena": using_arena,
                "reserved_this_round": reserved_this_round,
            }
        except BaseException:
            _rollback_pages(reserved_this_round + in_flight)
            raise

    def _extract_tree_saves(self, stage_info: dict) -> dict:
        """Read saved GDN states/conv windows and KV payloads after a static tree graph replay. A save's states and
        convolution windows are carved as a session save's (`_carve`), its keys and values (when they are not the
        arena's) laid out by `_views`, and the round's copies go in a few grouped ones (`_Copies`)."""
        tb = self._tree
        save_meta = stage_info["save_meta"]
        if not save_meta:
            return {}
        using_arena = stage_info["using_arena"]
        gdn_layers = list(tb["snap_buf"])
        # the convolution windows as [save, cd, 4] (oldest input first), so each third of a window is contiguous
        wins = {i: tb["snap_conv_out"][i][: len(save_meta)].transpose(1, 2).contiguous() for i in gdn_layers}
        copies = _Copies()
        saved_out: dict[int, dict] = {}
        for s_pos, sm in enumerate(save_meta):
            nid = sm["nid"]
            end_pos = sm["end_pos"]
            srcs = [tb["snap_buf"][i][s_pos] for i in gdn_layers]
            for i in gdn_layers:
                kd = self.bb.layers[i].linear_attn.key_dim
                win = wins[i][s_pos]
                srcs += [win[:kd], win[kd: 2 * kd], win[2 * kd:]]
            it = iter(_carve(self.device, srcs, _blocks(srcs), copies))
            st_S = {i: next(it) for i in gdn_layers}
            st_conv = {i: [next(it) for _ in range(3)] for i in gdn_layers}
            if using_arena:
                kv = {"pages": list(sm["res_pages"]) + list(sm["live_pages"])}
            else:
                parts = []   # per layer, keys then values: their pieces in position order
                res_entry = sm["res_entry"]
                for i in tb["k_pools"]:
                    k_parts, v_parts = [], []
                    if res_entry is not None:
                        entry, st_r = res_entry
                        K0, V0 = entry.kv[i]
                        k_parts.append(K0[:st_r])
                        v_parts.append(V0[:st_r])
                    kp, vp = tb["k_pools"][i], tb["v_pools"][i]
                    for phys_pg in sm["live_pages"]:
                        k_parts.append(kp[phys_pg * PAGE : (phys_pg + 1) * PAGE])
                        v_parts.append(vp[phys_pg * PAGE : (phys_pg + 1) * PAGE])
                    parts += [k_parts, v_parts]
                specs = [((sum(x.shape[0] for x in ps), *ps[0].shape[1:]), ps[0].dtype) for ps in parts]
                dsts = _views(self.device, specs, [[n] for n in range(len(specs))])
                for dst, ps in zip(dsts, parts):
                    at = 0
                    for x in ps:
                        copies.add(dst[at: at + x.shape[0]], x)
                        at += x.shape[0]
                kv = {i: (dsts[2 * n], dsts[2 * n + 1]) for n, i in enumerate(tb["k_pools"])}
            saved_out[nid] = {
                "pos": end_pos,
                "states": {end_pos: {"S": st_S, "conv": st_conv}},
                "kv": kv,
            }
            if using_arena:
                saved_out[nid]["_reserved_round_pages"] = list(stage_info.get("reserved_this_round", ()))
        copies.run()
        return saved_out

    def _tree_fits_graph(self, plan, resumes=None, save_nodes=()) -> int | None:
        """Return the smallest TREE_LADDER rung that fits `plan`, or None to fall back to eager `forward_tree`."""
        if self.bb.midloop is not None:
            return None
        if getattr(plan, "attention", "causal") != "causal":
            return None
        if int(plan.page_size) != PAGE:
            return None
        T_real = int(plan.packed_tokens)
        T = _rung(self._tree_ladder, T_real)
        if T is None:
            return None
        if len(plan.levels) > TREE_MAX_LEVELS:
            return None
        prefix_levels = [lvl for lvl in plan.levels if not lvl.is_leaf_level]
        leaf_levels = [lvl for lvl in plan.levels if lvl.is_leaf_level]
        if len(prefix_levels) > len(TREE_FLAT_LEVELS) or len(leaf_levels) > 1:
            return None
        for k_lvl, lvl in enumerate(prefix_levels):
            if len(lvl.node_ids) > TREE_FLAT_LEVELS[k_lvl]:
                return None
        if leaf_levels and len(leaf_levels[0].node_ids) > TREE_MAX_SLOTS - 2:
            return None
        if int(plan.num_state_slots) > TREE_MAX_INTERNAL:
            return None
        if resumes:
            unique_keys = {
                (id(e) if getattr(e, "_radix_key", None) is None else getattr(e, "_radix_key"), int(st))
                for e, st in resumes.values()
            }
            if len(unique_keys) > TREE_MAX_RESUMES:
                return None
        if int(plan.page_table.size) > TREE_MAX_PAGES:
            return None
        total_reads = sum(len(r) for r in plan.branch_read_pos)
        if total_reads > TREE_MAX_READS:
            return None
        kr_rows = int(plan.key_ranges.shape[0])
        if kr_rows > TREE_SPAN_ROWS or (not plan.has_cached_span0 and kr_rows > TREE_SPAN_ROWS - 2):
            return None
        return T

    @torch.inference_mode()
    def run_tree(self, plan, arena=None, resumes=None, save_nodes=(), embeds=None, lazy: bool = True):
        """Execute a TreePlan via static `("tree", T)` / `("mtree", T)` CUDA graph, falling back cleanly to eager;
        `tree_way` says which ran ("graph" or "packed")."""
        self.tree_way = "packed"
        T = self._tree_fits_graph(plan, resumes=resumes, save_nodes=save_nodes)
        media = embeds is not None
        key = ("mtree" if media else "tree", T) if T is not None else None
        if T is None or self.device.type != "cuda":
            return self.bb.forward_tree(
                plan, resumes=resumes, save_nodes=save_nodes, inputs_embeds=embeds, arena=arena
            )
        self._tree_buffers(arena=arena, need_emb=media)
        if key not in self.graphs:
            if not (lazy and self.capture_tree_rung(T, media=media, arena=arena)):
                return self.bb.forward_tree(
                    plan, resumes=resumes, save_nodes=save_nodes, inputs_embeds=embeds, arena=arena
                )
        stage_info = self._stage_tree_host(
            plan, T, arena=arena, resumes=resumes, save_nodes=save_nodes, embeds=embeds
        )
        if stage_info is None:
            return self.bb.forward_tree(
                plan, resumes=resumes, save_nodes=save_nodes, inputs_embeds=embeds, arena=arena
            )
        try:
            self.graphs[key].replay()
            self.tree_way = "graph"
            hidden = self._tree["tree_out"][: stage_info["total_reads"]].clone()
            saved_out = self._extract_tree_saves(stage_info)
            return hidden, saved_out
        except BaseException:
            reserved = stage_info.get("reserved_this_round")
            if reserved and stage_info.get("using_arena") and arena is not None:
                if hasattr(arena, "release_reserved_pages"):
                    arena.release_reserved_pages(reserved)
            raise

    def stage_tree(self, plan):
        """Stage picklable breadth-first TreePlan metadata ([6/8, T] spans, concatenated page_table, M-RoPE pos3)."""
        dev = self.device
        return {
            "input_ids": torch.as_tensor(plan.input_ids, dtype=torch.long, device=dev),
            "positions": torch.as_tensor(plan.positions, dtype=torch.long, device=dev),
            "pos3": None if plan.pos3 is None else torch.as_tensor(plan.pos3, dtype=torch.long, device=dev),
            "key_ranges": torch.as_tensor(plan.key_ranges, dtype=torch.int32, device=dev),
            "page_table": torch.as_tensor(plan.page_table, dtype=torch.int32, device=dev),
            "has_cached_span0": bool(plan.has_cached_span0),
            "levels": plan.levels,
            "branch_read_pos": plan.branch_read_pos,
        }

# SPDX-License-Identifier: Apache-2.0
