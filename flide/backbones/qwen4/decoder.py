"""Packed forward for Qwen4 decoders (qwen4, qwen4_text).

Qwen4 keeps Qwen3.5's Gated DeltaNet layers and gated attention, and changes two things around them.

The residual stream is four streams (hyper-connections). Before each attention or MLP block a gated residual reads
them: each stream RMS-normed on its own (weight 1 + w), a low-rank sigmoid gate per channel, the gated streams'
mean as the block's input; the block's output goes back into every stream scaled by 2 sigmoid(.) weights of its own.
After the last layer one more gated residual (without the injection) mixes the streams into the hidden state the
head reads; there is no final norm. Every step is per token, so a tree runs these as a flat stream does.

The full-attention layers are Qwen Sparse Attention: an indexer groups the keys a query sees, four at a time in
order, scores the groups and keeps the 512 best (2048 tokens) and the incomplete group at the end; the attention
reads only those. A branch's query sees its prefix and its own branch, as the same text run alone would, so the
groups and the choice are the ones that run gives. A query that sees at most 2051 keys has at most 512 whole groups,
all kept: QSA is causal attention there, and this backbone runs it as the Qwen3.5 layers do. A query that sees more
gets its groups scored and chosen here (qsa_select) and attends over the chosen keys alone (sparse_attention).

Block attention (Plan.attention "blocks", for checkpoints trained with it) moves only where a query's keys end: a
prefix query sees the whole prefix and a branch query its whole sequence, both ways (ops.last_seen, from the key
ranges the packing writes). The indexer keeps its rule over those keys, so a row within 2051 tokens reads the plain
block-bidirectional mask and a longer one the best groups of what it sees; the Gated DeltaNet layers stay causal.

The mixture-of-experts checkpoints (qwen4_moe) add three things. Their layers' feed-forward is Qwen3.5's mixture of
experts (kernels/moe.py). Gated DeltaNet's output gate is a sigmoid. And one layer (`ple_layer_ids`) adds hashed
n-gram features to every stream before it reads them (PLE): each token's 2-grams and 3-grams of token ids, cut at an
end-of-text token, hashed into 16 rows of a 160M-row table (41 GB in bfloat16, kept in host memory, 16 rows a token
read), projected and gated by the streams, plus a depthwise convolution over the token and its 3rd, 6th and 9th
predecessors. Both look back along the token's own sequence (its prefix, then its branch), so a branch reads what the
same text run alone reads (prev_rows).
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from ... import settings
from ...formats.base import FINAL
from ...kernels import attention as attn_kernel
from ...kernels.fp8 import mm
from ..base import norm_eps
from ..pack import PackedBatch
from ..qwen35.decoder import Qwen35
from ..qwen35.ops import ffn, qk_norm_rope
from ..qwen35.ops import gate as gate_out
from .ops import _rms, _rope, gated_residual, inject, last_seen, ngram_ids, ple, prev_rows  # noqa: F401
from .ops import stack_projections
from ..load import checkpoint_files


def qsa_select(idx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, b: PackedBatch, start: int):
    """The QSA indexer (transformers' Qwen4TextQSAIndexer) for the queries whose last key is at position `start` or
    later: their rows [m] and, per query, the stream rows of the keys it keeps [m, budget + ratio - 1] (-1 past the
    end). A query's keys are its sequence (the prefix, then its branch for a branch query) up to its last key (itself;
    under block attention its block's end, ops.last_seen); they go in groups of `ratio` from the start, each group's
    key the mean of its raw indexer keys, normed and rotated at the group's first position; the groups score sum over
    heads of relu(q . key) / sqrt(D), the best `block_topk` whole groups are kept and the incomplete group at the end.
    None when no query is that far."""
    seen = last_seen(*b.key_ranges.T)
    rows = torch.nonzero(seen >= start).flatten()
    if rows.numel() == 0:
        return None
    r, top, D, nh = idx.flide_qsa   # from the config at load (Qwen4.__init__): transformers renames its attributes
    qk = mm(x, idx.index_qk_proj.weight)
    kraw = qk[:, nh * D: (nh + 1) * D]
    q = _rope(_rms(qk.index_select(0, rows)[:, : nh * D].reshape(-1, nh, D), idx.q_layernorm),
              cos.index_select(0, rows), sin.index_select(0, rows))
    width = top * r + r - 1
    sel = torch.full((rows.numel(), width), -1, dtype=torch.long, device=x.device)
    h_last = seen.index_select(0, rows).tolist()
    h_job = b.job.index_select(0, rows).tolist()
    h_br = b.branch.index_select(0, rows).tolist()
    h_rng = b.key_ranges.index_select(0, rows).tolist()
    groups: dict = {}
    for n, key in enumerate(zip(h_job, h_br)):
        groups.setdefault(key, []).append(n)
    dev = x.device
    for (_, br), members in groups.items():
        last = max(h_last[n] for n in members) + 1
        lo1, hi1, lo2, _ = h_rng[members[0]]
        if br < 0:
            seq = torch.arange(lo1, lo1 + last, device=dev)
        else:
            P = hi1 - lo1
            seq = torch.cat([torch.arange(lo1, hi1, device=dev), torch.arange(lo2, lo2 + last - P, device=dev)])
        nb = last // r
        g = kraw.index_select(0, seq[: nb * r]).view(nb, r, D).float().mean(1).to(kraw.dtype)
        first = seq[: nb * r: r]
        g = _rope(_rms(g, idx.k_layernorm), cos.index_select(0, first), sin.index_select(0, first)).float()
        m_idx = torch.tensor(members, device=dev)
        p = seen.index_select(0, rows.index_select(0, m_idx)).long()
        step = max(1, (1 << 25) // (nh * nb))
        for a in range(0, len(members), step):
            qa, pa = q[m_idx[a: a + step]].float(), p[a: a + step]
            s = torch.einsum("mhd,nd->mhn", qa, g).relu().sum(1) / math.sqrt(D)
            whole = (pa + 1) // r
            s = s.masked_fill(torch.arange(nb, device=dev)[None] >= whole[:, None], float("-inf"))
            blocks = s.topk(top, dim=-1).indices.sort(dim=-1).values
            keep = (blocks[:, :, None] * r + torch.arange(r, device=dev)).flatten(1)
            tail = whole[:, None] * r + torch.arange(r - 1, device=dev)
            tail_ok = tail <= pa[:, None]
            at = torch.cat([seq.index_select(0, keep.flatten()).view(keep.shape),
                            torch.where(tail_ok, seq.index_select(0, tail.clamp(max=last - 1).flatten()).view(
                                tail.shape), -1)], dim=1)
            sel[m_idx[a: a + step]] = at
    return rows, sel


def sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, sel: torch.Tensor,
                     b: PackedBatch, scale: float):
    """Attention of the far queries q [m, heads, D] (stream rows `rows`) each over its own kept key rows sel [m, S]
    (-1 none) of k, v [T, kv, D]: per sequence, its keys in order and a mask of what each query keeps, through torch's
    scaled_dot_product_attention (query head h reads key head h // (heads / kv), as transformers' repeat_kv)."""
    out = torch.empty_like(q)
    pos = last_seen(*b.key_ranges.index_select(0, rows).T).tolist()   # each query's last key
    keys = list(zip(b.job.index_select(0, rows).tolist(), b.branch.index_select(0, rows).tolist()))
    rng = b.key_ranges.index_select(0, rows).tolist()
    groups: dict = {}
    for n, key in enumerate(keys):
        groups.setdefault(key, []).append(n)
    dev = q.device
    inv = torch.full((k.shape[0],), -1, dtype=torch.long, device=dev)
    for (_, br), members in groups.items():
        last = max(pos[n] for n in members) + 1
        lo1, hi1, lo2, _ = rng[members[0]]
        if br < 0:
            seq = torch.arange(lo1, lo1 + last, device=dev)
        else:
            seq = torch.cat([torch.arange(lo1, hi1, device=dev), torch.arange(lo2, lo2 + last - (hi1 - lo1), device=dev)])
        inv[seq] = torch.arange(seq.numel(), device=dev)
        K = k.index_select(0, seq).transpose(0, 1)[None]
        V = v.index_select(0, seq).transpose(0, 1)[None]
        step = max(1, (1 << 27) // seq.numel())
        for a in range(0, len(members), step):
            mi = torch.tensor(members[a: a + step], device=dev)
            s = sel.index_select(0, mi)
            keep = torch.zeros(mi.numel(), seq.numel(), dtype=torch.int8, device=dev)
            keep.scatter_add_(1, inv[s.clamp(min=0)].clamp(min=0), (s >= 0).to(torch.int8))
            o = F.scaled_dot_product_attention(q.index_select(0, mi).transpose(0, 1)[None], K, V,
                                               attn_mask=(keep > 0)[None, None], scale=scale, enable_gqa=True)
            out[mi] = o[0].transpose(0, 1)
        inv[seq] = -1
    return out


class Qwen4(Qwen35):
    model_types = ("qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text")
    ARCH = "Qwen4"
    MOE_TYPE = "qwen4_moe"
    block_attention = True   # QSA over what a block query sees (qsa_select, qsa.QsaMeta.last)
    prefix_attention = False
    session_states = False

    @staticmethod
    def refuse(options: dict) -> None:
        """What Qwen4 does not run yet, refused before a weight is read (`load`) and again at construction."""
        if options.get("tp") is not None and options["tp"][1] > 1:
            raise ValueError("qwen4: no tensor parallelism yet")
        if options.get("quantize") not in (None, "fp8"):
            raise ValueError("qwen4: FP8 from the official FP8 checkpoints only")
        if options.get("float32_residual"):
            raise ValueError("qwen4: the hyper-connection streams stay in the model's dtype")
        if settings.batch_invariant:   # the n-gram features, stream mixing and sparse attention run torch's own products
            raise ValueError("qwen4: no batch-invariant products yet")

    def __init__(self, causal_lm, **options):
        self.refuse(options)
        super().__init__(causal_lm, **options)

        cfg = self.config
        self.gdn_gate = getattr(cfg, "output_gate_type", None) or cfg.hidden_act
        if self.gdn_gate not in ("silu", "sigmoid"):
            raise ValueError(f"qwen4: Gated DeltaNet output gate {self.gdn_gate!r}")
        # the layers that add the n-gram features (PLE) and their tables: where the module holds them, else read by
        # _read_held (the checkpoint's shards, into host memory) or None (no weights: zero features)
        self.ple_layers = [i for i, layer in enumerate(self.layers) if getattr(layer, "ple", None) is not None]
        self.ngram, self.ngram_scale = {}, {}   # an FP8 checkpoint's tables stay float8, with their one scale each
        for i in self.ple_layers:
            w = self.layers[i].ple.ple_embedding.ngram_embedding.weight
            self.ngram[i] = None if w.is_meta else w.detach()
        self.chunked_prefill = False
        self.streams = cfg.hc_count
        # the longest sequence whose every query keeps all of its whole key groups (QSA is causal attention there)
        self.causal_len = cfg.indexer_budget + cfg.indexer_compress_ratio - 1
        # each indexer's group size, groups kept, head size and heads, from the config (transformers 5.26 dropped the
        # indexer's own `block_topk`)
        qsa = (cfg.indexer_compress_ratio, cfg.indexer_budget // cfg.indexer_compress_ratio, cfg.indexer_head_dim,
               cfg.indexer_n_heads)
        self.qsa = qsa
        for i, layer in enumerate(self.layers):
            if self.layer_types[i] != "linear_attention":
                layer.self_attn.indexer.flide_qsa = qsa

    @classmethod
    def load(cls, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16", vision: bool | None = None,
             **options):
        """Qwen35.load with the text decoder only unless `vision` is asked for: Qwen4 reads no images yet, so a
        checkpoint's vision tower stays off the device. The n-gram tables then go onto the device when they fit
        (_place_ngram)."""
        cls.refuse(options)   # Qwen3.5's load drops quantize "int8" before construction, to calibrate after
        quant = json.loads((Path(model_dir) / "config.json").read_text()).get("quantization_config") or {}
        block8 = quant.get("quant_method") == "fp8" and quant.get("weight_block_size") == [128, 128]
        if options.get("quantize") == "fp8" and not block8:
            raise ValueError("qwen4: FP8 from the official FP8 checkpoints only (float8 experts in 128 x 128 blocks)")
        if block8:   # the checkpoint's float8 experts as stored (kernels/moe_block8.py)
            options["quantize"] = "fp8"
        bb = super().load(model_dir, device=device, dtype=dtype, vision=bool(vision), **options)
        stack_projections([m for layer in bb.layers for m in (layer.attn_hyper_connection, layer.mlp_hyper_connection)])
        bb._place_ngram()
        return bb

    def _place_ngram(self, spare_gib: float = 24.0) -> None:
        """The n-gram tables (41 GB for Qwen4-35B-A3B, 20 GB in float8) onto the device when they fit with `spare_gib` left for the
        graphs, the sessions and the activations: a round's 16 rows a token are then read there, inside the forward,
        instead of gathered in host memory and copied in (about 2.6 ms of a 3.6k-token request on an H200). Otherwise
        they stay in host memory."""
        held = [t for t in self.ngram.values() if t is not None and t.device.type == "cpu"]
        if self.device.type != "cuda" or not held:
            return
        need = sum(t.numel() * t.element_size() for t in held)
        free, _ = torch.cuda.mem_get_info(self.device)
        if free - need < spare_gib * 2 ** 30:
            logging.getLogger("flide.load").info(
                "qwen4: n-gram tables (%.1f GiB) stay in host memory (%.1f GiB free on the device)", need / 2 ** 30,
                free / 2 ** 30)
            return
        for i, t in list(self.ngram.items()):
            if t is not None and t.device.type == "cpu":
                self.ngram[i] = t.to(self.device)
        self.ngram_scale = {i: s.to(self.device) for i, s in self.ngram_scale.items()}
        torch.cuda.empty_cache()

    @classmethod
    def _load_held(cls, config) -> tuple:
        """The n-gram tables (41 GB in bfloat16): read into host memory by _read_held, never onto the device."""
        text = config.get_text_config()
        layers = [i - 1 for i in (getattr(text, "ple_layer_ids", None) or [])]
        tail = ".ple.ple_embedding.ngram_embedding."
        return tuple(f"{pre}layers.{i}{tail}" for i in layers for pre in ("model.language_model.", "model.", ""))

    def _read_held(self, model_dir: str | None, key_map) -> None:
        """Each PLE layer's n-gram table from the checkpoint (one tensor, or the shards `split_ngram_parts` cuts it
        into, in order) into host memory; without a checkpoint the features stay zero."""
        for i in self.ple_layers:   # tables transformers already loaded (loader "hf"): to host memory, off the device
            if self.ngram[i] is not None:
                emb = self.layers[i].ple.ple_embedding.ngram_embedding
                self.ngram[i] = emb.weight.detach().to("cpu")
                if emb.weight.dtype == torch.float8_e4m3fn:   # transformers' FP8Embedding: its scale beside it
                    self.ngram_scale[i] = emb.weight_scale.detach().reshape(()).to("cpu")
                emb.weight = torch.nn.Parameter(torch.empty(emb.weight.shape, dtype=emb.weight.dtype, device="meta"),
                                                requires_grad=False)
        if any(t is not None for t in self.ngram.values()) and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if model_dir is None or all(t is not None for t in self.ngram.values()):
            return

        rules = [(re.compile(a), b) for a, b in (key_map or [])]
        found: dict = {}
        scales: dict = {}
        for path in checkpoint_files(model_dir):
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    name = key
                    for rx, rep in rules:
                        name = rx.sub(rep, name)
                    m = re.fullmatch(r".*layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(?:shard_(\d+)\.)?weight", name)
                    if m and int(m.group(1)) in self.ngram:
                        found.setdefault(int(m.group(1)), []).append((int(m.group(2) or 0), path, key))
                    m = re.fullmatch(r".*layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.weight_scale", name)
                    if m and int(m.group(1)) in self.ngram:   # an FP8 table's one scale
                        scales[int(m.group(1))] = f.get_tensor(key)
        for i in self.ple_layers:
            if self.ngram[i] is not None:
                continue
            parts = sorted(found.get(i, []))
            if not parts:
                raise ValueError(f"qwen4: layer {i}'s n-gram table is not in the checkpoint")
            shapes = []
            for _, path, key in parts:
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    sl = f.get_slice(key)
                    shapes.append((sl.get_shape(), sl.get_dtype()))
            rows, dim = sum(sh[0] for sh, _ in shapes), shapes[0][0][1]
            want = self.layers[i].ple.ple_embedding.ngram_embedding.weight.shape
            if (rows, dim) != tuple(want):
                raise ValueError(f"qwen4: layer {i}'s n-gram table is {rows}x{dim} in the checkpoint, {tuple(want)} here")
            table = None
            at = 0
            scale = scales.get(i)
            if scale is not None:   # float8 rows, times the scale where they are read (ngram_rows)
                if scale.numel() != 1:
                    raise ValueError(f"qwen4: layer {i}'s n-gram table has {scale.numel()} scales, one expected")
                self.ngram_scale[i] = scale.reshape(())
            for _, path, key in parts:
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    t = f.get_tensor(key)
                if (t.dtype == torch.float8_e4m3fn) != (scale is not None):
                    raise ValueError(f"qwen4: layer {i}'s n-gram table is {t.dtype} with"
                                     f"{'' if scale is not None else 'out'} a weight_scale")
                if table is None:
                    table = torch.empty(rows, dim, dtype=t.dtype)
                table[at: at + t.shape[0]] = t
                at += t.shape[0]
                del t
            self.ngram[i] = table

    def ngram_rows(self, i: int, rows: torch.Tensor) -> torch.Tensor:
        """Layer i's n-gram table at `rows` (on the table's device), in its values: a float8 table's rows times its
        scale in the scale's dtype, as transformers' FP8Embedding computes the whole table."""
        table = self.ngram[i]
        scale = self.ngram_scale.get(i)
        if scale is None:
            return table.index_select(0, rows)
        return table.view(torch.uint8).index_select(0, rows).view(table.dtype).to(scale.dtype) * scale

    def _ngram_features(self, i: int, ids: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """Layer i's n-gram embeddings [T, ple_embed_dim]: the table's rows gathered where the table is (host memory
        for a checkpoint), then on the device."""
        mod = self.layers[i].ple.ple_embedding
        table = self.ngram[i]
        T = ids.shape[0]
        if table is None:
            return torch.zeros(T, self.layers[i].ple.key_proj.weight.shape[1], device=ids.device, dtype=self.dtype)
        rows = ngram_ids(mod, ids, prev[:, : mod.ngram_size - 1]).flatten()
        if table.device != ids.device:
            got = self.ngram_rows(i, rows.cpu())
            got = got.pin_memory().to(ids.device, non_blocking=True)
        else:
            got = self.ngram_rows(i, rows)
        return got.view(T, -1).to(self.dtype)

    def _gdn_out(self, o, z, m):
        """Gated DeltaNet's output norm; a sigmoid gate as transformers' RMSNormGated computes it (float32 norm,
        weight in the model's dtype, the gate in float32, rounded once)."""
        if self.gdn_gate == "silu":
            return super()._gdn_out(o, z, m)
        if o.is_cuda:   # one kernel (hc.py), the same roundings
            from .hc import gdn_out_sigmoid

            return gdn_out_sigmoid(o, z, m.norm.weight, norm_eps(m.norm))
        T, nv, dv = o.shape
        of = o.float()
        h = m.norm.weight * (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + norm_eps(m.norm))).to(o.dtype)
        return (h.float() * torch.sigmoid(z.reshape(T, nv, dv).float())).to(o.dtype).view(T, nv * dv)

    def warm_counts(self) -> None:
        """QSA's tile scan at counts of every class Triton compiles apart (qsa.warm_tiles) and its program per far
        query (qsa.warm_rows), for the kernel bundles."""
        if self.device.type == "cuda":
            from .qsa import warm_rows, warm_tiles

            warm_tiles(self.device, self.dtype, self.config.head_dim)
            c = self.config
            warm_rows(self.device, self.dtype, c.head_dim, c.num_attention_heads, c.num_key_value_heads, self.qsa[1],
                      self.qsa[0])

    def request_graphs(self):
        """Flat CUDA graphs (graphs.py), built on first use (rounds with a sequence past causal_len in graphs that also
        run QSA's sparse attention); None without CUDA graphs."""
        if not self.cuda_graphs or self.device.type != "cuda" or not self._graphs_fit():
            return None
        if getattr(self, "_graphs", None) is None:
            from .graphs import Qwen4Graphs

            self._graphs = Qwen4Graphs(self)
        return self._graphs

    @torch.inference_mode()
    def forward(self, b: PackedBatch, pad_to: int | None = None) -> dict:
        if any(k is not FINAL for k in b.reads):
            raise ValueError("qwen4: reads after the last layer only")
        if b.vision or b.media_rows is not None:
            raise ValueError("qwen4: text only yet")
        if b.resumes or b.marks:
            raise ValueError("qwen4: no session states yet")
        longest = int(b.positions.max()) + 1 if b.n_tokens else 0
        sparse = longest > self.causal_len
        if sparse and b.ctx is not None:
            raise ValueError("qwen4: the sparse attention reads its keys from the stream, not from a context buffer")
        h, cos, sin = self._inputs(b)
        cos, sin = cos[0], sin[0]
        H = h.repeat(1, self.streams)
        mask = None
        prev = None
        if self.ple_layers:   # predecessors along each token's sequence: the n-grams' and the convolution's
            conv = self.layers[self.ple_layers[0]].ple.conv1d
            K, dil = conv.kernel_size[0], conv.dilation[0]
            shifts = sorted({1, 2} | {(K - 1 - k) * dil for k in range(K - 1)})
            ng = self.layers[self.ple_layers[0]].ple.ple_embedding.ngram_size
            shifts = sorted(set(shifts) | set(range(1, ng)))
            prev = prev_rows(b, shifts)
            col = {s: c for c, s in enumerate(shifts)}
            me = torch.arange(b.n_tokens, device=prev.device)
            conv_rows = torch.stack([me if (K - 1 - k) * dil == 0 else prev[:, col[(K - 1 - k) * dil]]
                                     for k in range(K)], dim=1)
            ng_prev = prev[:, [col[s] for s in range(1, ng)]]
            ids = b.input_ids.long()
        Hn = None   # the streams' norm for the next gated residual, made by the injection before it
        L = len(self.layers)
        for i, layer in enumerate(self.layers):
            w = self._w[i]
            if prev is not None and i in self.ngram:
                H = H + ple(layer.ple, H, self._ngram_features(i, ids, ng_prev), conv_rows)
            x, H, g = gated_residual(layer.attn_hyper_connection, H, Hn=Hn)
            if self.layer_types[i] == "linear_attention":
                d = self._gated_delta(layer.linear_attn, w, x, b, i)
            else:
                if mask is None:
                    mask = self._attn_meta(b)
                if sparse:
                    d = self._attention_qsa(layer.self_attn, w, x, cos, sin, mask, b)
                else:
                    d = self._attention_fused(layer.self_attn, w, x, cos, sin, mask, b, i)
            H, Hn = inject(H, d, g, norm=layer.mlp_hyper_connection.hc_norm)
            x, H, g = gated_residual(layer.mlp_hyper_connection, H, Hn=Hn)
            if i + 1 < L and not (prev is not None and i + 1 in self.ngram):
                H, Hn = inject(H, ffn(w, x), g, norm=self.layers[i + 1].attn_hyper_connection.hc_norm)
            else:
                H, Hn = inject(H, ffn(w, x), g), None
        out = {}
        if FINAL in b.reads:
            out[FINAL] = gated_residual(self.lm.hyper_connection_mixer, H.index_select(0, b.reads[FINAL]))
        return out

    def _attention_qsa(self, m, w, x, cos, sin, mask, b: PackedBatch):
        """The attention layer when some query sees more than causal_len keys: every query through the causal kernel,
        then the far ones again over the keys their indexer keeps (qsa_select, sparse_attention)."""
        T = x.shape[0]
        hd = m.head_dim
        nh, nkv = w["heads"]
        p = mm(x, w["qkv"])
        qg = p[:, : nh * 2 * hd].view(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:]
        k = p[:, nh * 2 * hd: nh * 2 * hd + nkv * hd].view(T, nkv, hd)
        v = p[:, nh * 2 * hd + nkv * hd:].view(T, nkv, hd)
        _, tok, R, cfg, _, qr = mask
        q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, norm_eps(m.q_norm))
        if x.is_cuda:   # qsa.py: the causal kernel for the near queries, then the far ones in fixed shapes, no host loop
            from .qsa import qsa_far

            meta = self._qsa_meta(b)
            o = attn_kernel.attention(q, k, v, k, v, tok, tok, tok, meta.R_near, m.scaling, 0, cfg, qranges=meta.near)
            qsa_far(m.indexer, x, q, k, v, o, cos, sin, meta, m.scaling)
            return mm(gate_out(o, gate), w["o"])
        o = attn_kernel.attention(q, k, v, k, v, tok, tok, tok, R, m.scaling, 0, cfg, qranges=qr)
        far = qsa_select(m.indexer, x, cos, sin, b, self.causal_len)
        if far is not None:
            rows, sel = far
            o[rows] = sparse_attention(q.index_select(0, rows), k, v, rows, sel, b, m.scaling)
        return mm(gate_out(o, gate), w["o"])

    def _qsa_meta(self, b: PackedBatch):
        """qsa.QsaMeta of a packed batch, built once per batch, with the near queries' key ranges and tiles for the
        causal kernel (`near`, `R_near`)."""
        meta = b.cache.get("qsa")
        if meta is None:
            from ...ranges import runs
            from .qsa import QsaMeta, near_ranges

            r = b.key_ranges
            ratio = self.qsa[0]
            pos = b.positions.int().contiguous()
            meta = b.cache["qsa"] = QsaMeta(
                pos, b.branch.int().contiguous(), r[:, 0], r[:, 1], r[:, 2], r[:, 3], r.stride(0), ratio,
                self.causal_len, b.n_jobs + b.n_branches + 1, int(b.positions.max()) // ratio + 1, self.config.head_dim,
                self.dtype, job=b.job)
            cfg = self._attn_meta(b)[3]
            meta.near = near_ranges(r.T, meta.last, self.causal_len)
            meta.R_near = attn_kernel.block_ranges(*meta.near, cfg["BLOCK_M"], cfg["BLOCK_N"], exact=True,
                                                   groups=runs(meta.near.T.cpu().numpy(), by_row=True))
        return meta

# SPDX-License-Identifier: Apache-2.0
