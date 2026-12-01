"""LFM3-Omni's audio encoder and projector (the clips of LiquidAI's d1-Omni-2B), from transformers' LFM3-Omni code at
commit 69da1b47 (Apache 2.0), the copy d1-Omni-2B ships: three stride-2 convolutions over each clip's log-mel plane (128
bins and 8 frames become one vector), transformers' own LFM2 model over those vectors (causal, its attention within a
sliding window, SDPA), and a two-layer projector to the language model's width. Clips go through it right-padded to
the longest, as the release batches them; with CUDA graphs (`graphs`), as many as a graph holds at a time, padded to
the next rungs of two ladders (clips, rows) and replayed from that shape's graph (padding changes no row of a clip: the
convolutions zero the padding frames and everything after them is causal). Module names are the checkpoint's, under model.audio_encoder and
model.audio_projector.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


def audio_config(model_dir: str) -> SimpleNamespace:
    """The encoder's config and the projector's widths of an lfm3_omni checkpoint."""
    raw = json.loads((Path(model_dir) / "config.json").read_text())
    cfg = SimpleNamespace(**raw["audio_encoder_config"])
    cfg.text_hidden_size = raw["text_config"]["hidden_size"]
    cfg.audio_token_id = raw["audio_token_id"]
    return cfg


class Downsampler(nn.Module):
    """Three stride-2 convolutions over the (mel, time) plane, the padding frames of each clip zeroed before each."""

    def __init__(self, cfg):
        super().__init__()
        channels = cfg.conv_channels
        conv = {"kernel_size": 3, "stride": 2, "padding": 1}
        self.conv_in = nn.Conv2d(1, channels, **conv)
        self.conv_mid = nn.Conv2d(channels, channels, groups=channels, **conv)
        self.lin_mid = nn.Conv2d(channels, channels, kernel_size=1)
        self.conv_end = nn.Conv2d(channels, channels, groups=channels, **conv)
        self.lin_end = nn.Conv2d(channels, channels, kernel_size=1)
        self.lin_out = nn.Conv1d(cfg.num_mel_bins * channels // 8, cfg.hidden_size, kernel_size=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        def mask(h, n):
            return h * (torch.arange(h.shape[-1], device=h.device)[None] < n[:, None])[:, None, None].to(h.dtype)

        h = mask(x.unsqueeze(1), lengths)
        h = self.act(self.conv_in(h))
        lengths = (lengths + 1) // 2
        h = mask(h, lengths)
        h = self.act(self.lin_mid(self.conv_mid(h)))
        lengths = (lengths + 1) // 2
        h = mask(h, lengths)
        h = self.act(self.lin_end(self.conv_end(h)))
        return self.lin_out(h.flatten(1, 2))


class Encoder(nn.Module):
    def __init__(self, cfg):
        import transformers

        super().__init__()
        self.config = cfg
        self.downsample = Downsampler(cfg)
        lc = transformers.Lfm2Config.from_dict(cfg.text_config)
        lc._attn_implementation = "sdpa"
        lc.sliding_window = cfg.sliding_window
        self.lfm = transformers.Lfm2Model(lc)
        self.lfm.register_module("embed_tokens", None)   # it reads spectrogram vectors only

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, mask=None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.downsample(x, lengths).transpose(1, 2)
        if mask is None:
            mask = self.mask(h)
        out = self.lfm(inputs_embeds=h, attention_mask={"full_attention": mask, "conv": None}, use_cache=False,
                       sliding_window=self.config.sliding_window)
        return out.last_hidden_state, -(lengths // -8)

    def mask(self, h: torch.Tensor):
        """The attention mask of `h`'s length: causal within the sliding window, as transformers builds it."""
        from transformers.masking_utils import create_sliding_window_causal_mask

        return create_sliding_window_causal_mask(config=self.lfm.config, inputs_embeds=h, attention_mask=None,
                                                 past_key_values=None, position_ids=None)


class Projector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layer_norm = nn.LayerNorm(cfg.hidden_size)
        self.linear_1 = nn.Linear(cfg.hidden_size, cfg.text_hidden_size)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(cfg.text_hidden_size, cfg.text_hidden_size)

    def forward(self, x):
        return self.linear_2(self.act(self.linear_1(self.layer_norm(x))))


ROWS = (32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)   # encoder rows (8 frames each) of a clip
BATCH = (1, 2, 4, 8, 16, 32, 64)   # clips a graph takes
CAP = 8192   # encoder rows a graph holds over its clips


class Audio(nn.Module):
    """The encoder and the projector, named as the checkpoint names them after `model.`."""

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.audio_encoder = Encoder(cfg)
        self.audio_projector = Projector(cfg)
        self.graphs = False   # set by the backbone with CUDA graphs on
        self._graphs, self._failed = {}, set()

    @staticmethod
    def split(inputs: dict) -> list:
        """A processor output's clips (input_features [clips, mel bins, frames], right-padded, and its frame mask)
        as one [mel bins, frames] tensor each."""
        frames = inputs["feature_attention_mask"].sum(-1).tolist()
        return [inputs["input_features"][i, :, :f] for i, f in enumerate(frames)]

    @torch.inference_mode()
    def features(self, clips: list) -> torch.Tensor:
        """One language-sized row per eight spectrogram frames of every clip ([mel bins, frames] each), clips in
        order. With graphs, consecutive clips go through one replay as long as a graph of the ladders holds them."""
        dev = self.audio_projector.linear_1.weight.device
        if not (self.graphs and dev.type == "cuda"):
            return self._eager(clips)
        out, group = [], []
        for c in clips:
            if group and self._shape(group + [c]) is None:
                out.append(self._run(group))
                group = []
            group.append(c)
        out.append(self._run(group))
        return torch.cat(out)

    @staticmethod
    def _shape(clips: list):
        """The (clips, rows) graph that holds `clips`, or None."""
        rows = max(-(c.shape[-1] // -8) for c in clips)
        if rows > ROWS[-1] or len(clips) > BATCH[-1]:
            return None
        shape = (next(b for b in BATCH if b >= len(clips)), next(r for r in ROWS if r >= rows))
        return shape if shape[0] * shape[1] <= CAP else None

    def _eager(self, clips: list) -> torch.Tensor:
        """The clips right-padded into one batch, as the release joins them."""
        dev = self.audio_projector.linear_1.weight.device
        frames = [c.shape[-1] for c in clips]
        x = torch.zeros(len(clips), self.config.num_mel_bins, max(frames))
        for i, c in enumerate(clips):
            x[i, :, : c.shape[-1]] = c
        x = x.to(dev, self.audio_encoder.downsample.conv_in.weight.dtype)
        h, n = self.audio_encoder(x, torch.tensor(frames, device=dev))
        return self.audio_projector(h[torch.arange(h.shape[1], device=dev)[None] < n[:, None]])

    def _run(self, clips: list) -> torch.Tensor:
        """The clips from the graph of their shape, captured on first use (padding clips have no frames; padding
        frames are zeroed by the convolutions and everything after them is causal, so they change no clip's row)."""
        shape = self._shape(clips)
        if shape is None:
            return self._eager(clips)
        g = self._graphs.get(shape) or self._capture(*shape)
        if g is None:
            return self._eager(clips)
        x = torch.zeros(g["x"].shape, dtype=g["x"].dtype)
        for i, c in enumerate(clips):
            x[i, :, : c.shape[-1]] = c
        g["x"].copy_(x)
        g["n"].copy_(torch.tensor([c.shape[-1] for c in clips] + [0] * (shape[0] - len(clips))))
        g["graph"].replay()
        return torch.cat([g["out"][i, : -(c.shape[-1] // -8)] for i, c in enumerate(clips)])

    def _capture(self, batch: int, rows: int) -> dict | None:
        """The graph of a shape, or None when it will not capture (that shape then runs eagerly). The capture holds
        only this thread to its rules: the server's other threads finish requests on the GPU meanwhile."""
        import logging

        if (batch, rows) in self._failed:
            return None
        try:
            return self._capture_one(batch, rows)
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            logging.getLogger("flide.graphs").warning("CUDA graph (audio, %d clips of %d rows) not captured (%s: "
                                                           "%s); that shape runs eagerly", batch, rows,
                                                           type(exc).__name__, str(exc)[:200])
            self._failed.add((batch, rows))
            return None

    def _capture_one(self, batch: int, rows: int) -> dict:
        enc = self.audio_encoder
        dev, dtype = self.audio_projector.linear_1.weight.device, enc.downsample.conv_in.weight.dtype
        x = torch.zeros(batch, self.config.num_mel_bins, 8 * rows, device=dev, dtype=dtype)
        n = torch.full((batch,), 8 * rows, device=dev, dtype=torch.long)
        mask = enc.mask(torch.empty(batch, rows, self.config.hidden_size, device=dev, dtype=dtype))
        run = lambda: self.audio_projector(enc(x, n, mask)[0])
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            run()
        torch.cuda.current_stream(dev).wait_stream(side)
        pool = next((g["graph"].pool() for g in self._graphs.values()), None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
            out = run()
        # every tensor the graph reads stays referenced here (the mask was built outside it)
        self._graphs[(batch, rows)] = {"graph": graph, "x": x, "n": n, "mask": mask, "out": out}
        return self._graphs[(batch, rows)]

# SPDX-License-Identifier: Apache-2.0
