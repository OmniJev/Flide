# SPDX-License-Identifier: Apache-2.0
# audio_mel.py of fishaudio/realtime1-mini-atd at b7cab5a, as it is.
"""Streaming 320 ms log-mel spectrogram extractor for Realtime1-Mini-ATD.

Implements a single continuous ``center=False`` STFT over the 16 kHz sample clock
(400-sample Hann window, 160-sample hop, 128 Slaney mel bins, log10 power, fixed floor
and affine normalization). Every complete frame is immutable once finalized; chunk ``k``
covers frames ``[32*k, 32*(k+1))`` and becomes final at ``5120*(k+1) + 240`` samples.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

SAMPLE_RATE = 16000
N_FFT = 400
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128
F_MIN = 0.0
F_MAX = 8000.0
CHUNK_FRAMES = 32
CHUNK_SAMPLES = CHUNK_FRAMES * HOP_LENGTH          # 5120 samples = 320 ms
CHUNK_OVERHANG_SAMPLES = WIN_LENGTH - HOP_LENGTH   # 240 samples = 15 ms


def frames_available(n_samples: int) -> int:
    """Number of complete ``center=False`` STFT frames in ``n_samples`` samples."""
    if n_samples < WIN_LENGTH:
        return 0
    return (int(n_samples) - WIN_LENGTH) // HOP_LENGTH + 1


def samples_needed(n_frames: int) -> int:
    """Minimum sample count for ``n_frames`` complete frames."""
    if n_frames <= 0:
        return 0
    return (int(n_frames) - 1) * HOP_LENGTH + WIN_LENGTH


def chunk_available_at_samples(chunk: int) -> int:
    """Minimum sample count at which 0-based chunk ``chunk`` has all 32 frames finalized."""
    return samples_needed(CHUNK_FRAMES * (int(chunk) + 1))


def _slaney_mel_fbanks_pure(
    n_freqs: int,
    f_min: float,
    f_max: float,
    n_mels: int,
    sample_rate: int,
) -> Tensor:
    """Pure-PyTorch Slaney-scale, area-normalized mel filterbank ``[n_freqs, n_mels]``."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(freq: float) -> float:
        if freq >= min_log_hz:
            return min_log_mel + math.log(freq / min_log_hz) / logstep
        return freq / f_sp

    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_pts = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    f_pts = f_sp * m_pts
    above = m_pts >= min_log_mel
    f_pts[above] = min_log_hz * torch.exp(logstep * (m_pts[above] - min_log_mel))

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    zero = torch.zeros(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = torch.max(zero, torch.min(down_slopes, up_slopes))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb *= enorm.unsqueeze(0)
    return fb


def build_slaney_mel_fbanks(
    n_freqs: int = N_FFT // 2 + 1,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
    n_mels: int = N_MELS,
    sample_rate: int = SAMPLE_RATE,
) -> Tensor:
    """Return ``[n_freqs, n_mels]`` Slaney mel filterbank (uses torchaudio when available)."""
    try:
        import torchaudio.functional as ta_f

        return ta_f.melscale_fbanks(
            n_freqs=n_freqs,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )
    except ImportError:
        return _slaney_mel_fbanks_pure(n_freqs, f_min, f_max, n_mels, sample_rate)


@dataclass(frozen=True)
class MelCalibration:
    """Fixed log-mel geometry, floor, and affine normalization parameters."""

    sample_rate: int = SAMPLE_RATE
    n_fft: int = N_FFT
    win_length: int = WIN_LENGTH
    hop_length: int = HOP_LENGTH
    n_mels: int = N_MELS
    f_min: float = F_MIN
    f_max: float = F_MAX
    center: bool = False
    floor: float = -6.558402478694916
    norm_offset: float = 4.0
    norm_scale: float = 4.0

    def validate(self) -> None:
        fixed = (
            ("sample_rate", self.sample_rate, SAMPLE_RATE),
            ("n_fft", self.n_fft, N_FFT),
            ("win_length", self.win_length, WIN_LENGTH),
            ("hop_length", self.hop_length, HOP_LENGTH),
            ("n_mels", self.n_mels, N_MELS),
        )
        for name, val, expected in fixed:
            if type(val) is not int or val != expected:
                raise ValueError(f"unsupported {name}={val!r}; expected {expected}")
        if type(self.center) is not bool or self.center is not False:
            raise ValueError(f"unsupported center={self.center!r}; expected False")
        for name, val in (
            ("f_min", self.f_min),
            ("f_max", self.f_max),
            ("floor", self.floor),
            ("norm_offset", self.norm_offset),
            ("norm_scale", self.norm_scale),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if not (0.0 <= self.f_min < self.f_max <= self.sample_rate / 2.0):
            raise ValueError(
                f"invalid mel frequency bounds [{self.f_min}, {self.f_max}] for {self.sample_rate} Hz"
            )
        if self.norm_scale <= 0.0:
            raise ValueError(f"norm_scale must be > 0, got {self.norm_scale!r}")

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> "MelCalibration":
        return cls(
            sample_rate=int(doc.get("sample_rate", SAMPLE_RATE)),
            n_fft=int(doc.get("n_fft", N_FFT)),
            win_length=int(doc.get("win_length", WIN_LENGTH)),
            hop_length=int(doc.get("hop_length", HOP_LENGTH)),
            n_mels=int(doc.get("n_mels", N_MELS)),
            f_min=float(doc.get("f_min", F_MIN)),
            f_max=float(doc.get("f_max", F_MAX)),
            center=bool(doc.get("center", False)),
            floor=float(doc["floor"]),
            norm_offset=float(doc.get("norm_offset", 4.0)),
            norm_scale=float(doc.get("norm_scale", 4.0)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MelCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class LogMelSpectrogram(nn.Module):
    """Whole-clip ``center=False`` log10-mel transform matching the streaming extractor."""

    def __init__(self, calibration: MelCalibration = MelCalibration()):
        super().__init__()
        if not isinstance(calibration, MelCalibration):
            raise ValueError(f"calibration must be a MelCalibration, got {type(calibration).__name__}")
        calibration.validate()
        self.calibration = calibration
        fb = build_slaney_mel_fbanks(
            n_freqs=calibration.n_fft // 2 + 1,
            f_min=calibration.f_min,
            f_max=calibration.f_max,
            n_mels=calibration.n_mels,
            sample_rate=calibration.sample_rate,
        )
        self.register_buffer("fb", fb, persistent=False)
        self.register_buffer("window", torch.hann_window(calibration.win_length), persistent=False)

    def normalize_log10(self, log_spec: Tensor) -> Tensor:
        c = self.calibration
        floored = torch.clamp(log_spec, min=c.floor)
        return (floored + c.norm_offset) / c.norm_scale

    def forward(self, waveform: Tensor) -> Tensor:
        c = self.calibration
        x = waveform.to(device=self.window.device, dtype=torch.float32)
        stft = torch.stft(
            x,
            c.n_fft,
            c.hop_length,
            win_length=c.win_length,
            window=self.window,
            center=c.center,
            return_complex=True,
        )
        mel = self.fb.T @ (stft.abs() ** 2)
        log_spec = torch.clamp(mel, min=1e-10).log10()
        return self.normalize_log10(log_spec)


class StreamingLogMel:
    """Append 16 kHz PCM slices and read causal 300-frame encoder windows per 320 ms chunk."""

    def __init__(
        self,
        calibration: MelCalibration = MelCalibration(),
        *,
        device: str | torch.device = "cpu",
    ):
        if not isinstance(calibration, MelCalibration):
            raise ValueError(f"calibration must be a MelCalibration, got {type(calibration).__name__}")
        calibration.validate()
        self.calibration = calibration
        self._device = torch.device(device)
        self._transform = LogMelSpectrogram(calibration).to(self._device)
        self._pcm = torch.zeros(0, dtype=torch.float32, device=self._device)
        self._pcm_offset = 0
        self._frames: list[Tensor] = []
        self._n_frames = 0
        self.samples_seen = 0

    @property
    def frames_final(self) -> int:
        return self._n_frames

    @property
    def chunks_final(self) -> int:
        return self._n_frames // CHUNK_FRAMES

    def append(self, pcm) -> int:
        """Append 16 kHz float32 PCM samples; return count of newly finalized frames."""
        c = self.calibration
        samples = torch.as_tensor(pcm, dtype=torch.float32, device=self._device).reshape(-1)
        self._pcm = torch.cat([self._pcm, samples])
        self.samples_seen += int(samples.numel())
        n_avail = frames_available(self.samples_seen)
        new_count = n_avail - self._n_frames
        if new_count <= 0:
            return 0

        lo = self._n_frames * c.hop_length - self._pcm_offset
        hi = (n_avail - 1) * c.hop_length + c.win_length - self._pcm_offset
        window = self._pcm[lo:hi]
        stft = torch.stft(
            window,
            c.n_fft,
            c.hop_length,
            win_length=c.win_length,
            window=self._transform.window,
            center=False,
            return_complex=True,
        )
        mel = self._transform.fb.T @ (stft.abs() ** 2)
        log_spec = torch.clamp(mel, min=1e-10).log10()
        if int(log_spec.shape[1]) != new_count:
            raise AssertionError(
                f"streaming STFT produced {log_spec.shape[1]} frames, expected {new_count}"
            )
        self._frames.append(log_spec)
        self._n_frames = n_avail

        keep_from = n_avail * c.hop_length - self._pcm_offset
        if keep_from > 0:
            self._pcm = self._pcm[keep_from:].clone()
            self._pcm_offset += keep_from
        return new_count

    def raw_log10(self, lo: int, hi: int) -> Tensor:
        if hi > self._n_frames or lo < 0 or lo > hi:
            raise ValueError(f"frames [{lo}, {hi}) unavailable ({self._n_frames} final)")
        if len(self._frames) > 1:
            self._frames = [torch.cat(self._frames, dim=1)]
        return self._frames[0][:, lo:hi]

    def history_window(self, chunk: int, frames: int = 300, start_frame: int = 0) -> Tensor | None:
        """Return ``[n_mels, frames]`` normalized window ending at chunk ``chunk``, left zero-padded."""
        if not 0 <= int(start_frame) <= chunk * CHUNK_FRAMES:
            raise ValueError(
                f"start_frame {start_frame} outside [0, {chunk * CHUNK_FRAMES}] for chunk {chunk}"
            )
        hi = (chunk + 1) * CHUNK_FRAMES
        if hi > self._n_frames:
            return None
        lo = hi - int(frames)
        first = max(lo, int(start_frame))
        block = self._transform.normalize_log10(self.raw_log10(first, hi))
        if first > lo:
            block = torch.cat(
                [block.new_zeros(self.calibration.n_mels, first - lo), block], dim=1
            )
        return block


__all__ = [
    "CHUNK_FRAMES",
    "CHUNK_OVERHANG_SAMPLES",
    "CHUNK_SAMPLES",
    "F_MAX",
    "F_MIN",
    "HOP_LENGTH",
    "LogMelSpectrogram",
    "MelCalibration",
    "N_FFT",
    "N_MELS",
    "SAMPLE_RATE",
    "StreamingLogMel",
    "WIN_LENGTH",
    "build_slaney_mel_fbanks",
    "chunk_available_at_samples",
    "frames_available",
    "samples_needed",
]

# SPDX-License-Identifier: Apache-2.0
