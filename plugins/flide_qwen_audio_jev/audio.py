"""A clip as the release's processor reads it (qwen_audio_jev.hf.processing_jev with FunASR's Whisper frontend and
local reader): mono 16 kHz float32 samples, Whisper log-mel features over the checkpoint's 128-bin filter bank, and
the number of decoder tokens the encoder and adaptor turn them into."""
from __future__ import annotations

import io
import shutil
import struct
import subprocess
import tempfile
import wave

import numpy as np
import torch

RATE = 16000
N_FFT = 400
HOP = 160


def samples(data: bytes) -> torch.Tensor:
    """Mono 16 kHz float32 samples of a clip's file bytes, as the release's load_audio decodes them: FFmpeg to f32le,
    cut to the duration the WAV header gives (-1, no cut, when Python's wave module cannot read it). A 16-bit mono
    16 kHz WAV needs no FFmpeg: its samples over 32768 are what FFmpeg's conversion gives; nor does a 32-bit float mono
    16 kHz WAV, whose samples FFmpeg passes through unchanged (float_wav)."""
    duration, pcm = -1.0, None
    try:
        with wave.open(io.BytesIO(data)) as f:
            duration = f.getnframes() / f.getframerate()
            if f.getsampwidth() == 2 and f.getnchannels() == 1 and f.getframerate() == RATE:
                pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    except (wave.Error, EOFError):
        pass
    flt = None if pcm is not None else float_wav(data)
    if pcm is not None:
        out = pcm.astype(np.float32) * np.float32(1 / 32768)
    elif flt is not None:
        out = flt
    else:
        if shutil.which("ffmpeg") is None:
            raise ValueError("audio: a clip other than a 16-bit mono 16 kHz WAV needs FFmpeg on the PATH")
        with tempfile.NamedTemporaryFile() as clip:   # a file, as the release reads it: from a pipe MP3 decodes otherwise
            clip.write(data)
            clip.flush()
            cmd = ["ffmpeg", "-nostdin", "-threads", "1", "-i", clip.name, "-map", "0:a:0"]
            if duration >= 0:
                cmd += ["-t", str(duration + 1)]
            cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(RATE), "-"]
            try:
                res = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ValueError("audio: FFmpeg could not decode a clip") from exc
        out = np.frombuffer(res.stdout, dtype=np.float32)
    if duration >= 0:
        out = out[:int(duration * RATE)]
    if out.size <= N_FFT // 2:   # the feature transform pads half a window by reflection at each end
        raise ValueError(f"audio: a clip of {out.size} samples; at least {N_FFT // 2 + 1} ({1000 * (N_FFT // 2 + 1) / RATE:g} ms)")
    return torch.from_numpy(out.copy())


def float_wav(data: bytes) -> np.ndarray | None:
    """The samples of a mono 16 kHz 32-bit float WAV (format 3, or extensible with the float subformat), which Python's
    wave module refuses; None for any other file, or one whose data chunk is cut short or not whole samples."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    i, fmt = 12, None
    while i + 8 <= len(data):
        cid, size = data[i:i + 4], int.from_bytes(data[i + 4:i + 8], "little")
        body = data[i + 8:i + 8 + size]
        if cid == b"fmt " and size >= 16:
            tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and size >= 26:   # WAVE_FORMAT_EXTENSIBLE: the subformat GUID starts with the format tag
                tag = int.from_bytes(body[24:26], "little")
            fmt = (tag, channels, rate, bits)
        elif cid == b"data":
            if fmt != (3, 1, RATE, 32) or len(body) != size or size % 4:
                return None
            return np.frombuffer(body, dtype="<f4")
        i += 8 + size + (size & 1)
    return None


def log_mel(wave_: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """Whisper log-mel features [frames, 128] of float32 samples, as FunASR's WhisperFrontend computes them (the last
    STFT frame dropped, floor at the clip's peak minus 8, then (x + 4) / 4)."""
    audio = wave_.to(torch.float32)[None]
    window = torch.hann_window(N_FFT)
    stft = torch.stft(audio, N_FFT, HOP, window=window, return_complex=True)
    mel = filters @ (stft[..., :-1].abs() ** 2)
    log = torch.clamp(mel, min=1e-10).log10()
    log = torch.maximum(log, log.view(1, -1).max(dim=-1)[0][:, None, None] - 8.0)
    return ((log + 4.0) / 4.0)[0].transpose(0, 1).contiguous()


def token_count(frames: int, rate: int, window: int) -> int:
    """Decoder tokens of `frames` feature frames: windows of `window` frames encoded apart, `rate` frames a token."""
    whole, tail = divmod(frames, window)
    return whole * ((window + rate - 1) // rate) + (tail + rate - 1) // rate

# SPDX-License-Identifier: Apache-2.0 AND MIT
