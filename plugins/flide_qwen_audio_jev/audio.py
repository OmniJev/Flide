"""A clip as the release's processor reads it (qwen_audio_jev.hf.processing_jev with FunASR's Whisper frontend and
local reader): mono 16 kHz float32 samples, Whisper log-mel features over the checkpoint's 128-bin filter bank, and
the number of decoder tokens the encoder and adaptor turn them into."""
from __future__ import annotations

import functools
import io
import re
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
CHUNK = 2560   # a streaming chunk: 160 ms, 16 feature frames, one decoder token
MAX_SAMPLES = 8192 * CHUNK   # past what any request reads (8,192 decoder tokens, the release's longest seq_length):
# a clip that decodes to more is refused while it decodes (a small file of silence can decode to gigabytes)


def samples(data: bytes, cut: bool = True) -> torch.Tensor:
    """Mono 16 kHz float32 samples of a clip's file bytes, as the release's load_audio decodes them: FFmpeg to f32le,
    cut to the duration the WAV header gives (-1, no cut, when Python's wave module cannot read it). A 16-bit mono
    16 kHz WAV needs no FFmpeg: its samples over 32768 are what FFmpeg's conversion gives; nor does a 32-bit float mono
    16 kHz WAV, whose samples FFmpeg passes through unchanged (float_wav). Any other clip goes through decode. A stream
    (`cut` False) is read whole, as the release's streaming input reads it (load_audio with duration -1)."""
    duration, pcm = -1.0, None
    try:
        with wave.open(io.BytesIO(data)) as f:
            if f.getframerate() <= 0:
                raise ValueError("audio: a WAV whose header gives no sample rate")
            duration = f.getnframes() / f.getframerate() if cut else -1.0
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
        out = decode(data, duration)
    if duration >= 0:
        out = out[:int(duration * RATE)]
    if out.size > MAX_SAMPLES:
        raise ValueError(f"audio: a clip of {out.size / RATE:.0f} s; at most {MAX_SAMPLES / RATE:.0f} s")
    if not np.isfinite(out).all():
        raise ValueError("audio: samples that are not finite (NaN or infinity)")
    if not cut:
        if out.size == 0:
            raise ValueError("audio: a stream of no samples")
        return torch.from_numpy(out.copy())
    if out.size <= N_FFT // 2:   # the feature transform pads half a window by reflection at each end
        raise ValueError(f"audio: a clip of {out.size} samples; at least {N_FFT // 2 + 1} ({1000 * (N_FFT // 2 + 1) / RATE:g} ms)")
    return torch.from_numpy(out.copy())


LIBRARIES = ("libavutil", "libavcodec", "libavformat", "libavfilter", "libswresample")   # what a decode runs


@functools.cache
def pyav():
    """PyAV (`uv pip install av`) when it is installed and its FFmpeg libraries are the versions the FFmpeg command on
    the PATH runs (or there is no FFmpeg command), else None. It runs those libraries in this process, so a clip is
    decoded without starting an FFmpeg process, to the command's bytes. Two FFmpeg versions decode some formats
    differently (PyAV's own FFmpeg 9.0 against a 7.0 command: AAC by up to 8e-3 and in length, Opus in the last bits),
    and the release decodes with the command."""
    try:
        import av
    except ImportError:
        return None
    command = ffmpeg_libraries()
    if command is not None and any(command.get(lib) != av.library_versions.get(lib) for lib in LIBRARIES):
        return None
    return av


@functools.cache
def ffmpeg_libraries() -> dict | None:
    """The library versions `ffmpeg -version` prints ({"libavcodec": (63, 1, 102), ...}), or None with no FFmpeg on the
    PATH."""
    if shutil.which("ffmpeg") is None:
        return None
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return library_versions(out)


def library_versions(text: str) -> dict:
    """{library: version} from `ffmpeg -version`'s lines "libavutil  60. 8.100 / 60. 8.100": the version it was built
    with, then the one it runs, which is what decodes."""
    found = (re.match(r"(lib\w+)\s+(\d+)\.\s*(\d+)\.\s*(\d+)(?:\s*/\s*(\d+)\.\s*(\d+)\.\s*(\d+))?", line)
             for line in text.splitlines())
    return {m[1]: tuple(int(x) for x in (m.groups()[4:] if m[5] else m.groups()[1:4])) for m in found if m}


def pyav_note() -> str | None:
    """Why `pyav` is None, for the log at start (None when PyAV decodes)."""
    if pyav() is not None:
        return None
    try:
        import av
    except ImportError:
        return "You can install PyAV to speed up audio decoding: uv pip install av"
    command = ffmpeg_libraries() or {}
    lib = next(lib for lib in LIBRARIES if command.get(lib) != av.library_versions.get(lib))
    return (f"PyAV's FFmpeg ({lib} {av.library_versions.get(lib)}) is not the ffmpeg command's ({command.get(lib)}), so "
            "clips other than plain WAV decode through the command, as the release decodes them")


def decode(data: bytes, duration: float = -1.0) -> np.ndarray:
    """FFmpeg's mono 16 kHz f32le of a clip: through PyAV when it runs the FFmpeg command's libraries (`pyav`), else
    through the command."""
    av = pyav()
    if av is not None:
        return decode_pyav(av, data)
    return decode_ffmpeg(data, duration)


def decode_pyav(av, data: bytes) -> np.ndarray:
    """The first audio stream of a clip, decoded and resampled to mono 16 kHz float32 by FFmpeg's libraries in this
    process (the command's -map 0:a:0, -threads 1, -ac 1, -ar 16000)."""
    parts, n = [], 0
    try:
        with av.open(io.BytesIO(data)) as c:
            stream = c.streams.audio[0]
            stream.codec_context.thread_count = 1
            resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            for frame in c.decode(stream):
                got = [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
                parts += got
                n += sum(x.size for x in got)
                if n > MAX_SAMPLES:
                    raise ValueError(f"audio: a clip longer than {MAX_SAMPLES / RATE:.0f} s")
            parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    except av.FFmpegError as exc:
        raise ValueError("audio: FFmpeg could not decode a clip") from exc
    except IndexError as exc:
        raise ValueError("audio: a file with no audio stream") from exc
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def decode_ffmpeg(data: bytes, duration: float = -1.0) -> np.ndarray:
    """The release's FFmpeg command on a clip, read to `duration` + 1 seconds when the WAV header gives one."""
    if shutil.which("ffmpeg") is None:
        raise ValueError("audio: a clip other than a 16-bit mono 16 kHz WAV needs PyAV (uv pip install av) or FFmpeg "
                         "on the PATH")
    with tempfile.NamedTemporaryFile() as clip:   # a file, as the release reads it: from a pipe MP3 decodes otherwise
        clip.write(data)
        clip.flush()
        cmd = ["ffmpeg", "-nostdin", "-threads", "1", "-i", clip.name, "-map", "0:a:0"]
        cmd += ["-t", str(duration + 1 if duration >= 0 else MAX_SAMPLES / RATE + 1)]   # samples() refuses the longer
        cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(RATE), "-"]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError("audio: FFmpeg could not decode a clip") from exc
    return np.frombuffer(res.stdout, dtype=np.float32)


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


def chunk_log_mel(wave_: torch.Tensor, filters: torch.Tensor) -> list[torch.Tensor]:
    """A stream's features [16, 128] for each of its 2560-sample chunks, each chunk transformed on its own (its own
    peak) but all in one batch, as the release's streaming frontend computes them (hf.streaming_jev.chunk_features)."""
    audio = wave_.to(torch.float32).reshape(-1, CHUNK)
    window = torch.hann_window(N_FFT)
    stft = torch.stft(audio, N_FFT, HOP, window=window, return_complex=True)
    mel = filters @ (stft[..., :-1].abs() ** 2)
    log = torch.clamp(mel, min=1e-10).log10()
    log = torch.maximum(log, log.view(audio.size(0), -1).max(dim=-1)[0][:, None, None] - 8.0)
    return list(((log + 4.0) / 4.0).transpose(1, 2).contiguous().unbind())


def token_count(frames: int, rate: int, window: int) -> int:
    """Decoder tokens of `frames` feature frames: windows of `window` frames encoded apart, `rate` frames a token."""
    whole, tail = divmod(frames, window)
    return whole * ((window + rate - 1) // rate) + (tail + rate - 1) // rate

# SPDX-License-Identifier: Apache-2.0 AND MIT
