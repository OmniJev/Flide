"""Qwen-Audio-Jev clips other than a 16-bit mono 16 kHz WAV: PyAV, in this process, gives the FFmpeg command's samples
when it runs the command's FFmpeg libraries, WAV and the compressed formats alike, and is left out when it runs others
(no GPU needed; the samples need PyAV and FFmpeg on the PATH of one FFmpeg version)."""
import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

from flide_qwen_audio_jev import audio


def _wav(rate: int, channels: int, width: int, seconds: float = 1.3) -> bytes:
    n = int(rate * seconds)
    t = np.arange(n) / rate
    x = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.default_rng(rate + channels).standard_normal(n)
    x = np.repeat(x[:, None], channels, axis=1) * np.array([1.0, 0.5][:channels])
    peak = 2 ** (8 * width - 1) - 1
    ints = np.clip(np.round(x * peak), -peak, peak).astype("<i4")
    raw = ints.astype("<i2").tobytes() if width == 2 else b"".join(v.to_bytes(4, "little", signed=True)[:3]
                                                                     for v in ints.reshape(-1).tolist())
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(width)
        f.setframerate(rate)
        f.writeframes(raw)
    return buf.getvalue()


CLIPS = {"8 kHz mono": (8000, 1, 2), "16 kHz stereo": (16000, 2, 2), "44.1 kHz 24-bit": (44100, 1, 3)}
ENCODED = {"FLAC": ("flac", []), "MP3": ("mp3", []), "Ogg Vorbis": ("ogg", ["-c:a", "libvorbis"]),
           "AAC": ("m4a", ["-c:a", "aac"]), "Opus": ("opus", ["-c:a", "libopus"])}


def _encoded(name: str) -> bytes:
    """A 48 kHz stereo clip encoded by the FFmpeg command."""
    ext, opts = ENCODED[name]
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src.wav", Path(tmp) / f"clip.{ext}"
        src.write_bytes(_wav(48000, 2, 2))
        res = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src), *opts, str(out)],
                             capture_output=True, check=False)
        if res.returncode:
            pytest.skip(f"this FFmpeg does not encode {name}")
        return out.read_bytes()


@pytest.mark.parametrize("name", [*CLIPS, *ENCODED])
def test_pyav_gives_the_commands_samples(name):
    av = audio.pyav()
    if av is None or shutil.which("ffmpeg") is None:
        pytest.skip("needs PyAV running the FFmpeg command's libraries")
    data = _wav(*CLIPS[name]) if name in CLIPS else _encoded(name)
    n = int(1.3 * audio.RATE)
    ours, theirs = audio.decode_pyav(av, data)[:n], audio.decode_ffmpeg(data, 1.3)[:n]
    assert ours.size == theirs.size == n
    assert ours.tobytes() == theirs.tobytes()


def test_samples_take_pyav_when_installed(monkeypatch):
    if audio.pyav() is None or shutil.which("ffmpeg") is None:
        pytest.skip("needs PyAV running the FFmpeg command's libraries")
    data = _wav(8000, 1, 2)
    with_av = audio.samples(data)
    monkeypatch.setattr(audio, "pyav", lambda: None)
    assert audio.samples(data).numpy().tobytes() == with_av.numpy().tobytes()


def test_pyav_only_with_the_commands_libraries(monkeypatch):
    av = pytest.importorskip("av")
    ours = {lib: av.library_versions[lib] for lib in audio.LIBRARIES}
    other = dict(ours, libavcodec=(61, 3, 100))
    for command, used in ((ours, True), (other, False), (None, True), ({}, False)):
        monkeypatch.setattr(audio, "ffmpeg_libraries", lambda command=command: command)
        audio.pyav.cache_clear()
        assert (audio.pyav() is av) == used, command
    audio.pyav.cache_clear()


def test_pyav_refuses_what_it_cannot_decode():
    av = pytest.importorskip("av")
    with pytest.raises(ValueError, match="could not decode"):
        audio.decode_pyav(av, b"not an audio file" * 64)


def test_the_commands_running_libraries():
    text = ("ffmpeg version 7.0.2\nlibavutil      59.  8.100 / 59. 39.100\nlibavcodec     61.  3.100 / 61. 19.100\n"
            "libswresample   5.  1.100\n")
    assert audio.library_versions(text) == {"libavutil": (59, 39, 100), "libavcodec": (61, 19, 100),
                                            "libswresample": (5, 1, 100)}


def test_the_start_log_says_why_pyav_is_off(monkeypatch):
    av = pytest.importorskip("av")
    ours = {lib: av.library_versions[lib] for lib in audio.LIBRARIES}
    for command, said in ((ours, None), (dict(ours, libavcodec=(61, 3, 100)), "is not the ffmpeg command's")):
        monkeypatch.setattr(audio, "ffmpeg_libraries", lambda command=command: command)
        audio.pyav.cache_clear()
        note = audio.pyav_note()
        assert note is None if said is None else said in note and "libavcodec" in note, note
    audio.pyav.cache_clear()

# SPDX-License-Identifier: Apache-2.0
