"""Fish Audio's Realtime1-Mini-ATD (fishaudio/realtime1-mini-atd at b7cab5a): turn detection on live audio, read as the
release's AtdStreamingEngine (streaming_engine.py) reads it, one stream a request at a time.

Every 320 ms chunk (5120 samples at 16 kHz) the release feeds eight tokens: the context's prefix (a background token)
at the context's first chunk and <|turn_slot|> after it, <|audio_start|>, four <|audio_pad|>, <|audio_end|>, and
<|asst_playing|> or <|asst_idle|> as the assistant is playing or not. The pads take the encoder's rows of a 300-frame
log-mel window ending at the chunk's end (mel.py, the release's own), zeros before the context's start. The logits at
the chunk's last token over the eight turn tokens give its raw token and probabilities; the release's decode chain
(chain.py) turns them into the decoded token, and its reset policy into a new context now and then (at a quiet moment
past soft_reset_chunks, always at hard_reset_chunks), the audio clock running on. Before the stream's first chunk the
release runs `preroll_chunks` chunks of digital silence in the same context.

A request is the next part of the stream named by `stream_id`. `audio`: the part's samples, a data URL or base64 of an
audio file at 16 kHz (the channels' mean, as the release reads a file) or, with `audio_format` "f32le", of raw
little-endian float32 samples, never normalized. `playing`: true or false, or one of them a chunk. `end`: true on the
stream's last part. The first part holds 5360 samples and then 5120 a chunk (the release's first step takes the
window's 240-sample overhang with it), every later part 5120 a chunk. The stream's options come with its first part and
are the release engine's, by default its config's (turn_detection): preroll_chunks, initial_state, auto_reset,
soft_reset_chunks, hard_reset_chunks, reset_quiet_chunks. The request's one question is a choice whose options are the
eight turn tokens; its answer holds the probabilities of the part's last chunk, and the response's `stream` every
chunk's ChunkResult as the release returns it (without step_ms), and on the first part the preroll's raw tokens.

The stream's host state (the mel frames, the counters, the decode chain) lives here; the engine holds each context of
the stream as a stream of its own (formats.base.Stream) under the stream's name and the context's number, so a part
costs its own chunks alone. A part is one plan, its chunks one branch read at every chunk's last token; when a reset
falls inside a part, its remaining chunks run in the new context as a further plan (follow_up). The host state moves on
in `finish`, so a part that fails leaves it where it was.
"""
from __future__ import annotations

import collections
import copy
import io
import itertools
import json
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import tokenizers
import torch
from torch.nn import functional as F

from flide.formats import register
from flide.formats.answers import make_choice
from flide.formats.base import Format, Plan, Read, Stream, media_bytes
from flide.formats.schema import SystemOneResponse, Usage

from . import chain, mel

MODEL_TYPE = "fish_atd"
HEAD = "turn"
STATE_PLAYING = "<|asst_playing|>"
STATE_IDLE = "<|asst_idle|>"
TURN_SLOT = "<|turn_slot|>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD = "<|audio_pad|>"
PROBS_DECIMALS = 5
CHUNK = mel.CHUNK_SAMPLES
FIRST = mel.CHUNK_SAMPLES + mel.CHUNK_OVERHANG_SAMPLES   # the stream's first chunk, with the window's overhang
TOKENS = 8   # a chunk's tokens
OPTIONS = ("preroll_chunks", "initial_state", "auto_reset", "soft_reset_chunks", "hard_reset_chunks",
           "reset_quiet_chunks")
MAX_STREAMS = 1024   # streams whose host state is held at once; past it the one fed least recently goes
GONE = 4096   # streams that went, remembered so that a later part of one is refused as such
HEAD_PREROLL, TAIL_PREROLL = "head", "tail"   # a preroll chunk in a part's list, where a chunk of the stream is a bool
HEAD_ROWS = 16   # rows of every product the head takes
SERIAL = 2048   # values of ATen's widest log10 call on one thread (past it the call runs on every intra-op thread)


class StreamingResponse(SystemOneResponse):
    """A part's response: the question's answer from its last chunk, and under `stream` every chunk's result."""

    stream: dict[str, Any]


class _Turn:
    """The output matrix at the read rows, as the release reads a chunk's last token: the logits in the backbone dtype,
    then float32. Per row the eight turn logits and the argmax over the whole vocabulary (NaN when a logit is not
    finite): float32 [rows, 9]. The engine calls it once a replay on the rows of every part that reads it
    (`rows_together`), and it takes them HEAD_ROWS at a time, the last block padded with zeros: every product has one
    shape, so a row's numbers are its own whatever shares the round (the release's [1, hidden] product may differ from
    a block's row in the last bits). The argmax and the finite check read the backbone-dtype logits: float32 copies
    would order and mark them alike, so none is made."""

    rows_together = True

    def __init__(self, weight, bias, ids: list[int]):
        self.weight = weight.detach()
        self.bias = None if bias is None else bias.detach()
        self.ids = torch.tensor(ids, device=weight.device)

    def __call__(self, hidden):
        h = hidden.to(self.weight.dtype)
        n = h.shape[0]
        out = torch.empty(n, len(self.ids) + 1, dtype=torch.float32, device=h.device)
        for a in range(0, n, HEAD_ROWS):
            m = min(HEAD_ROWS, n - a)
            block = h[a: a + m] if m == HEAD_ROWS else torch.cat([h[a:], h.new_zeros(HEAD_ROWS - m, h.shape[1])])
            full = F.linear(block, self.weight, self.bias)[:m]
            out[a: a + m, :-1] = full[:, self.ids].float()
            out[a: a + m, -1] = torch.where(torch.isfinite(full).all(dim=1), full.argmax(dim=1).float(), torch.nan)
        return out


class _Mel:
    """The release's StreamingLogMel (mel.py) for one stream, holding only the frames a window can still read, each
    normalized once when made, with no call that wakes ATen's intra-op threads. Every append runs the release's STFT
    and filter bank product over the same samples, log10 in row blocks of at most SERIAL values (ATen's vectorized
    log10 gives a value the same bits in any block) and the normalization on the new frames (elementwise, below ATen's
    grain, and a frame has the bits it has inside the release's window); the windows are numpy copies of the held
    frames. The release keeps every raw frame and joins, normalizes and pads them on every chunk, calls that each wake
    every intra-op thread, and a planner that waits on them loses the GIL to the threads that run Python meanwhile. The
    FFT and BLAS libraries under the STFT and the product keep their own threads, as in the release. The arrays are
    never written in place, so forks share them."""

    def __init__(self, transform: mel.LogMelSpectrogram):
        self.t = transform
        self.fb_t = transform.fb.T   # the release's operand, a view
        self.pcm = np.zeros(0, dtype=np.float32)   # samples from pcm_offset on: those past the last frame's hop
        self.pcm_offset = self.samples_seen = 0
        self.frames = np.zeros((transform.calibration.n_mels, 0), dtype=np.float32)   # normalized, from `offset` on
        self.offset = self.n_frames = 0

    def append(self, pcm: np.ndarray) -> None:
        """StreamingLogMel.append of float32 samples."""
        c = self.t.calibration
        held = np.concatenate([self.pcm, pcm])
        self.samples_seen += pcm.size
        n = mel.frames_available(self.samples_seen)
        if n <= self.n_frames:
            self.pcm = held
            return
        lo = self.n_frames * c.hop_length - self.pcm_offset
        hi = (n - 1) * c.hop_length + c.win_length - self.pcm_offset
        stft = torch.stft(torch.from_numpy(held[lo:hi]), c.n_fft, c.hop_length, win_length=c.win_length,
                          window=self.t.window, center=False, return_complex=True)
        spec = torch.clamp(self.fb_t @ (stft.abs() ** 2), min=1e-10)
        step = max(1, SERIAL // spec.shape[1])
        for r in range(0, spec.shape[0], step):
            spec[r: r + step].log10_()
        new = self.t.normalize_log10(spec).numpy()
        self.frames = np.concatenate([self.frames, new], axis=1)
        self.n_frames = n
        keep = n * c.hop_length - self.pcm_offset
        self.pcm = held[keep:]
        self.pcm_offset += keep

    def windows(self, chunk: int, count: int, frames: int, start_frame: int) -> torch.Tensor:
        """StreamingLogMel.history_window of chunks chunk .. chunk + count - 1, stacked: [count, n_mels, frames]."""
        if not 0 <= start_frame <= chunk * mel.CHUNK_FRAMES:
            raise ValueError(f"start_frame {start_frame} outside [0, {chunk * mel.CHUNK_FRAMES}] for chunk {chunk}")
        out = np.zeros((count, self.frames.shape[0], frames), dtype=np.float32)
        for i in range(count):
            hi = (chunk + i + 1) * mel.CHUNK_FRAMES
            lo = max(hi - frames, start_frame)
            if hi > self.n_frames or lo < self.offset:
                raise ValueError(f"frames [{lo}, {hi}) unavailable ({self.offset} to {self.n_frames} held)")
            out[i, :, frames - (hi - lo):] = self.frames[:, lo - self.offset: hi - self.offset]
        return torch.from_numpy(out)

    def drop_before(self, frame: int) -> None:
        """Lets go of the frames before `frame`: a frame is final once made, so no later number changes."""
        if frame > self.offset:
            self.frames = self.frames[:, frame - self.offset:]
            self.offset = frame


def _aggregator_copy(a: chain.TwoChunkAggregator) -> chain.TwoChunkAggregator:
    """A TwoChunkAggregator to move on with: its state (the chunk count, the last probabilities, a tuple, and three
    dicts by event) its own; its settings (params, idx, theta), never changed after it is made, shared."""
    new = copy.copy(a)
    new.anchor, new.ref, new.voice_since = dict(a.anchor), dict(a.ref), dict(a.voice_since)
    return new


class _Live:
    """One stream's host state: what the release's engine keeps besides the model's cache (AtdStreamingEngine.reset),
    the context's prefix token and its number in the engine's keys."""

    def __init__(self, fam: "FishAtd", opts: dict):
        self.opts = opts
        self.mel = _Mel(fam.transform)
        self.prefix = fam.turn_to_id[opts["initial_state"]]
        self.ctx = next(fam.serial)
        self.engine_chunk = self.ctx_chunk = self.ctx_start_chunk = self.session_chunk = self.n_no_onset = 0
        self.aggregator = chain.TwoChunkAggregator(fam.turn_names, fam.agg_params)
        self.state_machine = chain.TurnStateMachine(fam.k_confirm, fam.max_silent_chunks, fam.confirm_extra_chunks)
        self.reset_policy = chain.SessionResetPolicy(hard_limit=opts["hard_reset_chunks"],
                                                     soft_limit=opts["soft_reset_chunks"],
                                                     quiet_chunks=opts["reset_quiet_chunks"],
                                                     initial_state=opts["initial_state"])

    def fork(self) -> "_Live":
        """A copy to move on with: the mel arrays so far shared, as they are never written in place; the state machine
        and the reset policy hold numbers and strings alone."""
        new = copy.copy(self)
        new.mel = copy.copy(self.mel)
        new.aggregator = _aggregator_copy(self.aggregator)
        new.state_machine = copy.copy(self.state_machine)
        new.reset_policy = copy.copy(self.reset_policy)
        return new


def _decode(data: bytes) -> np.ndarray:
    """Mono float32 samples of an audio file at 16 kHz, as the release's quickstart reads one (soundfile, the channels'
    mean); without soundfile, a 16-bit PCM WAV."""
    try:
        import soundfile
    except ImportError:
        soundfile = None
    try:
        if soundfile is not None:
            pcm, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
        else:
            with wave.open(io.BytesIO(data)) as f:
                if f.getsampwidth() != 2:
                    raise ValueError("audio: without soundfile installed, a 16-bit PCM WAV, or f32le samples")
                rate, channels = f.getframerate(), f.getnchannels()
                pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, channels)
                pcm = pcm.astype(np.float32) * np.float32(1 / 32768)
    except (wave.Error, EOFError, RuntimeError) as e:
        raise ValueError(f"audio: not an audio file that can be read ({e})") from None
    if rate != mel.SAMPLE_RATE:
        raise ValueError(f"audio: {rate} Hz; a stream's parts are {mel.SAMPLE_RATE} Hz")
    return np.ascontiguousarray(pcm.mean(axis=1), dtype=np.float32)


@register(MODEL_TYPE)
class FishAtd(Format):
    name = MODEL_TYPE
    backbones = (MODEL_TYPE,)
    question_types = frozenset({"choice"})
    inputs = frozenset({"audio"})
    max_choice_options = 8

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        return getattr(config, "model_type", None) == MODEL_TYPE

    def __init__(self, model_dir: str, **_):
        self.model_dir = model_dir
        root = Path(model_dir)
        td = dict(json.loads((root / "config.json").read_text()).get("turn_detection") or {})
        self.td = td
        self.enc_frames = int(td.get("chunk_frames", 300))
        lo, hi = td.get("chunk_encoder_frames", [35, 39])
        if int(hi) - int(lo) != 4:
            raise ValueError(f"expected 4 audio slots per chunk, got {(int(lo), int(hi))}")
        cal = root / "mel_calibration.json"
        if cal.is_file():
            self.calibration = mel.MelCalibration.load(cal)
        elif "mel_calibration" in td:
            self.calibration = mel.MelCalibration.from_dict(td["mel_calibration"])
        else:
            self.calibration = mel.MelCalibration()
        self.transform = mel.LogMelSpectrogram(self.calibration)   # the window and the filter bank, every stream's
        self.vocab = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
        self.turn_names: tuple[str, ...] = tuple(td.get("turn_token_names", chain.TURN_TOKEN_ORDER))
        self.turn_ids = [self._token_id(t) for t in self.turn_names]
        self.id_to_turn = dict(zip(self.turn_ids, self.turn_names))
        self.turn_to_id = dict(zip(self.turn_names, self.turn_ids))
        self.state_ids = {True: self._token_id(STATE_PLAYING), False: self._token_id(STATE_IDLE)}
        self.turn_slot = self._token_id(TURN_SLOT)
        self.body = [self._token_id(AUDIO_START)] + [self._token_id(AUDIO_PAD)] * 4 + [self._token_id(AUDIO_END)]
        dd = dict(td.get("decode_defaults") or {})
        self.agg_params = chain.AggregatorParams(
            theta=float(dd.get("theta", 0.6)),
            theta_ev=float(dd.get("theta_ev", 0.2)),
            tol=int(dd.get("tol", 2)),
            voice_rearm=tuple(dd.get("voice_rearm", ("<|user_turn_end_eager|>",))),
        )
        self.k_confirm = int(dd.get("k_confirm", 2))
        self.max_silent_chunks = int(dd.get("max_silent_chunks", 6))
        self.confirm_extra_chunks = int(dd.get("confirm_extra_chunks", 1))
        self.decode_defaults = dd
        self.streams: collections.OrderedDict = collections.OrderedDict()   # stream_id -> _Live
        self.gone: collections.OrderedDict = collections.OrderedDict()   # stream_id -> why it went
        self.lock = threading.Lock()
        self.serial = itertools.count()   # contexts' numbers, never the same twice in a process

    def _token_id(self, token: str) -> int:
        raw = self.vocab.token_to_id(token)
        if raw is None:
            raise ValueError(f"tokenizer is missing required token {token!r}")
        return int(raw)

    def load_heads(self, backbone) -> dict[str, Any]:
        weight, bias = backbone.output_head()
        return {HEAD: _Turn(weight, bias, self.turn_ids)}

    def _options(self, given: dict) -> dict:
        """A stream's options, the release engine's defaults and checks (AtdStreamingEngine.__init__)."""
        dd, td = self.decode_defaults, self.td
        for k, v in given.items():
            ok = isinstance(v, str) if k == "initial_state" else type(v) is bool if k == "auto_reset" else \
                type(v) is int
            if not ok:
                what = "a token name" if k == "initial_state" else "true or false" if k == "auto_reset" else \
                    "a whole number"
                raise ValueError(f"{k}: {what}")
        preroll = given.get("preroll_chunks", int(td.get("preroll_chunks", 4)))
        if preroll < 0:
            raise ValueError(f"preroll_chunks must be >= 0, got {preroll}")
        initial = given.get("initial_state", chain.BG_SILENT)
        if initial not in chain.BACKGROUND_TOKENS:
            raise ValueError(f"initial_state {initial!r} must be a background token")
        hard = given.get("hard_reset_chunks")
        if hard is not None and hard > 2000:
            raise ValueError(f"hard_reset_chunks ({hard}) exceeds maximum (2000)")
        soft = given.get("soft_reset_chunks", int(dd.get("soft_reset_chunks", 906)))
        max_hard = min(int(dd.get("hard_reset_chunks", 2000)), int(td.get("max_chunks", 2000)), 2000)
        hard = max_hard if hard is None else hard
        if hard > max_hard:
            raise ValueError(f"hard_reset_chunks ({hard}) exceeds maximum ({max_hard})")
        quiet = given.get("reset_quiet_chunks", int(dd.get("reset_quiet_chunks", 6)))
        if hard <= soft:
            raise ValueError(f"hard_limit ({hard}) must exceed soft_limit ({soft})")
        return {"preroll_chunks": preroll, "initial_state": initial, "auto_reset": given.get("auto_reset", True),
                "soft_reset_chunks": soft, "hard_reset_chunks": hard, "reset_quiet_chunks": quiet}

    def _question(self, request) -> tuple[str, list[str]]:
        """The request's one question, a choice over the eight turn tokens: its name and its options in order."""
        if len(request.questions) != 1:
            raise ValueError("questions: one, a choice whose options are the eight turn tokens")
        ((qid, q),) = request.questions.items()
        if q.type != "choice" or getattr(q, "multiple", False) or set(q.criteria) != set(self.turn_names):
            raise ValueError(f"question {qid!r}: a choice whose options are the eight turn tokens "
                             f"({', '.join(self.turn_names)})")
        return qid, list(q.criteria)

    @staticmethod
    def _samples(request) -> np.ndarray:
        """The part's samples, 16 kHz mono float32."""
        clip = getattr(request, "audio", None)
        if not isinstance(clip, str):
            raise ValueError("audio: the part's samples, a data URL or base64 string")
        data = media_bytes(clip, "audio")
        how = getattr(request, "audio_format", None)
        if how == "f32le":
            if len(data) % 4:
                raise ValueError("audio: f32le samples are 4 bytes each")
            pcm = np.frombuffer(data, dtype="<f4").astype(np.float32)
        elif how is None:
            pcm = _decode(data)
        else:
            raise ValueError('audio_format: "f32le" for raw samples, or none for an audio file')
        if not bool(np.isfinite(pcm).all()):
            raise ValueError("audio: samples that are not finite (NaN or infinity)")
        return pcm

    def plan(self, request, **_) -> Plan:
        sid = getattr(request, "stream_id", None)
        if not isinstance(sid, str) or not 1 <= len(sid) <= 256:
            raise ValueError("stream_id: every request is a part of a live stream, named by 1 to 256 characters")
        if request.state not in (None, "", {}, []):
            raise ValueError("state: the fish_atd family reads the audio in `audio` and no text state")
        self._question(request)
        end = getattr(request, "end", False)
        if type(end) is not bool:
            raise ValueError("end: true or false")
        pcm = self._samples(request)
        given = {k: getattr(request, k) for k in OPTIONS if getattr(request, k, None) is not None}
        with self.lock:
            base = self.streams.get(sid)
            if base is not None:
                self.streams.move_to_end(sid)
            why = self.gone.get(sid)
        n = pcm.size
        if base is None:
            if n < FIRST or (n - FIRST) % CHUNK:
                if why is not None:
                    raise ValueError(f"stream {sid!r} {why}; open it again with a first part")
                raise ValueError(f"audio: a stream's first part holds {FIRST} samples and then {CHUNK} a chunk, "
                                 f"not {n}")
            opts = self._options(given)
            live = _Live(self, opts)
            chunks = (n - FIRST) // CHUNK + 1
        else:
            if given:
                raise ValueError(f"{', '.join(given)}: a stream's options come with its first part")
            if n < CHUNK or n % CHUNK:
                raise ValueError(f"audio: a part after the stream's first holds {CHUNK} samples a chunk, not {n}")
            live, opts = base, base.opts
            chunks = n // CHUNK
        playing = getattr(request, "playing", False)
        flags = [playing] * chunks if type(playing) is bool else playing
        if not isinstance(flags, list) or len(flags) != chunks or not all(type(p) is bool for p in flags):
            raise ValueError(f"playing: true or false, or a list of one of them a chunk ({chunks})")
        hard, preroll = opts["hard_reset_chunks"], opts["preroll_chunks"] if base is None else 0
        if preroll and preroll >= hard:
            raise ValueError(f"context chunk {preroll} reached hard_reset_chunks ({hard})")
        start = preroll if base is None else live.ctx_chunk   # the context chunk of the part's first
        top = start + (chunks - 1 if not opts["auto_reset"] else 0)
        if top >= hard:
            raise ValueError(f"context chunk {max(start, hard)} reached hard_reset_chunks ({hard})"
                             + ("" if opts["auto_reset"] else "; auto_reset is off"))
        w = live.fork()
        w.mel.drop_before((w.engine_chunk + 1) * mel.CHUNK_FRAMES - self.enc_frames)   # the next window's first
        todo: list = []
        if preroll:
            fed = 0
            for j in range(preroll - 1):
                need = mel.chunk_available_at_samples(j)
                w.mel.append(np.zeros(need - fed, dtype=np.float32))
                fed = need
                todo.append(HEAD_PREROLL)
            w.mel.append(np.concatenate([np.zeros(preroll * CHUNK - fed, dtype=np.float32),
                                         pcm[:mel.CHUNK_OVERHANG_SAMPLES]]))
            todo.append(TAIL_PREROLL)
            pcm = pcm[mel.CHUNK_OVERHANG_SAMPLES:]
        at = 0
        for flag in flags:
            take = FIRST if base is None and not preroll and at == 0 else CHUNK
            w.mel.append(pcm[at: at + take])
            at += take
            todo.append(flag)
        data = {"sid": sid, "base": base, "w": w, "end": end, "first": base is None, "results": [], "preroll": [],
                "tokens": 0}
        return self._run(data, todo)

    def _run(self, data: dict, todo: list) -> Plan:
        """A plan of the chunks `todo` (their audio in the mel frames already) in the context the stream is in, as many
        as the context takes: one branch after the context's prefix token, read at every chunk's last token, the pads
        the encoder's rows of each chunk's window."""
        w = data["w"]
        hard = w.opts["hard_reset_chunks"]
        run = todo[: hard - w.ctx_chunk]
        ids, spans = [], []
        for i, flag in enumerate(run):
            lead = w.prefix if w.ctx_chunk + i == 0 else self.turn_slot
            spans.append((len(ids) + 2, 4))
            ids += [lead, *self.body, self.state_ids[flag is True]]
        windows = w.mel.windows(w.engine_chunk, len(run), self.enc_frames, w.ctx_start_chunk * mel.CHUNK_FRAMES)
        cut = 1 if w.ctx_chunk == 0 else 0   # a context's first token is its prefix
        spans = tuple((a - cut, rows) for a, rows in spans)
        reads = (Read(HEAD, positions=tuple(-1 - TOKENS * (len(run) - 1 - i) for i in range(len(run)))),)
        media = [(spans, {"mel": windows})]
        ends = data["end"] or w.opts["auto_reset"] and w.ctx_chunk + len(run) >= hard   # a hard reset follows
        stream = Stream(f"{data['sid']}#{w.ctx}", end=ends, limit=TOKENS * hard)
        data = {**data, "todo": todo, "run": len(run), "held": 1 if w.ctx_chunk == 0 else TOKENS * w.ctx_chunk,
                "settled": False, "next": None}
        plan = Plan([w.prefix], [ids[cut:]], reads, data=data, branch_media=media, stream=stream)
        data["tokens"] += plan.tokens
        return plan

    def _drop(self, sid: str, why: str) -> None:
        with self.lock:
            self.streams.pop(sid, None)
            self.gone[sid] = why
            self.gone.move_to_end(sid)
            while len(self.gone) > GONE:
                self.gone.popitem(last=False)

    def _reset_context(self, w: _Live, prefix: str) -> None:
        """AtdStreamingEngine.reset_context: a new context from `prefix`, the audio clock running on."""
        w.prefix = self.turn_to_id[prefix]
        w.ctx = next(self.serial)
        w.ctx_start_chunk = w.engine_chunk
        w.ctx_chunk = 0
        w.reset_policy.reset(initial_state=prefix)
        if not w.state_machine.turn:
            w.aggregator.reset()
            w.state_machine.reset()

    def _settle(self, plan: Plan, outputs) -> Plan | None:
        """The plan's chunks through the decode chain, in order (AtdStreamingEngine.step), once; the plan of the part's
        chunks left after a reset, if any."""
        d = plan.data
        if d["settled"]:
            return d["next"]
        d["settled"] = True
        w, sid = d["w"], d["sid"]
        if outputs[-1] != d["held"]:
            self._drop(sid, "lost its place in the engine")
            raise ValueError(f"stream {sid!r}: the engine held {outputs[-1]} tokens of its context, {d['held']} "
                             "expected (it let the stream go to make room); open it again with a first part")
        rows, todo = outputs[0][0], d["todo"]
        for i, flag in enumerate(todo[: d["run"]]):
            row = rows[i]
            if not np.isfinite(row[-1]):
                raise ValueError(f"engine chunk {w.engine_chunk}: non-finite logits")
            turn_logits = torch.tensor(row[:-1], dtype=torch.float32)
            raw = self.turn_names[int(turn_logits.argmax().item())]
            full_id = int(row[-1])
            probs = tuple(round(float(v), PROBS_DECIMALS) for v in torch.softmax(turn_logits, dim=0).tolist())
            logits = tuple(float(v) for v in turn_logits.tolist())
            engine_chunk, ctx_chunk = w.engine_chunk, w.ctx_chunk
            w.engine_chunk += 1
            w.ctx_chunk += 1
            if flag in (HEAD_PREROLL, TAIL_PREROLL):
                d["preroll"].append(raw)
                if flag == TAIL_PREROLL:
                    w.reset_policy.ctx_chunks = w.ctx_chunk
                continue
            agg, agg_rule = w.aggregator.step(raw, probs)
            dec, sm_rule = w.state_machine.step(agg)
            w.n_no_onset = 0 if (dec in chain.VOICE_TOKENS or dec == chain.EV_TURN_END) else w.n_no_onset + 1
            due = w.reset_policy.check_after_chunk(raw, not w.state_machine.turn, w.n_no_onset)
            if due is not None and w.opts["auto_reset"]:
                self._reset_context(w, due.prefix)
            k = w.session_chunk
            w.session_chunk += 1
            d["results"].append({
                "chunk": k, "engine_chunk": engine_chunk, "ctx_chunk": ctx_chunk,
                "t_end_s": round((k + 1) * (mel.CHUNK_SAMPLES / mel.SAMPLE_RATE), 2),
                "state": STATE_PLAYING if flag else STATE_IDLE, "raw_token": raw, "aggregated_token": agg,
                "decoded_token": dec, "aggregator_rule": agg_rule, "state_machine_rule": sm_rule,
                "logits": list(logits), "probs": list(probs),
                "full_vocab_token": self.id_to_turn.get(full_id, f"<id:{full_id}>"),
                "reset_due": None if due is None else due._asdict()})
            if due is not None and w.opts["auto_reset"] and i + 1 < len(todo):
                d["next"] = self._run(d, todo[i + 1:])
                return d["next"]
        return None

    def follow_up(self, request, plan: Plan, outputs, **_) -> Plan | None:
        return self._settle(plan, outputs)

    def finish(self, request, plan: Plan, outputs, **_):
        if self._settle(plan, outputs) is not None:
            raise ValueError("fish_atd: a part finished with chunks still to run")
        d = plan.data
        sid, w = d["sid"], d["w"]
        with self.lock:
            if self.streams.get(sid) is not d["base"]:
                raise ValueError(f"stream {sid!r} changed while this part ran (another part of it ran, or it was let "
                                 "go); open it again with a first part")
            if d["end"]:
                self.streams.pop(sid, None)
            else:
                self.streams[sid] = w
                self.streams.move_to_end(sid)
                while len(self.streams) > MAX_STREAMS:
                    old, _ = self.streams.popitem(last=False)
                    self.gone[old] = f"was let go to make room (past {MAX_STREAMS} streams)"
                    while len(self.gone) > GONE:
                        self.gone.popitem(last=False)
            self.gone.pop(sid, None)
        qid, options = self._question(request)
        last = dict(zip(self.turn_names, d["results"][-1]["probs"]))
        stream = {"stream_id": sid, "chunks": d["results"]}
        if d["first"]:
            stream["preroll_tokens"] = d["preroll"]
        meta = {"format": MODEL_TYPE, "prefix_tokens": len(plan.prefix), "sequences": 1}
        usage = Usage(input_tokens=d["tokens"], output_tokens=len(d["results"]))
        answers = {qid: make_choice(options, [last[o] for o in options])}
        return StreamingResponse(model="", answers=answers, usage=usage, stream=stream), meta

# SPDX-License-Identifier: Apache-2.0
