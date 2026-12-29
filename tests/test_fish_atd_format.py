"""The fish_atd family's plans against the release's AtdStreamingEngine (fishaudio/realtime1-mini-atd at b7cab5a), on
the CPU without weights. The release's engine runs with a model that records what it is fed (each chunk's ids, its
mel window and masks, the context it continues) and answers scripted logits; the family's plans run on an engine that
holds each stream's tokens by key, as runtime.engine does, and reads at each chunk's last token the release's own
row for the same chunk of the same context, after checking that the chunk's ids and window are the release's, bit for
bit. Streams one chunk a part and several, with and without preroll, playing on and off, logits that walk the decode
chain through every rule, and soft (quiet) and hard resets inside and at the end of parts; every chunk's result must be
the release's. Then the refusals.

    REL=<the release's snapshot> python tests/test_fish_atd_format.py
"""
from __future__ import annotations

import base64
import copy
import importlib.util
import io
import json
import os
import random
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

from flide.formats.base import check_limits
from flide.formats.schema import SystemOneRequest
from flide_fish_atd import FishAtd, _Live, _Turn, chain as fchain, mel as fmel

REL = Path(os.environ.get("REL", Path.home() / ".cache/huggingface/hub/models--fishaudio--realtime1-mini-atd/snapshots/"
                          "b7cab5a63786c04922603a924af77d9888cb0bed"))
VOCAB = 252288
FIRST, CHUNK = 5360, 5120
RULES = {"aggregator_fired", "aggregator_suppressed", "orphan_eager_dropped", "orphan_turn_end_dropped",
         "resumed_on_no_turn_as_speak", "resumed_written", "eager_confirm_turn_end", "duplicate_eager_masked",
         "in_turn_event_masked", "silence_timeout_turn_end"}
FIELDS = ("chunk", "engine_chunk", "ctx_chunk", "t_end_s", "state", "raw_token", "aggregated_token", "decoded_token",
          "aggregator_rule", "state_machine_rule", "logits", "probs", "full_vocab_token", "reset_due")


def release():
    """The release's streaming_engine.py, loaded by path with its own audio_mel.py and decode_chain.py."""
    sys.dont_write_bytecode = True   # no __pycache__ in the model folder
    sys.path.insert(0, str(REL))
    spec = importlib.util.spec_from_file_location("atd_streaming_engine", REL / "streaming_engine.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Cache:
    def __init__(self, ctx: int):
        self.ctx, self.chunks = ctx, 0


class Out:
    def __init__(self, logits, cache):
        self.logits, self.past_key_values = logits, cache


class Config:
    def __init__(self, td):
        self.turn_detection = td


class FakeModel(torch.nn.Module):
    """Records each chunk the release feeds (the context, its place there, ids, window, masks) and answers the next
    scripted full-vocabulary logits."""

    def __init__(self, td, script):
        super().__init__()
        self.config = Config(td)
        self.script = script
        self.contexts = -1
        self.records: dict = {}   # (context, its chunk) -> record
        self.pending = None
        self.calls = 0

    def new_cache(self):
        self.contexts += 1
        return Cache(self.contexts)

    def embed(self, input_ids, audio_features, audio_feature_lens, audio_masks, audio_feature_masks):
        self.pending = {"ids": input_ids[0].tolist(), "window": audio_features.detach().clone(),
                        "lens": audio_feature_lens.tolist(), "mask": audio_masks[0].tolist(),
                        "feature_mask": audio_feature_masks.nonzero()[:, 0].tolist()}
        return torch.zeros(1, 8, 4)

    def forward(self, inputs_embeds, past_key_values, use_cache, logits_to_keep):
        assert logits_to_keep == 1 and use_cache and inputs_embeds.shape == (1, 8, 4)
        full = self.script(self.calls)
        self.calls += 1
        rec = {**self.pending, "full": full}
        self.records[(past_key_values.ctx, past_key_values.chunks)] = rec
        past_key_values.chunks += 1
        return Out(full[None, None], past_key_values)


class FakeAutoModel:
    td, script = None, None

    @classmethod
    def from_pretrained(cls, *a, **k):
        return FakeModel(cls.td, cls.script)


def scripted(seed: int, turn_ids: list[int]):
    """Full-vocabulary logits per call: bfloat16 values (ties happen), one or two turn tokens raised in runs so that
    events cross the aggregator's thresholds, now and then a token outside the turn tokens on top."""
    rng = random.Random(seed)
    memo: dict = {}
    last = [0]

    def logits(call: int):
        if call in memo:
            return memo[call]
        g = torch.Generator().manual_seed(seed * 100003 + call)
        full = torch.full((VOCAB,), -20.0)
        turn = torch.randn(8, generator=g) * 2
        mode = rng.random()
        keep = rng.random() < (0.7 if last[0] in (0, 2) else 0.3)   # runs of silence time a turn out
        hot = last[0] = last[0] if keep else rng.choice([0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7])
        turn[hot] += 6 + 4 * rng.random()
        if mode < 0.35:   # a second token close behind: the two-chunk sums and the cooldown decide
            turn[rng.randrange(3, 8)] += 5 + 3 * rng.random()
        if mode > 0.93:   # a tie at the top
            j = (hot + 1 + rng.randrange(7)) % 8
            turn[j] = turn[hot]
        full[torch.tensor(turn_ids)] = turn
        if rng.random() < 0.05:
            full[rng.randrange(VOCAB - 8)] = 40.0
        full = full.to(torch.bfloat16).float()
        memo[call] = full
        return full

    return logits


def request(sid, pcm, playing=False, end=False, names=None, wav=False, **extra):
    if wav:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(pcm.astype("<i2").tobytes())
        audio = {"audio": "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()}
    else:
        audio = {"audio": base64.b64encode(np.asarray(pcm, dtype="<f4").tobytes()).decode(), "audio_format": "f32le"}
    body = {"questions": {"turn": {"type": "choice", "criteria": {n: None for n in names}}}, "stream_id": sid,
            "playing": playing, "end": end, **audio, **extra}
    return SystemOneRequest.model_validate(body)


class FakeEngine:
    """runtime.engine's live streams, as far as the family sees them: each key's start and tokens, the tokens a part's
    branch runs after, the reads at negative positions and the held count as the last output item. A read's row is the
    release's for the same chunk of the same context, once its ids and window are checked against the release's."""

    def __init__(self, fam: FishAtd):
        self.fam = fam
        self.held: dict = {}
        self.contexts: dict = {}   # stream_id -> its keys in the order they came
        self.releases: dict = {}   # stream_id -> the release's FakeModel
        self.matched = 0

    def forward(self, plan):
        s = plan.stream
        sid = s.key.rsplit("#", 1)[0]
        keys = self.contexts.setdefault(sid, [])
        if s.key not in keys:
            keys.append(s.key)
        ctx = keys.index(s.key)
        assert len(plan.suffixes) == 1 and len(plan.prefix) == 1 and plan.attention == "causal"
        held = self.held.get(s.key)
        if held is not None:
            assert held[0] == list(plan.prefix)
        pre = list(plan.prefix) if held is None else held[1]
        new = plan.suffixes[0]
        tokens = pre + new
        assert not s.limit or len(tokens) <= s.limit
        (spans, value), = plan.branch_media
        win = value["mel"]
        assert win.dtype == torch.float32 and win.shape == (len(spans), 128, 300) and win.device.type == "cpu"
        (read,), = [plan.branch_reads(0)]
        assert read.head == "turn" and read.layer is None and len(read.positions) == len(spans)
        model = self.releases[sid]
        rows = []
        for j, q in enumerate(read.positions):
            at = len(tokens) + q
            rec = model.records.get((ctx, (at + 1) // 8 - 1)) if (at + 1) % 8 == 0 else None
            if rec is None:   # a chunk the release ran in another context, or one after tokens the stream lost
                rows.append([0.0] * 8 + [float("nan")])
                continue
            assert spans[j] == (at - 5 - len(pre), 4)
            assert tokens[at - 7: at + 1] == rec["ids"], (sid, ctx, at, tokens[at - 7: at + 1], rec["ids"])
            assert rec["mask"] == [False, False, True, True, True, True, False, False]
            assert rec["lens"] == [300] and rec["feature_mask"] == [35, 36, 37, 38]
            w = win[j]
            assert rec["window"].dtype == torch.float32 and torch.equal(rec["window"].view(torch.int32),
                                                                        w.contiguous().view(torch.int32))
            full = rec["full"]
            rows.append(full[torch.tensor(self.fam.turn_ids)].tolist() + [float(full.argmax())])
            self.matched += 1
        if s.end:
            self.held.pop(s.key, None)
        else:
            self.held[s.key] = (list(plan.prefix), tokens)
        return [[rows], len(pre)]


def respond(fam, eng, req):
    """server.respond: the plan's forward, the family's further plans, then finish."""
    check_limits(fam, req)
    plan = fam.plan(req)
    plans = 1
    while True:
        outs = eng.forward(plan)
        nxt = fam.follow_up(req, plan, outs)
        if nxt is None:
            break
        plan, plans = nxt, plans + 1
    resp, meta = fam.finish(req, plan, outs)
    return resp, plans


def same(rel_results, ours):
    assert len(rel_results) == len(ours), (len(rel_results), len(ours))
    for r, o in zip(rel_results, ours):
        assert set(o) == set(FIELDS), sorted(o)
        for f in FIELDS:
            a, b = getattr(r, f), o[f]
            if f in ("logits", "probs"):
                a, b = tuple(a), tuple(b)
            if f == "reset_due":
                a = None if a is None else dict(a._asdict())
            assert a == b and type(a) is type(b), (f, a, b)


def run_stream(rel, fam, eng, sid, seed, parts, options, wav=False, flags=None, root=REL):
    """One stream fed in parts of the given chunk counts, through the release and the family side by side."""
    td = fam.td
    FakeAutoModel.td, FakeAutoModel.script = td, scripted(seed, fam.turn_ids)
    ropts = {k: v for k, v in options.items()}
    engine = rel.AtdStreamingEngine(str(root), device="cpu", **ropts)
    eng.releases[sid] = engine.model
    rng = random.Random(seed)
    names = list(fam.turn_names)
    rng.shuffle(names)
    seen, plans, resets = [], 0, []
    first = True
    for p, n in enumerate(parts):
        size = FIRST + CHUNK * (n - 1) if first else CHUNK * n
        if wav:
            pcm = np.array([rng.randrange(-20000, 20000) for _ in range(size)], dtype=np.int16)
            samples = pcm.astype(np.float32) * np.float32(1 / 32768)
        else:
            pcm = samples = (np.random.default_rng(seed * 7 + p).standard_normal(size) * 0.1).astype(np.float32)
        playing = [rng.random() < 0.4 for _ in range(n)] if flags is None else flags(p, n)
        if n > 1 and rng.random() < 0.3:
            playing = [playing[0]] * n
        rel_results, at = [], 0
        for k in range(n):
            take = FIRST if first and k == 0 else CHUNK
            rel_results.append(engine.step(samples[at: at + take], playing=playing[k]))
            at += take
        given = playing[0] if len(set(playing)) == 1 and rng.random() < 0.5 else playing
        end = p == len(parts) - 1
        req = request(sid, pcm, given, end, names, wav=wav, **(options if first else {}))
        resp, k = respond(fam, eng, req)
        plans += k
        stream = resp.stream
        same(rel_results, stream["chunks"])
        if not end:   # the frames held: the next window's and the part's, never the stream's whole
            m = fam.streams[sid].mel
            assert m.frames.shape[1] == m.n_frames - m.offset <= fam.enc_frames + fmel.CHUNK_FRAMES * n, \
                (m.offset, m.n_frames, n)
        if first:
            assert stream["preroll_tokens"] == engine.preroll_tokens
        else:
            assert "preroll_tokens" not in stream
        last = rel_results[-1]
        ans = resp.answers["turn"]
        assert set(ans.probabilities) == set(names) and ans.type == "choice"
        assert resp.usage.output_tokens == n
        seen += [x for r in rel_results for x in (r.aggregator_rule, r.state_machine_rule) if x]
        resets += [r.reset_due.reason for r in rel_results if r.reset_due is not None]
        first = False
        assert last.chunk == engine._session_chunk - 1
    assert sid not in fam.streams
    return set(seen), resets, plans


def check_streams(rel, fam):
    eng = FakeEngine(fam)
    rules, resets, plans, chunks = set(), [], 0, 0
    cases = [
        ("one-a-part", 11, [1] * 40, {}),
        ("no-preroll-many", 12, [3, 1, 5, 2, 6, 1, 4, 3, 2, 5, 1, 6],
         {"preroll_chunks": 0, "soft_reset_chunks": 5, "reset_quiet_chunks": 2, "hard_reset_chunks": 11}),
        ("preroll2-speak", 13, [2, 4, 3, 6, 1, 5, 4, 2, 6, 3],
         {"preroll_chunks": 2, "initial_state": "<|background_user_speak|>", "soft_reset_chunks": 3,
          "reset_quiet_chunks": 1, "hard_reset_chunks": 9}),
        ("preroll1-hard-only", 14, [5, 6, 6, 6, 6, 6],
         {"preroll_chunks": 1, "soft_reset_chunks": 5, "reset_quiet_chunks": 100, "hard_reset_chunks": 7}),
        ("no-auto-reset", 15, [4, 5, 3, 6, 2],
         {"preroll_chunks": 1, "auto_reset": False, "soft_reset_chunks": 4, "reset_quiet_chunks": 1,
          "hard_reset_chunks": 30}),
        ("third-party", 16, [1, 1, 2, 1, 3, 1, 1, 2, 1, 1, 4, 1, 1, 2, 1, 1],
         {"initial_state": "<|background_third_party|>", "soft_reset_chunks": 2, "reset_quiet_chunks": 1,
          "hard_reset_chunks": 5}),
    ]
    for sid, seed, parts, opts in cases:
        for extra in range(4):   # more seeds of each, so the rules and resets all come up
            r, z, k = run_stream(rel, fam, eng, f"{sid}.{extra}", seed + 100 * extra, parts, opts)
            rules |= r
            resets += z
            plans += k
            chunks += sum(parts)
    r, z, k = run_stream(rel, fam, eng, "wav", 21, [2, 1, 3], {"preroll_chunks": 0}, wav=True)
    plans += k
    chunks += 6
    # the decode chain's settings read from the config: no cooldown and a short silence timeout (with the defaults a
    # duplicate eager is never masked)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for f in ("tokenizer.json", "tokenizer_config.json", "mel_calibration.json"):
            (root / f).symlink_to(REL / f)
        cfg = json.loads((REL / "config.json").read_text())
        cfg["turn_detection"]["decode_defaults"].update({"tol": 0, "max_silent_chunks": 2, "k_confirm": 3,
                                                         "theta": 0.5, "voice_rearm": []})
        (root / "config.json").write_text(json.dumps(cfg))
        other = FishAtd(str(root))
        eng2 = FakeEngine(other)
        for extra in range(3):
            r, z, k = run_stream(rel, other, eng2, f"config.{extra}", 51 + extra, [1, 3, 2, 1, 4, 1, 1, 5, 2, 2, 1, 3],
                                 {"preroll_chunks": 2, "soft_reset_chunks": 6, "reset_quiet_chunks": 2,
                                  "hard_reset_chunks": 13}, root=root)
            rules |= r
            resets += z
            plans += k
            chunks += 26
        eng.matched += eng2.matched
    assert rules >= RULES, sorted(RULES - rules)
    assert {"quiet", "hard"} <= set(resets), set(resets)
    assert plans > sum(len(c[2]) for c in cases) * 4 + 3 + 36   # some parts ran a further plan after a reset in them
    print(f"streams: {chunks} chunks, {eng.matched} reads matched the release's, {plans} plans; rules {len(rules)}; "
          f"resets {sorted(set(resets))} x{len(resets)}")


def interleaved(rel, fam):
    """Parts of three streams in turn: each one's host state is its own."""
    eng = FakeEngine(fam)
    specs = [("x", 31, {}), ("y", 32, {"preroll_chunks": 0, "soft_reset_chunks": 2, "reset_quiet_chunks": 1,
                                         "hard_reset_chunks": 6}), ("z", 33, {"preroll_chunks": 3})]
    engines, done = {}, 0
    for sid, seed, opts in specs:
        FakeAutoModel.td, FakeAutoModel.script = fam.td, scripted(seed, fam.turn_ids)
        engines[sid] = rel.AtdStreamingEngine(str(REL), device="cpu", **opts)
        eng.releases[sid] = engines[sid].model
    for p in range(8):
        for sid, seed, opts in specs:
            n = 1 + (p + seed) % 3
            first = p == 0
            size = FIRST + CHUNK * (n - 1) if first else CHUNK * n
            pcm = (np.random.default_rng(seed * 31 + p).standard_normal(size) * 0.05).astype(np.float32)
            playing = [(p + k) % 3 == 0 for k in range(n)]
            rel_results, at = [], 0
            for k in range(n):
                take = FIRST if first and k == 0 else CHUNK
                rel_results.append(engines[sid].step(pcm[at: at + take], playing=playing[k]))
                at += take
            resp, _ = respond(fam, eng, request(sid, pcm, playing, p == 7, fam.turn_names, **(opts if first else {})))
            same(rel_results, resp.stream["chunks"])
            done += n
    print(f"interleaved: three streams, {done} chunks")


def raises(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return str(e)
    raise AssertionError(f"no refusal ({text})")


def refusals(rel, fam):
    names = fam.turn_names
    eng = FakeEngine(fam)
    FakeAutoModel.td, FakeAutoModel.script = fam.td, scripted(41, fam.turn_ids)
    z = np.zeros
    first = lambda n=1: z(FIRST + CHUNK * (n - 1), np.float32)
    rels: dict = {}

    def go(req):
        return respond(fam, eng, req)

    def ok(sid, pcm, playing=False, end=False, **opts):
        """A part the release and the family both take, with the same results."""
        if sid not in rels:
            rels[sid] = rel.AtdStreamingEngine(str(REL), device="cpu", **opts)
            eng.releases[sid], eng.contexts[sid] = rels[sid].model, []
        e = rels[sid]
        n = (pcm.size - FIRST) // CHUNK + 1 if e._session_chunk == 0 else pcm.size // CHUNK
        flags = playing if isinstance(playing, list) else [playing] * n
        res, at = [], 0
        for k in range(n):
            take = FIRST if e._session_chunk == 0 else CHUNK
            res.append(e.step(pcm[at: at + take], playing=flags[k]))
            at += take
        same(res, go(request(sid, pcm, playing, end, names=names, **opts))[0].stream["chunks"])

    for n in (CHUNK, FIRST + 1, FIRST - 1, FIRST + CHUNK + 240, 0):
        raises(lambda: go(request("r", z(n, np.float32), names=names)), "a stream's first part holds 5360")
    ok("r", first())
    for n in (FIRST, CHUNK + 1, CHUNK - 1, 240):
        raises(lambda: go(request("r", z(n, np.float32), names=names)), "holds 5120 samples a chunk")
    raises(lambda: go(request("r", z(CHUNK, np.float32), names=names, preroll_chunks=4)),
           "preroll_chunks: a stream's options come with its first part")
    raises(lambda: go(request("r", z(CHUNK, np.float32), names=names, auto_reset=True, soft_reset_chunks=3)),
           "auto_reset, soft_reset_chunks: a stream's options")
    raises(lambda: go(request("r", z(2 * CHUNK, np.float32), [True], names=names)), "playing: true or false")
    raises(lambda: go(request("r", z(CHUNK, np.float32), [1], names=names)), "playing: true or false")
    bad = z(CHUNK, np.float32)
    bad[7] = np.nan
    raises(lambda: go(request("r", bad, names=names)), "not finite")
    raises(lambda: go(request("r", z(CHUNK, np.float32), names=names[:7] + ("other",))), "eight turn tokens")
    raises(lambda: go(request("r", z(CHUNK, np.float32), names=names, audio_format="s16le")), "audio_format")
    ok("r", z(2 * CHUNK, np.float32), [False, True])   # the refusals left the stream as it was

    # the engine let the stream go and forgot it: fewer tokens held than the family expects
    key = next(k for k in eng.held if k.startswith("r#"))
    eng.held.pop(key)
    raises(lambda: go(request("r", z(CHUNK, np.float32), names=names)), "the engine held 1 tokens of its context, 56")
    assert "r" not in fam.streams
    raises(lambda: go(request("r", z(CHUNK, np.float32), names=names)), "lost its place in the engine")
    del rels["r"]
    ok("r", first(2))   # opened again
    ok("r", z(CHUNK, np.float32), end=True)
    assert "r" not in fam.streams and "r" not in fam.gone

    # the options: the release's checks, its words
    for opts, text in (({"preroll_chunks": -1}, "preroll_chunks must be >= 0, got -1"),
                       ({"initial_state": "<|user_turn_end|>"}, "must be a background token"),
                       ({"hard_reset_chunks": 2001}, "hard_reset_chunks (2001) exceeds maximum (2000)"),
                       ({"hard_reset_chunks": 900}, "hard_limit (900) must exceed soft_limit (906)"),
                       ({"soft_reset_chunks": 10, "hard_reset_chunks": 10}, "hard_limit (10) must exceed")):
        try:
            rel.AtdStreamingEngine(str(REL), device="cpu", **opts)
            raise AssertionError(opts)
        except ValueError as e:
            assert text in str(e), (text, str(e))
            ours = raises(lambda: go(request("o", first(), names=names, **opts)), text)
            assert ours == str(e), (ours, str(e))
    raises(lambda: go(request("o", first(), names=names, preroll_chunks=2.0)), "preroll_chunks: a whole number")
    raises(lambda: go(request("o", first(), names=names, auto_reset=1)), "auto_reset: true or false")
    assert "o" not in fam.streams

    # past the hard limit with auto_reset off, and a preroll as long as the context: refused where the release raises
    for sid, opts, parts, text in (
            ("h", {"preroll_chunks": 1, "auto_reset": False, "soft_reset_chunks": 2, "hard_reset_chunks": 4}, [3, 1],
             "context chunk 4 reached hard_reset_chunks (4)"),
            ("h1", {"preroll_chunks": 0, "auto_reset": False, "soft_reset_chunks": 1, "hard_reset_chunks": 5}, [2, 4],
             "context chunk 5 reached hard_reset_chunks (5)"),
            ("h2", {"preroll_chunks": 3, "soft_reset_chunks": 1, "hard_reset_chunks": 3}, [2],
             "context chunk 3 reached hard_reset_chunks (3)")):
        for n in parts[:-1]:
            ok(sid, first(n) if sid not in rels else z(n * CHUNK, np.float32), **(opts if sid not in rels else {}))
        e = rels.get(sid) or rel.AtdStreamingEngine(str(REL), device="cpu", **opts)
        last = z(parts[-1] * CHUNK, np.float32) if sid in rels else first(parts[-1])
        try:
            at = 0
            for k in range(parts[-1]):
                take = FIRST if e._session_chunk == 0 else CHUNK
                e.step(last[at: at + take])
                at += take
            raise AssertionError("the release ran past its hard limit")
        except RuntimeError as exc:
            assert text in str(exc), str(exc)
        raises(lambda: go(request(sid, last, names=names, **({} if sid in rels else opts))), text)

    # an audio file: 16 kHz only
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(8000)
        f.writeframes(z(FIRST, "<i2").tobytes())
    req = SystemOneRequest.model_validate({"questions": {"t": {"type": "choice", "criteria": dict.fromkeys(names)}},
                                           "stream_id": "w", "audio": base64.b64encode(buf.getvalue()).decode()})
    raises(lambda: go(req), "8000 Hz")
    print("refusals: sample counts, options after the first part, playing, audio, the question, held tokens, "
          "the release's option checks, the hard limit")


def bits(t: torch.Tensor) -> torch.Tensor:
    """A float32 tensor's bits, so that NaNs compare too."""
    return t.contiguous().view(torch.int32)


def check_head():
    """The head as the engine calls it, once a replay on every row read with it (`rows_together`): products of 16 rows,
    the last block padded with zeros, the logits in the weight's dtype, then float32. Per row the turn tokens' logits
    within the dtype's rounding of a float64 product and the argmax a token at that product's top; a row's nine
    numbers the same bits alone, in any order, among other rows at other places of their blocks and beside a row whose
    logits are not finite; NaN for the argmax of that row. On the CPU, and on a GPU when there is one. (The release's
    [1, hidden] product may differ from a block's row in the last bits.)"""
    g = torch.Generator().manual_seed(5)
    ids = [3, 999, 17, 400, 401, 5, 6, 7]
    same = []
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        for dtype, rel in ((torch.bfloat16, 2 ** -7), (torch.float32, 2 ** -23)):   # two roundings: product, bias
            w = (torch.randn(1000, 64, generator=g) * 0.2).to(dtype)
            for bias in (None, (torch.randn(1000, generator=g) * 0.1).to(dtype)):
                head = _Turn(w.to(dev), None if bias is None else bias.to(dev), ids)
                assert head.rows_together is True
                h = torch.randn(37, 64, generator=g).to(dtype)   # three blocks, the last padded
                out = head(h.to(dev)).cpu()
                assert out.dtype == torch.float32 and out.shape == (37, 9)
                exact = h.double() @ w.double().T + (0 if bias is None else bias.double())
                size = h.double().abs() @ w.double().abs().T + (0 if bias is None else bias.double().abs())
                tol = rel * exact.abs() + 64 * 2 ** -24 * size   # the result's rounding, float32 sums over 64
                err = (out[:, :8].double() - exact[:, ids]).abs() - tol[:, ids]
                assert (err <= 0).all(), (dev, dtype, err.max().item())
                pick, top = out[:, 8].long(), exact.argmax(dim=1)
                assert torch.equal(out[:, 8], pick.float())
                short = exact.max(dim=1).values - exact.gather(1, pick[:, None])[:, 0]
                assert (short <= tol.gather(1, pick[:, None])[:, 0] + tol.gather(1, top[:, None])[:, 0]).all(), dtype

                def rows(x):
                    return bits(head(x.to(dev)).cpu())

                for r in range(37):
                    assert torch.equal(rows(h[r: r + 1]), bits(out[r: r + 1])), (dev, dtype, r)
                order = torch.randperm(37, generator=g)
                assert torch.equal(rows(h[order]), bits(out[order])), (dev, dtype)
                other = torch.randn(50, 64, generator=g).to(dtype)
                for at in (5, 16, 21):
                    assert torch.equal(rows(torch.cat([other[:at], h, other[at:]]))[at: at + 37], bits(out)), \
                        (dev, dtype, at)
                assert head(h[:0].to(dev)).shape == (0, 9)
                bad = h.clone()
                bad[2, 0] = float("inf")
                got = head(bad.to(dev)).cpu()
                keep = [r for r in range(37) if r != 2]
                assert torch.isnan(got[2, 8]) and torch.equal(bits(got[keep]), bits(out[keep])), (dev, dtype)
                if dev == "cpu":
                    one = torch.stack([torch.nn.functional.linear(h[r: r + 1][None], w, bias)[0, -1].float()[ids]
                                       for r in range(37)])
                    same.append(f"{str(dtype)[6:]}{'' if bias is None else ' with a bias'}: "
                                + ("the same bits" if torch.equal(one, out[:, :8]) else
                                   f"max |diff| {(one - out[:, :8]).abs().max().item():.3g}"))
    print(f"head: 16-row blocks within the dtype's rounding of a float64 product, every row's numbers its own "
          f"({', '.join(['cpu'] + (['cuda'] if torch.cuda.is_available() else []))})")
    print(f"info head: blocks against the release's one-row product on this CPU: {'; '.join(same)}")


def check_fork(fam):
    """A part's copy of a stream's host state (_Live.fork, explicit copies of the decode chain) starts as a deep copy
    would and moves on alone: stepping its decode chain and its mel leaves the stream's as they were."""
    rng = random.Random(3)

    def chain_state(x):
        return copy.deepcopy([vars(x.aggregator), vars(x.state_machine), vars(x.reset_policy)])

    def walk(x, n):
        for _ in range(n):
            raw = rng.choice(fam.turn_names)
            agg, _ = x.aggregator.step(raw, tuple(rng.random() for _ in fam.turn_names))
            x.state_machine.step(agg)
            x.reset_policy.check_after_chunk(raw, not x.state_machine.turn, rng.randrange(8))

    live = _Live(fam, fam._options({"soft_reset_chunks": 3, "hard_reset_chunks": 50, "reset_quiet_chunks": 1}))
    for k in range(12):
        live.mel.append(np.random.default_rng(k).standard_normal(FIRST if k == 0 else CHUNK).astype(np.float32))
    walk(live, 40)
    before, frames, n = chain_state(live), live.mel.frames.copy(), live.mel.n_frames
    fork = live.fork()
    assert chain_state(fork) == before
    for _ in range(6):
        walk(fork, 7)
        fork.mel.drop_before(fork.mel.n_frames - 300)
        fork.mel.append(np.ones(CHUNK, dtype=np.float32))
    assert chain_state(fork) != before and chain_state(live) == before
    assert live.mel.n_frames == n and np.array_equal(live.mel.frames, frames) and fork.mel.n_frames > n
    print("fork: a part's copy of the decode chain and the mel moves on alone")


def main():
    if not (REL / "streaming_engine.py").is_file():
        print(f"SKIP: the release's code is not at {REL} (REL)")
        return
    torch.set_num_threads(4)
    rel = release()
    rel.AutoModel = FakeAutoModel
    fam = FishAtd(str(REL))
    assert fam.turn_names == tuple(fchain.TURN_TOKEN_ORDER)
    check_head()
    check_fork(fam)
    check_streams(rel, fam)
    interleaved(rel, fam)
    refusals(rel, fam)
    print("ALL PASS")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
