"""The MLX engine (flide/apple) on a small random Qwen3.5 checkpoint, on any machine MLX installs on (its CPU
backend off a Mac): the question stream after a prefix gives each question the hidden states transformers gives the
prefix and that question as one sequence, in float32; 8-bit weights stay close; device "mlx" picks the MLX engine."""
import sys

import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(
        vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1]},
        tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():   # every weight off its initial value, the norm offsets and the decay parameters too
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    d = tmp_path_factory.mktemp("qwen35")
    model.save_pretrained(d)
    return str(d), model


def _reference(model, ids, layer=None):
    with torch.no_grad():
        out = model.model(input_ids=torch.tensor([ids]), output_hidden_states=layer is not None)
    return (out.last_hidden_state if layer is None else out.hidden_states[layer])[0].numpy()


def _load(d, bits=None):
    from flide.apple.backbones import qwen35
    from flide.formats.checkpoint import model_config

    return qwen35.load(d, model_config(d), dtype=mx.float32, bits=bits)


def test_question_stream_matches_each_question_alone(checkpoint):
    import numpy as np

    d, ref = checkpoint
    m = _load(d)
    rng = np.random.default_rng(1)
    prefix = rng.integers(5, 500, 37).tolist()
    sufs = [rng.integers(5, 500, n).tolist() for n in (9, 1, 14, 5)]
    p = m.prefix(prefix)
    ends = np.cumsum([len(s) for s in sufs]) - 1
    starts = [0] + list(ends[:-1] + 1)
    taps = {None: [int(e) for e in ends], 2: [int(s) for s in starts]}
    got = m.stream(p, sufs, taps)
    for i, s in enumerate(sufs):
        want = _reference(ref, prefix + s)[-1]
        np.testing.assert_allclose(np.array(got[None][i]), want, rtol=2e-4, atol=2e-4)
        want2 = _reference(ref, prefix + s, layer=2)[len(prefix)]
        np.testing.assert_allclose(np.array(got[2][i]), want2, rtol=2e-4, atol=2e-4)


def test_prefix_in_chunks_and_no_prefix(checkpoint, monkeypatch):
    import numpy as np

    from flide.apple import stream

    d, ref = checkpoint
    m = _load(d)
    rng = np.random.default_rng(2)
    prefix = rng.integers(5, 500, 50).tolist()
    s = rng.integers(5, 500, 6).tolist()
    monkeypatch.setattr(stream, "CHUNK", 16)   # the prefix in four chunks
    got = m.stream(m.prefix(prefix), [s], {None: [len(s) - 1]})
    np.testing.assert_allclose(np.array(got[None][0]), _reference(ref, prefix + s)[-1], rtol=2e-4, atol=2e-4)
    alone = m.stream(stream.Prefix(0, [None] * len(m.layers)), [s, s[:3]], {None: [len(s) - 1, len(s) + 2]})
    np.testing.assert_allclose(np.array(alone[None][0]), _reference(ref, s)[-1], rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(np.array(alone[None][1]), _reference(ref, s[:3])[-1], rtol=2e-4, atol=2e-4)


def test_prefix_keeps_only_its_state(checkpoint, monkeypatch):
    """The prefix holds its keys and values, conv tails and states, nothing of the chunks' work (a sliced tail would
    keep its chunk's whole input: 400 tokens x 384 inputs x 4 bytes in each DeltaNet layer here): the memory freed
    when it goes, against its own arrays (the growth over the call also counts what a first call allocates for good,
    the convolution's and the fused chains' kernels)."""
    import gc

    import numpy as np

    from flide.apple import stream

    d, _ = checkpoint
    m = _load(d)
    mx.eval(m.parameters())
    monkeypatch.setattr(stream, "CHUNK", 400)
    p = m.prefix(np.random.default_rng(3).integers(5, 500, 800).tolist())
    mx.eval([x for st in p.layers for x in st])
    held = sum(x.nbytes for st in p.layers for x in st)
    gc.collect()
    mx.clear_cache()
    with_p = mx.get_active_memory()
    del p
    gc.collect()
    mx.clear_cache()
    pinned = with_p - mx.get_active_memory()
    assert pinned <= held + 64 * 1024, (pinned, held)


@pytest.mark.parametrize("dv", [128, 96])
def test_packed_recurrence_matches_the_operations(dv):
    """The Metal recurrence at 128-dim keys (the packed layout the real checkpoints take; the tiny model's 32-dim keys
    take the other) against the same recurrence in array operations: outputs and saved states, three segments from a
    shared state, grouped value heads."""
    import numpy as np

    from flide.apple.kernels import gdn

    if not gdn.on_metal():
        pytest.skip("the Metal kernels need a Mac's GPU")
    rng = np.random.default_rng(7)
    lens = [5, 37, 1]
    starts = [0, 5, 42]
    N, Hk, Hv, Dk = sum(lens), 2, 4, 128
    f = lambda *shape, scale=1.0: mx.array((rng.standard_normal(shape) * scale).astype(np.float32))
    q, k = gdn.normalize(f(N, Hk, Dk), f(N, Hk, Dk))
    v = f(N, Hv, dv)
    g = mx.array(rng.uniform(0.6, 1.0, (N, Hv)).astype(np.float32))
    beta = mx.array(rng.uniform(0.0, 1.0, (N, Hv)).astype(np.float32))
    state = f(Hv, dv, Dk, scale=0.1)
    for save in (False, True):
        y, fin = gdn.recur(q, k, v, g, beta, state, starts, lens, save=save)
        y0, fin0 = gdn._recur_ops(q, k, v, g, beta, state, starts, lens, save)
        np.testing.assert_allclose(np.array(y), np.array(y0), rtol=1e-4, atol=1e-5)
        if save:
            np.testing.assert_allclose(np.array(fin), np.array(fin0), rtol=1e-4, atol=1e-5)


def test_recurrence_reads_the_models_dtype():
    """q, k and v in bfloat16 give the recurrence the same bits as their values in float32 (the kernel reads them into
    float32), and the bfloat16 q/k norm stays within bfloat16 rounding of the float32 one."""
    import numpy as np

    from flide.apple.kernels import gdn

    rng = np.random.default_rng(11)
    lens, starts = [9, 30], [0, 9]
    N, Hk, Hv, Dk, Dv = 39, 2, 4, 128, 128
    f = lambda *shape, scale=1.0: mx.array((rng.standard_normal(shape) * scale).astype(np.float32))
    q32, k32 = f(N, Hk, Dk), f(N, Hk, Dk)
    q16, k16 = gdn.normalize(q32.astype(mx.bfloat16), k32.astype(mx.bfloat16))
    qn, kn = gdn.normalize(q32, k32)
    assert q16.dtype == mx.bfloat16
    np.testing.assert_allclose(np.array(q16.astype(mx.float32)), np.array(qn), rtol=2e-2, atol=1e-3)
    np.testing.assert_allclose(np.array(k16.astype(mx.float32)), np.array(kn), rtol=2e-2, atol=1e-3)
    v16 = f(N, Hv, Dv).astype(mx.bfloat16)
    g = mx.array(rng.uniform(0.6, 1.0, (N, Hv)).astype(np.float32))
    beta = mx.array(rng.uniform(0.0, 1.0, (N, Hv)).astype(np.float32))
    state = f(Hv, Dv, Dk, scale=0.1)
    y16, s16 = gdn.recur(q16, k16, v16, g, beta, state, starts, lens, save=True)
    y32, s32 = gdn.recur(q16.astype(mx.float32), k16.astype(mx.float32), v16.astype(mx.float32), g, beta, state,
                         starts, lens, save=True)
    assert y16.dtype == mx.float32
    assert np.array_equal(np.array(y16), np.array(y32)) and np.array_equal(np.array(s16), np.array(s32))


def test_eight_bit_weights_stay_close(checkpoint):
    import numpy as np

    d, ref = checkpoint
    m = _load(d, bits=8)
    ids = list(range(10, 60))
    got = np.array(m.stream(m.prefix(ids[:40]), [ids[40:]], {None: [9]})[None][0])
    want = _reference(ref, ids)[-1]
    assert not np.allclose(got, want, atol=1e-6)   # the 8-bit weights did load
    assert np.abs(got - want).max() < 0.05 * np.abs(want).max()


def test_mlx_device_picks_the_mlx_engine(monkeypatch):
    from flide.apple import engine as apple_engine
    from flide.runtime import engine, env

    made = []

    class Stub:
        def __init__(self, *args, **kwargs):
            made.append((args, kwargs))

    monkeypatch.setattr(apple_engine, "Engine", Stub)
    e = engine.Engine("some/model", device="mlx")
    assert isinstance(e, Stub) and made[0][1]["device"] == "mlx"
    monkeypatch.setattr(env, "default_device", lambda: "mlx")
    assert isinstance(engine.Engine("some/model"), Stub)


def test_head_rows_read_only_the_label_rows(checkpoint):
    from flide.apple.engine import HeadRows
    from flide.backbones.load import checkpoint_files

    d, ref = checkpoint
    rows = HeadRows(str(checkpoint_files(d)[0]), "model.embed_tokens.weight")
    got = rows.detach().index_select(0, torch.tensor([3, 7, 500]))
    want = ref.model.embed_tokens.weight.detach()[[3, 7, 500]]
    assert torch.equal(got.float(), want.float())


@pytest.fixture(scope="module")
def chat_checkpoint(tmp_path_factory):
    """A small random Qwen3.5 with the real Qwen3.5 tokenizer and chat template (from the local Hub cache)."""
    import shutil

    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    try:
        tok = snapshot_download("Qwen/Qwen3.5-0.8B", local_files_only=True,
                                allow_patterns=["tokenizer*", "chat_template.jinja", "vocab.json", "merges.txt"])
    except Exception:
        pytest.skip("Qwen/Qwen3.5-0.8B's tokenizer is not in the local Hub cache")
    cfg = Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1]},
        tie_word_embeddings=True)
    torch.manual_seed(1)
    model = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    d = tmp_path_factory.mktemp("qwen35chat")
    model.save_pretrained(d)
    for f in __import__("pathlib").Path(tok).iterdir():   # the tokenizer's files only, never the config or weights
        if f.name.startswith("tokenizer") or f.name in ("chat_template.jinja", "vocab.json", "merges.txt"):
            shutil.copy(f, d / f.name)
    return str(d), model


REQUEST = {"state": "The museum opens at nine and closes at five. Tickets cost twelve dollars; children enter free.",
           "questions": {"open": {"type": "noul", "instructions": "Is the museum open at noon?"},
                         "cost": {"type": "choice", "instructions": "What does an adult ticket cost?",
                                  "criteria": {"free": None, "five": "five dollars", "twelve": "twelve dollars"}},
                         "busy": {"type": "score", "instructions": "How busy is it likely to be?",
                                  "criteria": ["quiet", "normal", "packed"]}}}


def test_engine_reads_what_transformers_reads(chat_checkpoint):
    import numpy as np

    from flide.formats.schema import SystemOneRequest
    from flide.runtime.engine import Engine

    d, ref = chat_checkpoint
    eng = Engine(d, device="mlx", dtype="float32")
    req = SystemOneRequest.model_validate(REQUEST)
    plan = eng.format.plan(req)
    outs = eng.run_plans([plan])[0][0]
    rows = eng.format.letter_ids
    for b, s in enumerate(plan.suffixes):
        with torch.no_grad():
            logits = ref(input_ids=torch.tensor([plan.prefix + s])).logits[0, -1]
        want = logits[rows].numpy()
        np.testing.assert_allclose(np.array(outs[b][0][0]), want, rtol=1e-3, atol=1e-3)
    resp, meta = eng.decide(req)
    assert set(resp.answers) == set(REQUEST["questions"]) and meta["path"] == "mlx"


def test_reads_index_the_whole_branch(chat_checkpoint, monkeypatch):
    """A read's positions index its branch, the prefix and then its suffix (backbones/pack.py): rows inside the prefix
    (across its chunks), inside the suffix, from the end, at the final norm and after a layer, as transformers has them."""
    import numpy as np

    from flide.apple import stream
    from flide.formats.base import Plan, Read
    from flide.runtime.engine import Engine

    d, ref = chat_checkpoint
    eng = Engine(d, device="mlx", dtype="float32")
    monkeypatch.setattr(stream, "CHUNK", 256)
    rng = np.random.default_rng(5)
    P = 700
    prefix = rng.integers(5, 400, P).tolist()
    suffixes = [rng.integers(5, 400, 9).tolist(), rng.integers(5, 400, 4).tolist()]
    reads = (Read(None, positions=(0, 5, 300, P - 1, P, P + 2, -1)), Read(None, layer=2, positions=(1, 511, P + 1, -2)))
    outs = eng.run_plans([Plan(prefix, suffixes, reads)])[0][0]
    for b, s in enumerate(suffixes):
        ids = prefix + s
        with torch.no_grad():
            o = ref.model(input_ids=torch.tensor([ids]), output_hidden_states=True)
        for r, (read, h) in enumerate(zip(reads, (o.last_hidden_state[0], o.hidden_states[2][0]))):
            at = [len(ids) + p if p < 0 else p for p in read.positions]
            np.testing.assert_allclose(np.array(outs[b][r]), h[at].numpy(), rtol=2e-3, atol=2e-3)


def test_serve_answers_on_mlx(chat_checkpoint):
    from fastapi.testclient import TestClient

    from flide.api.server import create_app
    from flide.runtime.engine import Engine
    from flide.runtime.online import Batcher

    d, _ = chat_checkpoint
    eng = Engine(d, device="mlx")
    app = create_app(eng, model_name="tiny", batcher=Batcher(eng, planners=2))
    with TestClient(app) as client:
        r = client.post("/v1/systemone", json={"model": "tiny", **REQUEST})
        assert r.status_code == 200, r.text
        ans = r.json()["answers"]
        assert abs(sum(ans["cost"]["probabilities"].values()) - 1) < 1e-4
        r = client.post("/v1/systemone", json={"model": "tiny", **REQUEST,
                                               "images": ["data:image/png;base64,iVBORw0KGgo="]})
        assert r.status_code in (400, 422), r.text


def test_a_failing_plan_fails_alone():
    """A round's plans run one after another; one that raises is answered with its error, the others as usual (the
    batcher reads an exception in a plan's place)."""
    from flide.apple.engine import Engine

    class Stub:
        def _run(self, plan):
            if plan == "bad":
                raise ValueError("bad plan")
            return plan

    outs, paths = Engine.forward_launch(Stub(), ["a", "bad", "b"])
    assert outs[0] == "a" and isinstance(outs[1], ValueError) and outs[2] == "b" and paths == ["mlx"] * 3

# SPDX-License-Identifier: Apache-2.0
