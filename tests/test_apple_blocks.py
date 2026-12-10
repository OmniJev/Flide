"""Block attention and midloop on a small random Qwen3.5: the MLX stream's final rows against transformers in
float32, with each question run alone and the repeated layers run by hand."""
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


def _load(d):
    from flide.apple.backbones import qwen35
    from flide.formats.checkpoint import model_config

    return qwen35.load(d, model_config(d), dtype=mx.float32)


def test_bidirectional_stream_matches_each_question_alone(checkpoint):
    import numpy as np

    d, ref = checkpoint
    m = _load(d)
    rng = np.random.default_rng(1)
    sufs = [rng.integers(5, 500, n).tolist() for n in (9, 5)]
    taps = {None: list(range(sum(map(len, sufs))))}
    got = np.array(m.stream(m.prefix([]), sufs, taps, bidirectional=True)[None])
    at = 0
    for s in sufs:
        n = len(s)
        ids = torch.tensor([s])
        mask = {"full_attention": torch.zeros(1, 1, n, n, dtype=torch.float32), "linear_attention": None}
        with torch.no_grad():
            want = ref.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[0].numpy()
            causal = ref.model(input_ids=ids, use_cache=False).last_hidden_state[0].numpy()
        assert not np.allclose(want, causal, rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(got[at:at + n], want, rtol=2e-4, atol=2e-4)
        at += n


@torch.no_grad()
def _midloop_reference(model, ids):
    n = len(ids)
    h = model.embed_tokens(torch.tensor([ids]))
    pos = torch.arange(n)[None, :]
    rope = model.rotary_emb(h, pos.expand(3, 1, n))
    causal = torch.full((1, 1, n, n), float("-inf"), dtype=torch.float32).triu(1)
    h = model.layers[0](h, position_embeddings=rope)
    for _ in range(2):
        start = h.float()
        h = model.layers[1](h, position_embeddings=rope)
        h = model.layers[2](h, position_embeddings=rope)
        h = (start + (h.float() - start) / 2).to(h.dtype)
    h = model.layers[3](h, position_embeddings=rope, position_ids=pos, attention_mask=causal)
    return model.norm(h)[0].numpy()


def test_midloop_matches_repeated_layers(checkpoint):
    import numpy as np

    from flide.apple.stream import Midloop

    d, ref = checkpoint
    m = _load(d)
    ids = list(range(10, 23))
    p, taps = m.prefix([]), {None: list(range(len(ids)))}
    plain = np.array(m.stream(p, [ids], taps)[None])
    m.midloop = Midloop(passes=2, blocks=[(1, 2)])
    got = np.array(m.stream(p, [ids], taps)[None])
    np.testing.assert_allclose(got, _midloop_reference(ref.model, ids), rtol=2e-4, atol=2e-4)
    assert not np.allclose(got, plain, rtol=2e-4, atol=2e-4)


def test_blocks_plan_requires_empty_prefix():
    from types import SimpleNamespace

    from flide.apple.engine import Engine
    from flide.formats.base import Plan, Read

    eng = Engine.__new__(Engine)
    eng.backbone = SimpleNamespace(model=object())
    eng.blocks_ok = True
    with pytest.raises(ValueError, match="block attention.*empty prefix"):
        eng._check(Plan([1], [[2, 3]], (Read(None),), attention="blocks"))

# SPDX-License-Identifier: Apache-2.0

# SPDX-License-Identifier: Apache-2.0
