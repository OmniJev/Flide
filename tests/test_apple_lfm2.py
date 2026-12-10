"""The MLX engine's LFM2 decoder (flide/apple/backbones/lfm2.py) on a small random checkpoint, on any machine MLX
installs on (its CPU backend off a Mac): the question stream after a prefix gives each question the hidden states
transformers gives the prefix and that question as one sequence, in float32, with the prefix whole, in chunks or
absent."""
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from transformers import Lfm2Config, Lfm2ForCausalLM

    cfg = Lfm2Config(
        vocab_size=512, hidden_size=128, intermediate_size=384, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, conv_L_cache=3, layer_types=["conv", "full_attention", "conv", "full_attention"],
        block_auto_adjust_ff_dim=True, block_ffn_dim_multiplier=1.5, block_multiple_of=64, norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Lfm2ForCausalLM(cfg).float().eval()
    with torch.no_grad():   # every weight off its initial value, the norms too
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    d = tmp_path_factory.mktemp("lfm2")
    model.save_pretrained(d)
    return str(d), model


def _reference(model, ids, layer=None):
    with torch.no_grad():
        out = model.model(input_ids=torch.tensor([ids]), output_hidden_states=layer is not None)
    return (out.last_hidden_state if layer is None else out.hidden_states[layer])[0].numpy()


def _load(d):
    from flide.apple.backbones import lfm2
    from flide.formats.checkpoint import model_config

    return lfm2.load(d, model_config(d), dtype=mx.float32)


def test_question_stream_matches_each_question_alone(checkpoint):
    import numpy as np

    d, ref = checkpoint
    m = _load(d)
    rng = np.random.default_rng(1)
    prefix = rng.integers(5, 500, 37).tolist()
    sufs = [rng.integers(5, 500, n).tolist() for n in (9, 1, 14, 2)]
    ends = np.cumsum([len(s) for s in sufs]) - 1
    starts = [0] + list(ends[:-1] + 1)
    got = m.stream(m.prefix(prefix), sufs, {None: [int(e) for e in ends], 2: [int(s) for s in starts]})
    for i, s in enumerate(sufs):
        np.testing.assert_allclose(np.array(got[None][i]), _reference(ref, prefix + s)[-1], rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(np.array(got[2][i]), _reference(ref, prefix + s, layer=2)[len(prefix)],
                                   rtol=2e-4, atol=2e-4)


def test_prefix_in_chunks_and_no_prefix(checkpoint, monkeypatch):
    import numpy as np

    from flide.apple import stream

    d, ref = checkpoint
    m = _load(d)
    rng = np.random.default_rng(2)
    prefix = rng.integers(5, 500, 50).tolist()
    s = rng.integers(5, 500, 6).tolist()
    monkeypatch.setattr(stream, "CHUNK", 16)   # the prefix in four chunks, each convolution from the last one's tail
    got = m.stream(m.prefix(prefix), [s], {None: [len(s) - 1]})
    np.testing.assert_allclose(np.array(got[None][0]), _reference(ref, prefix + s)[-1], rtol=2e-4, atol=2e-4)
    alone = m.stream(stream.Prefix(0, [None] * len(m.layers)), [s, s[:3]], {None: [len(s) - 1, len(s) + 2]})
    np.testing.assert_allclose(np.array(alone[None][0]), _reference(ref, s)[-1], rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(np.array(alone[None][1]), _reference(ref, s[:3])[-1], rtol=2e-4, atol=2e-4)

# SPDX-License-Identifier: Apache-2.0
