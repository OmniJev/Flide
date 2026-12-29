"""fish_atd's audio encoder (plugins/fish_atd/flide_fish_atd/encoder.py) against the release's FishAtdAudioEncoder
(fishaudio/realtime1-mini-atd at b7cab5a, its code read from the local HuggingFace cache), random weights, on the CPU:
every row of a window the same bits as the release's in float32 (the release runs float32 on the CPU) and in bfloat16,
for a window of zeros, of noise and of noise left-padded with zeros, on the release's shapes with fewer layers and on
small encoders with a sliding window and with none; a window's rows the same bits encoded alone, at every slot of the
encoder's fixed group of windows and in a later group, beside other windows or the group's zero padding. With a GPU,
the same through the encoder's CUDA graph, against the eager forward of the same group. Then the
trunk loaded without weights on a small checkpoint: the decoder transformers' Qwen3.5 text model, its rotary table and
forward the same bits as the release's FishAtdTextModel with the same weights (Flide's own kernels need a GPU), the
output head the token embeddings, the media rows' shape.

    PYTHONPATH=$PWD:$PWD/plugins/fish_atd CUDA_VISIBLE_DEVICES= python tests/test_fish_atd_encoder.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

REVISION = "b7cab5a63786c04922603a924af77d9888cb0bed"
REL = Path(os.environ.get("FISH_ATD_RELEASE", Path.home() / ".cache/huggingface/hub/models--fishaudio--realtime1-mini-atd"
                          / "snapshots" / REVISION))
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def release(name: str):
    """A module of the release's code, by path, under its own name (its imports of each other then resolve)."""
    if name in sys.modules:
        return sys.modules[name]
    for dep in {"audio_encoder_fish_atd": ["configuration_fish_atd"],
                "modeling_fish_atd": ["configuration_fish_atd", "audio_encoder_fish_atd"]}.get(name, []):
        release(dep)
    sys.dont_write_bytecode = True   # no __pycache__ in the model folder
    spec = importlib.util.spec_from_file_location(name, REL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def diff(a, b) -> str:
    return f"max |diff| {(a.float() - b.float()).abs().max().item():.3g}" if a.shape == b.shape else \
        f"shapes {tuple(a.shape)} {tuple(b.shape)}"


REAL = {"num_mel_bins": 128, "d_model": 1280, "encoder_layers": 2, "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120, "output_dim": 2560, "downsample_hidden_size": 480, "max_source_positions": 32000,
        "n_window": 50, "n_window_infer": 800, "conv_block_limit": 500, "pe_mode": "rope", "rope_base": 10000,
        "attention_segment_mode": "sample", "attention_window_size": [255, 0],
        "first_layer_attention_window_size": None, "proj_hidden_dim": None}
SMALL_SLIDING = dict(REAL, d_model=64, encoder_layers=3, encoder_attention_heads=4, encoder_ffn_dim=96, output_dim=48,
                     downsample_hidden_size=8, first_layer_attention_window_size=[7, 0], proj_hidden_dim=80)
SMALL_WHOLE = dict(SMALL_SLIDING, attention_window_size=[-1, -1], first_layer_attention_window_size=None,
                   proj_hidden_dim=None, attention_segment_mode="block")
TURN = {"chunk_frames": 300, "chunk_encoder_frames": [35, 39]}


def windows() -> dict:
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(128, 300, generator=g) * 0.6 - 0.3
    padded = torch.randn(128, 300, generator=g) * 0.6
    padded[:, :170] = 0   # a window near its context's start: zeros before it, as history_window pads
    return {"zeros": torch.zeros(128, 300), "noise": noise, "left-padded": padded,
            "loud": torch.randn(128, 300, generator=g) * 2.0 + 1.0}


def release_encoder(c: dict, seed: int):
    cfg = release("configuration_fish_atd")
    enc = release("audio_encoder_fish_atd")
    torch.manual_seed(seed)
    m = enc.FishAtdAudioEncoder(cfg.FishAtdAudioEncoderConfig(**c, chunk_frames=300, chunk_encoder_frames=[35, 39]))
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "layer_norm" in name or "ln_post" in name:   # LayerNorms away from their initial ones and zeros
                p.add_(torch.randn_like(p) * 0.1)
    return m.eval().requires_grad_(False)


def others(count: int, seed: int) -> torch.Tensor:
    """Windows to share a group with the one under test: noise of several loudnesses, some left-padded with zeros."""
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(count, 128, 300, generator=g) * torch.rand(count, 1, 1, generator=g) * 3
    for i in range(0, count, 3):
        out[i, :, : 30 * i % 300] = 0
    return out


def release_groups(rel, ws: list, batch: int) -> torch.Tensor:
    """The release's rows [35, 39) of each window of `ws` from its own call over several windows, `batch` windows a
    call and the last call's padded with windows of zeros, as the encoder groups them: the products then take as many
    rows on both sides, which is what their bits follow on some machines (x86's CPU products, GPUs)."""
    pad = -len(ws) % batch
    ws = list(ws) + [torch.zeros_like(ws[0])] * pad
    rows = []
    for a in range(0, len(ws), batch):
        h = rel(torch.cat(ws[a: a + batch], dim=1), torch.tensor([300] * batch)).hidden_states
        rows += [h[39 * i + 35: 39 * i + 39] for i in range(batch)]
    return torch.cat(rows[: len(ws) - pad])


def slots(ours, w: torch.Tensor, alone: torch.Tensor, seed: int) -> list:
    """Where the rows of window `w` differ from `alone` (its rows encoded by itself): at every slot of a group of
    `ours.batch`, beside other windows or the zero padding, and in the next group."""
    b = ours.batch
    bad = []
    pool = others(2 * b + 2, seed)
    for at in range(b):
        for fill in sorted({at + 1, b}):   # the group ends after it (zero padding beyond), or full
            group = torch.cat([pool[:at], w[None], pool[at: fill - 1]])
            if not torch.equal(ours.encode(group)[4 * at: 4 * at + 4], alone):
                bad.append((at, fill))
    group = torch.cat([pool[: b + 1], w[None], pool[b + 1: b + 2]])   # slot 1 of the second group, two groups
    if not torch.equal(ours.encode(group)[4 * (b + 1): 4 * (b + 2)], alone):
        bad.append((b + 1, b + 3))
    return bad


def encoder_case(name: str, c: dict, dtype=torch.float32, seed: int = 1, batch: int = 8):
    from flide_fish_atd.encoder import AudioEncoder, encoder_frames

    enc = release("audio_encoder_fish_atd")
    rel = release_encoder(c, seed).to(dtype)
    rel._reset_non_persistent_buffers()   # as the release's from_pretrained leaves it: the rotary table in bfloat16
    ours = AudioEncoder.place({"audio_encoder_config": c, "turn_detection": TURN},
                              {k: v.clone() for k, v in rel.state_dict().items()}, "cpu", dtype, batch=batch)
    tag = f"{name} {str(dtype).replace('torch.', '')}, groups of {batch}"
    check(f"{tag}: 39 encoder frames a window, as the release counts them",
          encoder_frames(300) == ours.n == int(enc.get_feat_extract_output_lengths(300)) == 39)
    if c.get("pe_mode") == "rope":
        check(f"{tag}: the release's rotary table (bfloat16)",
              ours.freqs_cis.dtype == rel.freqs_cis.dtype == torch.bfloat16 and torch.equal(ours.freqs_cis,
                                                                                             rel.freqs_cis[:39]))
    ws = windows()
    with torch.inference_mode():
        for wn, w in ws.items():
            ref = rel(w, torch.tensor([300])).hidden_states
            got = ours(w.to(dtype)[None])[0]
            check(f"{tag}, {wn}: all 39 rows the release's bits", torch.equal(got, ref), diff(got, ref))
            one = ours.encode(w[None])
            grouped = release_groups(rel, [w], batch)
            check(f"{tag}, {wn}: encode gives rows [35, 39), {str(one.dtype)[6:]}, the release's over a group as large",
                  one.dtype == dtype and torch.equal(one, grouped), diff(one, grouped))
            if not torch.equal(one, ref[35:39]):
                print(f"info {tag}, {wn}: encode against the release's window alone: {diff(one, ref[35:39])}")
            bad = slots(ours, w, one, seed=len(wn))
            check(f"{tag}, {wn}: the same bits at every slot of a group, beside other windows or zeros, and in the "
                  f"next group", not bad, f"differs at (slot, windows) {bad}")
        stack = torch.stack(list(ws.values()))
        together = ours.encode(stack)
        alone = torch.cat([ours.encode(w[None]) for w in ws.values()])
        check(f"{tag}: {len(ws)} windows in one call, the rows of each alone", torch.equal(together, alone),
              diff(together, alone))
        grouped = release_groups(rel, list(ws.values()), batch)
        check(f"{tag}: {len(ws)} windows in one call, the release's rows of each over groups as large",
              torch.equal(together, grouped), diff(together, grouped))
        packed = rel(torch.cat(list(ws.values()), dim=1), torch.tensor([300] * len(ws))).hidden_states
        packed = torch.cat([packed[39 * i + 35: 39 * i + 39] for i in range(len(ws))])
        print(f"info {tag}: the release's own call over {len(ws)} windows packed, against each alone: "
              f"{'the same bits' if torch.equal(packed, together) else diff(packed, together)}")


TEXT = {"model_type": "fish_atd_text", "vocab_size": 320, "hidden_size": 64, "intermediate_size": 96,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4, "full_attention_interval": 4, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "attn_output_gate": True, "use_qk_norm": True, "layernorm_zero_centered_gamma": True,
        "rotary_interleaved": False, "attention_bias": False, "tie_word_embeddings": True,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0, "rope_type": "default"},
        "max_position_embeddings": 262144, "mamba_ssm_dtype": "float32", "pad_token_id": 0, "eos_token_id": 1,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"], "mlp_layer_types": ["dense"] * 4}


def trunk_case():
    from flide_fish_atd.trunk import FishAtdTrunk, check_text

    cfg = release("configuration_fish_atd")
    try:
        mod = release("modeling_fish_atd")
    except Exception as exc:   # noqa: BLE001
        mod = None
        print(f"info: the release's modeling_fish_atd does not import with this transformers ({exc!r})")
    with tempfile.TemporaryDirectory() as d:
        os.environ["FLIDE_CACHE"] = str(Path(d) / "cache")
        model = Path(d) / "model"
        model.mkdir()
        raw = {"model_type": "fish_atd", "tie_word_embeddings": True, "text_config": TEXT,
               "audio_encoder_config": dict(SMALL_SLIDING, output_dim=64), "turn_detection": TURN}
        (model / "config.json").write_text(json.dumps(raw))
        bb = FishAtdTrunk.load(str(model), device="cpu", dtype="float32", loader="none")
        lm = bb.lm
        check("trunk: the decoder is transformers' Qwen3.5 text model, read from the text_config",
              type(lm).__name__ == "Qwen3_5TextModel" and bb.num_layers == 4 and bb.layer_types == TEXT["layer_types"]
              and lm.embed_tokens.weight.shape == (320, 64))
        w, b = bb.output_head()
        check("trunk: the output head is the token embeddings (tied), no bias",
              w is lm.embed_tokens.weight and b is None)
        att = lm.layers[3].self_attn
        check("trunk: gated attention with q and k norms, zero-centred norms",
              att.q_proj.weight.shape[0] == 2 * 4 * 32 and type(att.q_norm).__name__ == "Qwen3_5RMSNorm"
              and type(lm.layers[0].input_layernorm).__name__ == "Qwen3_5RMSNorm"
              and type(lm.norm).__name__ == "Qwen3_5RMSNorm" and att.o_proj.bias is None)
        rows = bb.embed_media([{"mel": torch.zeros(2, 128, 300)}, {"mel": torch.zeros(1, 128, 300)}])
        check("trunk: media rows of three windows [12, hidden] in the decoder type",
              tuple(rows.shape) == (12, 64) and rows.dtype == torch.float32)
        refused = []
        for key, value in (("rotary_interleaved", True), ("attn_output_gate", False),
                           ("layernorm_zero_centered_gamma", False), ("tie_word_embeddings", False)):
            try:
                check_text(dict(TEXT, **{key: value}))
            except NotImplementedError:
                refused.append(key)
        check("trunk: a text_config Qwen3.5 would read otherwise is refused", len(refused) == 4, refused)
        if mod is None:
            return
        tc = cfg.FishAtdTextConfig(**{k: v for k, v in TEXT.items() if k != "model_type"})
        tc._attn_implementation = "sdpa"
        torch.manual_seed(3)
        ref = mod.FishAtdTextModel(tc).float().eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.copy_(torch.randn_like(p) * 0.2)
            for name, p in ref.named_parameters():
                if name.endswith("A_log"):
                    p.copy_(torch.rand_like(p) * 2 - 1)
            missing, unexpected = lm.load_state_dict(ref.state_dict(), strict=False)
        check("trunk: the release's text model tensors are the decoder's, name for name", not missing and not unexpected,
              f"missing {missing}, unexpected {unexpected}")
        lm.config._attn_implementation = "sdpa"
        T = 13
        for start in (0, 4096):
            pos = torch.arange(start, start + T)
            x = torch.zeros(1, T, 64)
            rc, rs = ref.rotary_emb(x, pos[None])
            fc, fs = lm.rotary_emb(x, pos.view(1, 1, T).expand(3, 1, T))   # as Qwen35._inputs calls it
            check(f"trunk: rotary cos and sin at positions {start}..{start + T - 1}, the release's bits",
                  torch.equal(rc, fc) and torch.equal(rs, fs), f"{diff(rc, fc)}, {diff(rs, fs)}")
        ids = torch.randint(2, 320, (1, T), generator=torch.Generator().manual_seed(5))
        with torch.inference_mode():
            h_ref = ref(input_ids=ids, use_cache=False).last_hidden_state
            h_got = lm(input_ids=ids, use_cache=False).last_hidden_state
            check("trunk: transformers' Qwen3.5 on the text_config, the release's text model's hidden states",
                  torch.equal(h_ref, h_got), diff(h_ref, h_got))
            check("trunk: logits through the tied head, the release's",
                  torch.equal(h_ref @ ref.embed_tokens.weight.T, h_got @ w.T))


def gpu_case():
    """With a GPU: the encoder from its CUDA graph (the release's shapes with 2 layers in bfloat16 and float32, the
    small sliding-window one in bfloat16), the graph's rows the eager forward's of the same groups, and a window's rows
    the same bits at every slot of a group and in the next group as alone."""
    from flide_fish_atd.encoder import AudioEncoder

    if not torch.cuda.is_available():
        print("info: no GPU, so the CUDA graph's checks did not run")
        return
    for name, c, dtype in (("release shapes, 2 layers", REAL, torch.bfloat16),
                           ("release shapes, 2 layers", REAL, torch.float32),
                           ("small, sliding window [7, 0] in layer 0", SMALL_SLIDING, torch.bfloat16)):
        state = {k: v.clone() for k, v in release_encoder(c, 1).state_dict().items()}
        ours = AudioEncoder.place({"audio_encoder_config": c, "turn_detection": TURN}, state, "cuda", dtype)
        tag = f"GPU {name} {str(dtype).replace('torch.', '')}, groups of {ours.batch}"
        ws = torch.cat([torch.stack(list(windows().values())), others(ours.batch, 7)])
        eager = ours.encode(ws)
        ours.capture_graphs()
        graphed = ours.encode(ws)
        check(f"{tag}: the graph's rows the eager forward's", torch.equal(graphed, eager), diff(graphed, eager))
        bad = {}
        for i in range(ws.shape[0]):
            b = slots(ours, ws[i], ours.encode(ws[i: i + 1]), seed=i)
            if b:
                bad[i] = b
        check(f"{tag}: {ws.shape[0]} windows, each the same bits at every slot of a group, beside other windows or "
              f"zeros, and in the next group", not bad, f"differs (window: (slot, windows)) {bad}")


def main():
    if not (REL / "audio_encoder_fish_atd.py").is_file():
        print(f"SKIP: the release's code is not at {REL} (FISH_ATD_RELEASE)")
        return
    torch.set_num_threads(min(8, torch.get_num_threads()))
    encoder_case("release shapes, 2 layers", REAL)
    encoder_case("release shapes, 2 layers", REAL, dtype=torch.bfloat16)
    encoder_case("small, sliding window [7, 0] in layer 0", SMALL_SLIDING, batch=3)
    encoder_case("small, sliding window [7, 0] in layer 0", SMALL_SLIDING, dtype=torch.bfloat16, batch=3)
    encoder_case("small, whole-window attention", SMALL_WHOLE)
    encoder_case("small, whole-window attention", SMALL_WHOLE, dtype=torch.bfloat16, batch=1)
    gpu_case()
    trunk_case()
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
