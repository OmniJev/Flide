"""Dense projections in block float8 (kernels/fp8_block.py, the 128 x 128 blocks of FP8 checkpoints of dense Qwen3.5
models): the product against the same arithmetic in float32 (on a card with float8 products, against the card's own
float8 products), the weight's row slices, merges and tail rows, and the
loader on a small Qwen3.5 checkpoint with its MLP and attention in block float8 and its Gated DeltaNet listed as kept
in 16 bits. Without a GPU in Triton's interpreter, on the CPU.

    PYTHONPATH=. python tests/test_fp8_block.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

FLOAT8 = torch.cuda.is_available() and not torch.version.hip and torch.cuda.get_device_capability() >= (8, 9)
if not FLOAT8:   # no GPU, or one without float8 products (A40, MI210): Triton's interpreter on the CPU
    os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.kernels import fp8_block as fb  # noqa: E402

FP8 = torch.float8_e4m3fn
G = fb.GROUP
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def blocks_of(w: torch.Tensor):
    """[N, K] -> float8 [N, K] and scales [ceil(N / 128), ceil(K / 128)] (amax / 448 a block)."""
    N, K = w.shape
    nb, kb = -(-N // G), -(-K // G)
    s = torch.zeros(nb, kb)
    q = torch.zeros(N, K, dtype=FP8)
    for i in range(nb):
        for j in range(kb):
            b = w[i * G:(i + 1) * G, j * G:(j + 1) * G].float()
            s[i, j] = b.abs().max().clamp(min=1e-10) / 448
            q[i * G:(i + 1) * G, j * G:(j + 1) * G] = (b / s[i, j]).clamp(-448, 448).to(FP8)
    return q, s


def reference(x, q, s):
    """The product in float32 from the rows as the kernel scales them and the dequantized weight."""
    xq, sx = fb.quantize_groups(x)
    K = x.shape[1]
    return (xq.float().cpu() * sx.cpu().repeat_interleave(G, 1)[:, :K]) @ fb.dequantized(q, s, torch.float32).cpu().T


def card_reference(x, q, s):
    """On a card with float8 products: each 128-wide step as the card's own float8 product (cuBLAS through
    torch._scaled_mm), scaled and summed in float32 as the kernel does. The card's float8 products sum in fewer bits
    than float32 (about 1e-4 of the result on an H100), so float32 arithmetic is no reference there."""
    xq, sx = fb.quantize_groups(x)
    M, K = xq.shape
    N = q.shape[0]
    one = torch.ones((), device=x.device)
    sw = s.float().repeat_interleave(G, 0)[:N]
    out = torch.zeros(M, N, device=x.device)
    for j in range(-(-K // G)):
        w = min(G, K - j * G)
        a = torch.zeros(-(-M // 16) * 16, G, dtype=FP8, device=x.device)   # cuBLAS takes float8 sides in 16s
        b = torch.zeros(-(-N // 16) * 16, G, dtype=FP8, device=x.device)
        a[:M, :w] = xq[:, j * G:j * G + w]
        b[:N, :w] = q[:, j * G:j * G + w]
        p = torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
        out += p[:M, :N] * sx[:, j:j + 1] * sw[:, j][None, :]
    return out.cpu()


def products(dev):
    torch.manual_seed(0)
    what = "the card's float8 products" if FLOAT8 else "float32 arithmetic"
    for M, N, K in ((5, 256, 384), (70, 384, 300), (1, 130, 128)):
        q, s = blocks_of(torch.randn(N, K) / 16)
        q, s = q.to(dev), s.to(dev)
        x = torch.randn(M, K, device=dev).to(torch.bfloat16)
        ref = card_reference(x, q, s) if FLOAT8 else reference(x, q, s)
        y32 = fb.Fp8BlockWeight(q, s, None, torch.float32)(x).cpu()
        err = (y32 - ref).abs().max().item()
        check(f"{M}x{K} by {N}x{K}: float32 out against {what}", err <= 1e-5 * max(1.0, ref.abs().max().item()),
              f"max error {err}")
        w = fb.Fp8BlockWeight(q, s, None, torch.bfloat16)
        y = w(x)
        top, rest = w.split(G)
        check(f"{M}x{K} by {N}x{K}: row split", torch.equal(torch.cat([top(x), rest(x)], 1), y))
        check(f"{M}x{K} by {N}x{K}: rows sliced", torch.equal(w[G:](x), y[:, G:]))
        joined = fb.Fp8BlockWeight.joined([fb.Blocks(q[:G], s[:1]), fb.Blocks(q[G:], s[1:])], None, torch.bfloat16)
        check(f"{M}x{K} by {N}x{K}: merged from parts", torch.equal(joined(x), y))
        out = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        w.into(x, out)
        check(f"{M}x{K} by {N}x{K}: written into", torch.equal(out, y))
        tail = torch.randn(3, K, device=dev).to(torch.bfloat16)
        t = fb.Fp8BlockWeight(q, s, tail, torch.bfloat16)(x)
        check(f"{M}x{K} by {N}x{K}: tail rows in 16 bits", torch.equal(t[:, :N], y) and torch.equal(t[:, N:], x @ tail.T))
    q, s = blocks_of(torch.randn(256, 128))
    try:
        fb.Fp8BlockWeight(q, s, None, torch.bfloat16)[64:]
        check("a slice inside a block refused", False)
    except ValueError:
        check("a slice inside a block refused", True)


def checkpoint(d: str, gdn: bool = False):
    """A two-layer Qwen3.5 decoder (Gated DeltaNet, then attention) saved with its MLP and attention in block float8;
    `gdn`: Gated DeltaNet's projections too but its gate projections and convolution, the layout of Qwen's own FP8
    checkpoints (`modules_to_not_convert`)."""
    import transformers
    from safetensors.torch import load_file, save_file

    cfg = transformers.Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, intermediate_size=384, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=128, linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"], tie_word_embeddings=False)
    torch.manual_seed(1)
    transformers.Qwen3_5ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d)
    sd = load_file(f"{d}/model.safetensors")
    out, kept, orig = {}, [], {}
    for k, v in sd.items():
        gdn_fp8 = gdn and ".linear_attn." in k and not any(x in k for x in ("in_proj_a", "in_proj_b", "conv1d"))
        quantized = k.endswith(".weight") and (".mlp." in k or ".self_attn." in k or gdn_fp8) and v.ndim == 2 \
            and "norm" not in k
        if quantized:
            q, s = blocks_of(v)
            out[k], out[k + "_scale_inv"] = q, s
            orig[k] = v
        else:
            out[k] = v
            if ".linear_attn." in k and k.endswith(".weight") and v.ndim == 2:
                kept.append(k[: -len(".weight")])
    save_file(out, f"{d}/model.safetensors")
    c = json.loads(Path(d, "config.json").read_text())
    c["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [G, G],
                                ("modules_to_not_convert" if gdn else "ignored_layers"): ["lm_head", "model.embed_tokens"] + kept}
    Path(d, "config.json").write_text(json.dumps(c))
    return orig


def loader(dev):
    from flide.backbones.qwen35.decoder import Qwen35

    with tempfile.TemporaryDirectory() as d:
        orig = checkpoint(d)
        bb = Qwen35.load(d, device=dev, quantize="fp8")
        w0, w1 = bb._w
        check("block float8 checkpoint: MLP and attention as block float8 weights",
              all(isinstance(w[k], fb.Fp8BlockWeight) for w, k in ((w0, "gate_up"), (w0, "down"), (w1, "gate_up"),
                                                                    (w1, "down"), (w1, "qkv"), (w1, "o"))))
        check("block float8 checkpoint: Gated DeltaNet kept in 16 bits",
              all(isinstance(w0[k], torch.Tensor) and w0[k].dtype == torch.bfloat16 for k in ("in", "out")))
        a = orig["model.layers.1.self_attn.q_proj.weight"]
        b = orig["model.layers.1.self_attn.k_proj.weight"]
        qa, sa = blocks_of(a)
        qb, sb = blocks_of(b)
        qkv = w1["qkv"]
        check("block float8 checkpoint: merged q and k rows and their block scales as stored",
              torch.equal(qkv.q[: a.shape[0] + b.shape[0]].view(torch.uint8).cpu(), torch.cat([qa, qb]).view(torch.uint8))
              and torch.equal(qkv.scales[: (a.shape[0] + b.shape[0]) // G].cpu(), torch.cat([sa, sb])))
        x = torch.randn(3, 256).to(torch.bfloat16)
        ref = x.float() @ fb.dequantized(torch.cat([qa, qb]), torch.cat([sa, sb]), torch.float32).T
        got = qkv(x.to(dev))[:, : a.shape[0] + b.shape[0]].float().cpu()
        check("block float8 checkpoint: the merged product", (got - ref).abs().max().item() < 0.1 * ref.abs().max().item())
        blank = Qwen35.load(d, device=dev, quantize="fp8", loader="none")
        check("no weights: the same block float8 weights, as zeros",
              isinstance(blank._w[1]["qkv"], fb.Fp8BlockWeight) and isinstance(blank._w[0]["in"], torch.Tensor)
              and tuple(blank._w[1]["qkv"].scales.shape) == tuple(qkv.scales.shape))


def loader_gdn(dev):
    from flide.backbones.qwen35.decoder import Qwen35

    with tempfile.TemporaryDirectory() as d:
        orig = checkpoint(d, gdn=True)
        bb = Qwen35.load(d, device=dev, quantize="fp8")
        w0 = bb._w[0]
        check("Qwen's layout: Gated DeltaNet's projections as block float8 weights",
              all(isinstance(w0[k], fb.Fp8BlockWeight) for k in ("in", "out", "gate_up", "down")))
        pre = "model.layers.0.linear_attn."
        a, z = orig[pre + "in_proj_qkv.weight"], orig[pre + "in_proj_z.weight"]
        qa, sa = blocks_of(a)
        qz, sz = blocks_of(z)
        inp = w0["in"]
        sd = __import__("safetensors.torch", fromlist=["load_file"]).load_file(f"{d}/model.safetensors")
        tail = torch.cat([sd[pre + "in_proj_b.weight"], sd[pre + "in_proj_a.weight"]])
        check("Qwen's layout: qkv and z rows as stored, the gate projections as 16-bit tail rows",
              torch.equal(inp.q.view(torch.uint8).cpu(), torch.cat([qa, qz]).view(torch.uint8))
              and torch.equal(inp.scales.cpu(), torch.cat([sa, sz])) and torch.equal(inp.tail.cpu(), tail))
        x = torch.randn(3, 256).to(torch.bfloat16)
        y = inp(x.to(dev)).cpu()
        ref = x.float() @ fb.dequantized(torch.cat([qa, qz]), torch.cat([sa, sz]), torch.float32).T
        n = a.shape[0] + z.shape[0]
        check("Qwen's layout: the merged product and its tail",
              (y[:, :n].float() - ref).abs().max().item() < 0.1 * ref.abs().max().item()
              and torch.equal(y[:, n:], (x.to(dev) @ inp.tail.T).cpu()))


def rules(dev):
    from flide.backbones import quant
    from flide.backbones.qwen35.decoder import Qwen35, _unquantized

    with tempfile.TemporaryDirectory() as d:
        checkpoint(d)
        bb = Qwen35.load(d, device=dev)
        check("block float8 checkpoint without --quantize: read as float8, as stored",
              isinstance(bb._w[1]["qkv"], fb.Fp8BlockWeight))
        for opts, exc, what in (({"quantize": "int8"}, ValueError, "int8"),
                                ({"tp": (0, 2)}, NotImplementedError, "tensor parallel")):
            try:
                Qwen35.load(d, device=dev, **opts)
                ok = False
            except exc:
                ok = True
            check(f"block float8 checkpoint: {what} refused before a weight is read", ok)
    old = os.environ.pop("TRITON_INTERPRET", None)
    try:
        quant.check("fp8", "cpu", "qwen3_5")
        ok = False
    except RuntimeError:
        ok = True
    finally:
        if old is not None:
            os.environ["TRITON_INTERPRET"] = old
    check("float8 on the CPU without Triton's interpreter: refused when loading", ok)
    kept = _unquantized({"ignored_layers": ["model.language_model.layers.0.linear_attn", "re:.*mlp\\.gate$",
                                            "model.language_model.layers.2.self_attn.o_proj"]},
                        [(r"^model\.language_model\.", "model.")])
    check("ignored_layers: a name, a module the name is inside, a re: pattern",
          kept("model.layers.2.self_attn.o_proj") and kept("model.layers.0.linear_attn.in_proj_a")
          and kept("model.layers.5.mlp.gate") and not kept("model.layers.1.linear_attn.in_proj_a")
          and not kept("model.layers.2.self_attn.q_proj") and not kept("model.layers.5.mlp.gate_proj"))


def main():
    gpu = FLOAT8
    if torch.cuda.is_available() and not gpu:
        print("SKIP the products on this GPU (no float8 products): the checks run in Triton's interpreter on the CPU")
    if not gpu:   # the interpreter: tiles as on a card of 99 KB shared memory
        fb.gpu.smem = lambda device=None: 99 * 1024
    dev = "cuda" if gpu else "cpu"
    products(dev)
    loader(dev)
    loader_gdn(dev)
    rules(dev)
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
