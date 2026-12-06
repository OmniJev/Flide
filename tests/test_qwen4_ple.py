"""Qwen4 MoE's n-gram features (PLE) on a packed tree against transformers' own modules (needs a transformers with
qwen4_moe), on the CPU in float32: each branch's text (prefix, then branch) run alone through Qwen4MoeTextPLELayer,
against the same rows of the packed stream through prev_rows, ngram_ids and ple. The texts hold end-of-text tokens
(where the n-grams restart), branches of one and two tokens (whose n-grams and convolution reach into the prefix) and a
prefix shorter than the convolution's reach.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python tests/test_qwen4_ple.py
"""
from __future__ import annotations

import random

import torch


def _config():
    from transformers import Qwen4MoeTextConfig

    return Qwen4MoeTextConfig(
        vocab_size=97, hidden_size=32, num_hidden_layers=4, hc_count=4, hc_lowrank=8, ple_layer_ids=[2],
        ple_embed_dim=32, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=101, split_ngram_parts=4,
        make_ngram_vocab_size_divisible_by=8, ple_conv_kernel_size=4, eos_token_id=5, bos_token_id=5,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, indexer_n_heads=2, indexer_head_dim=16)


@torch.inference_mode()
def main() -> None:
    try:
        import transformers.models.qwen4_moe.modeling_qwen4_moe as M
    except ImportError:
        print("SKIP: needs a transformers with Qwen4")
        return

    from flide.backbones.pack import Job, pack
    from flide.backbones.qwen4.decoder import ngram_ids, ple, prev_rows
    from flide.formats.base import Read

    cfg = _config()
    torch.manual_seed(0)
    mod = M.Qwen4MoeTextPLELayer(cfg, layer_idx=1, ple_layer_index=0).float().eval()
    for name, p in mod.named_parameters():
        p.normal_(0.0, 0.5 if "norm" in name else 0.2)
    eos = cfg.eos_token_id
    rng = random.Random(0)

    def text(n):
        return [eos if rng.random() < 0.12 else rng.randrange(6, cfg.vocab_size) for _ in range(n)]

    jobs = [Job(text(P), [text(n) for n in sizes], [(Read(None),) for _ in sizes])
            for P, sizes in [(3, [1, 2, 12]), (20, [1, 5, 9]), (1, [4]), (40, [2, 30])]]
    b = pack(jobs, torch.device("cpu"))
    ids = b.input_ids.long()
    hc, hid = cfg.hc_count, cfg.hidden_size
    H = torch.randn(b.n_tokens, hc * hid)
    K, dil = mod.conv1d.kernel_size[0], mod.conv1d.dilation[0]
    shifts = sorted({1, 2} | {(K - 1 - k) * dil for k in range(K - 1)})
    prev = prev_rows(b, shifts)
    col = {s: c for c, s in enumerate(shifts)}
    me = torch.arange(b.n_tokens)
    conv_rows = torch.stack([me if (K - 1 - k) * dil == 0 else prev[:, col[(K - 1 - k) * dil]] for k in range(K)], 1)
    table = mod.ple_embedding.ngram_embedding.weight
    rows = ngram_ids(mod.ple_embedding, ids, prev[:, [col[1], col[2]]])
    emb = table.index_select(0, rows.flatten()).view(b.n_tokens, -1)
    out = ple(mod, H, emb, conv_rows)

    worst_ids, worst = 0, 0.0
    pos, job, br = b.positions.long(), b.job.long(), b.branch.long()
    g = 0
    for j, jb in enumerate(jobs):
        for k, s in enumerate(jb.suffixes):
            seq = jb.prefix + s
            here = torch.cat([torch.nonzero((job == j) & (br < 0)).flatten(),
                              torch.nonzero(br == g).flatten()])
            here = here[torch.argsort(pos[here])]
            assert ids[here].tolist() == seq
            x = torch.tensor([seq])
            hist = torch.cat([x.new_full((1, mod.ple_embedding.context_len), eos), x], dim=-1)
            shifted = [mod.ple_embedding._shift_right_ignore_eos(hist, sft) for sft in range(cfg.ngram_size)]
            mine = rows[here]
            want = []
            for n in range(2, cfg.ngram_size + 1):
                a = (n - 2) * cfg.heads_per_ngram
                mixed = shifted[0] * mod.ple_embedding.layer_multipliers[0]
                for q in range(1, n):
                    mixed = torch.bitwise_xor(mixed, shifted[q] * mod.ple_embedding.layer_multipliers[q])
                sizes = mod.ple_embedding.ngram_heads_vocab_sizes[a: a + cfg.heads_per_ngram]
                offs = mod.ple_embedding.ngram_heads_offsets[a: a + cfg.heads_per_ngram]
                want.append(torch.remainder(mixed.unsqueeze(-1), sizes.view(1, 1, -1)) + offs.view(1, 1, -1))
            want = torch.cat(want, dim=-1)[0, -len(seq):]
            worst_ids += int((mine != want).sum())
            ref = mod(H[here].unsqueeze(0), x, None)[0]
            worst = max(worst, float((out[here] - ref).abs().max() / ref.abs().max()))
            g += 1
    ok = worst_ids == 0 and worst <= 1e-5
    print(f"[qwen4 ple] {len(jobs)} jobs, {b.n_branches} branches, {b.n_tokens} tokens: n-gram ids differing "
          f"{worst_ids}, PLE output max relative gap {worst:.2e} (<= 1e-5) {'ok' if ok else 'FAIL'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
