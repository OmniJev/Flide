"""Native Ministral 3 reads against Transformers on CUDA: YaRN positions and Llama 4's query scale past the original
context, in causal, prefix-both-ways and blocks packing, CUDA graphs and cached KV."""
from __future__ import annotations

from tempfile import TemporaryDirectory

from test_qwen2 import check_graphs  # also sets the float32 Triton precision for the comparisons

import torch
from transformers import Ministral3Config, Ministral3ForCausalLM

from flide.backbones import get
from flide.formats.base import FINAL, Read
from flide.runtime.pack import Job, pack

CONTEXT = 16   # the original context: the reads below run well past it, where the query scale is above 1


def reference_reads(decoder, jobs, positions, device):
    out = []
    for job in jobs:
        for suffix in job.suffixes:
            ids = torch.tensor([job.prefix + suffix], device=device)
            n, prefix = ids.shape[-1], len(job.prefix)
            allowed = torch.ones((n, n), dtype=torch.bool, device=device).tril()
            if job.blocks or job.prefix_two_way:
                allowed[:prefix, :prefix] = True
            if job.blocks:
                allowed[prefix:, prefix:] = True
            hidden = decoder(ids, attention_mask=allowed[None, None], use_cache=False).last_hidden_state
            out.append(hidden[0, list(positions)])
    return torch.cat(out)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    rope = {"rope_type": "yarn", "rope_theta": 1e6, "factor": 16.0, "original_max_position_embeddings": CONTEXT,
            "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.3}
    config = Ministral3Config(vocab_size=128, hidden_size=256, intermediate_size=384, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=128,
                              max_position_embeddings=16 * CONTEXT, rope_parameters=rope, attn_implementation="sdpa")
    reference = Ministral3ForCausalLM(config).eval()
    for layer in reference.model.layers:   # sharp attention, so a missing query scale shows
        layer.self_attn.q_proj.weight.normal_(std=0.06)
        layer.self_attn.k_proj.weight.normal_(std=0.06)
    with TemporaryDirectory() as path:
        reference.save_pretrained(path)
        backbone = get("ministral3").load(path, dtype="float32")
    reference.to(device)
    weight, bias = backbone.output_head()
    assert bias is None
    torch.testing.assert_close(weight, reference.lm_head.weight, atol=0, rtol=0)

    positions = (-1, 0, -2)
    reads = (Read(None, FINAL, positions), Read(None, 0, positions))
    jobs = [Job([13, 4, 9], [[4, 6, 8], [7, 5, 12]], [reads] * 2),
            Job(list(range(1, 79)), [[4, 9, 7], [33, 21, 28]], [reads] * 2, blocks=True),
            Job([i % 120 + 1 for i in range(150)], [[38, 19, 7]], [reads], prefix_two_way=True)]
    expected = reference_reads(reference.model, jobs, positions, device)
    actual = backbone.forward(pack(jobs, device))[FINAL]
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)

    beta, backbone.query_beta = backbone.query_beta, None   # the same reads without the scale miss by far more
    unscaled = backbone.forward(pack(jobs, device))[FINAL]
    backbone.query_beta = beta
    assert (unscaled - expected).abs().max() > 1e-2, "the reads past the original context miss no query scale"
    check_graphs(backbone, device)
    print("PASS Ministral 3 packed reads (YaRN, query scale past the original context), CUDA graphs and cached KV")


if __name__ == "__main__":
    if not torch.cuda.is_available():   # it runs the kernels on a GPU
        print("SKIP: needs a GPU")
        raise SystemExit(0)
    main()

# SPDX-License-Identifier: Apache-2.0
