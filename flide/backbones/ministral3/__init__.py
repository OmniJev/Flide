"""Ministral 3 text checkpoints on the shared full-attention Qwen runtime: no biases or query and key norms, YaRN
positions, and every rotated query scaled by 1 + beta * log(1 + floor(position / original context)), Llama 4's
long-context factor (1 within the original context), as transformers' Ministral3Attention applies it. Its residual
stream is kept in float32 (each norm still outputs 16 bits), which brings its 16-bit answers nearer float32. On Hopper
its attention runs kernels/attention_sm90.py (attention.hopper_config)."""
import torch
from transformers import Ministral3ForCausalLM

from ...kernels import attention
from ..qwen2 import Qwen2


class Ministral3(Qwen2):
    model_types = text_types = ("ministral3",)
    # its decision checkpoints read whole documents as sequences of their own, one per question: from this many tokens
    # in all they run packed at their exact lengths (Engine._eager), not in flat rounds padded to the graph ladder
    alone_eager_tokens = 2048
    stream_dtype = torch.float32

    @staticmethod
    def _architecture(config):
        return Ministral3ForCausalLM

    def __init__(self, model, cuda_graphs: bool = False, tensor_parallel: bool = False):
        super().__init__(model, cuda_graphs=cuda_graphs, tensor_parallel=tensor_parallel)
        self.attn_cfg = attention.hopper_config(self.device, self.dtype, self.head_dim) or self.attn_cfg
        rope = self.config.rope_parameters
        self.query_beta = rope.get("llama_4_scaling_beta")
        self.query_context = rope.get("original_max_position_embeddings")

    def _query_scale(self, positions):
        if not self.query_beta:
            return None
        return (1 + self.query_beta * torch.log(1 + torch.floor(positions / self.query_context))).to(self.dtype)

# SPDX-License-Identifier: Apache-2.0
