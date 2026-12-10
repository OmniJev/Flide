"""The pieces of flash-linear-attention 0.6.0 (MIT license, THIRD_PARTY_NOTICES) that kernels/gdn.py builds on for
Qwen3.5's linear-attention layers: the gate's cumulative sum within chunks, each chunk's solved (I + A)^-1 and the L2
norm of heads other than 128 wide. The module layout is fla's, so autotuner picks recorded under fla's names still
apply (runtime/kcache.py). Imported only when a model has such layers: its utilities ask the GPU on import."""

# SPDX-License-Identifier: MIT
