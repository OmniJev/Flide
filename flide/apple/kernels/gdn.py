"""The Gated DeltaNet recurrence over segments of one token stream, each segment from the same starting state.

A request's questions run end to end in one stream after its state (the prefix): every question's stretch starts
from the state the prefix left, so one launch runs all of them, one SIMD group per (segment, value head, value row).
The prefix itself is one segment, and its final state is saved for the questions.

The Metal kernel is adapted from mlx-lm's gated_delta.py (the one-value-row-per-SIMD-group kernel), under its license:

    MIT License. Copyright (c) 2023 Apple Inc.

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of
    the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
    WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
    COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Changes: segments with their own start and length in one launch, one starting state shared by all of them, float32
inputs, the final state written only when asked. With 128-dim keys, mlx-lm's packed kernel's layout (eight value rows a
SIMD group, four lanes a row, each lane 32 state elements in registers, the same reduction tree) with those changes.
"""
from __future__ import annotations

import mlx.core as mx

_BODY = """
    auto n = thread_position_in_grid.z;
    auto seg = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;
    auto start = starts[seg];
    auto T = lens[seg];

    // q, k: [N, Hk, Dk]; v, y: [N, Hv, Dv]; g, beta: [N, Hv]; state_in: [Hv, Dv, Dk]
    auto q_ = q + start * Hk * Dk + hk_idx * Dk;
    auto k_ = k + start * Hk * Dk + hk_idx * Dk;
    auto v_ = v + start * Hv * Dv + hv_idx * Dv;
    auto y_ = y + start * Hv * Dv + hv_idx * Dv;
    auto g_ = g + start * Hv;
    auto beta_ = beta + start * Hv;

    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;
    auto i_state = state_in + (hv_idx * Dv + dv_idx) * Dk;

    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
      state[i] = i_state[n_per_t * dk_idx + i];
    }
    for (int t = 0; t < T; ++t) {
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] * g_[hv_idx];
        kv_mem += state[i] * k_[s_idx];
      }
      kv_mem = simd_sum(kv_mem);
      auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] + k_[s_idx] * delta;
        out += state[i] * q_[s_idx];
      }
      out = simd_sum(out);
      if (thread_index_in_simdgroup == 0) {
        y_[dv_idx] = out;
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y_ += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
"""

_SAVE = """
    auto o_state = state_out + ((seg * Hv + hv_idx) * Dv + dv_idx) * Dk;
    for (int i = 0; i < n_per_t; ++i) {
      o_state[n_per_t * dk_idx + i] = state[i];
    }
"""

_PACKED = """
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    auto n = thread_position_in_grid.z;
    auto seg = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    auto start = starts[seg];
    auto T = lens[seg];

    auto lane = thread_index_in_simdgroup;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto dv_idx = thread_position_in_grid.y * rows_per_simdgroup + lane / lanes_per_row;

    auto q_ = q + start * Hk * Dk + hk_idx * Dk + lane_in_row * values_per_lane;
    auto k_ = k + start * Hk * Dk + hk_idx * Dk + lane_in_row * values_per_lane;
    auto v_ = v + start * Hv * Dv + hv_idx * Dv;
    auto y_ = y + start * Hv * Dv + hv_idx * Dv;
    auto g_ = g + start * Hv;
    auto beta_ = beta + start * Hv;
    auto i_state = state_in + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = i_state[i];
    }
    for (int t = 0; t < T; ++t) {
      float gt = g_[hv_idx];
      float part[partials_per_lane];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * k_[e];
        }
        part[pb] = acc;
      }
      float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1);
      kv_mem += simd_shuffle_xor(kv_mem, 2);
      auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] + k_[e] * delta;
          acc += state[e] * q_[e];
        }
        part[pb] = acc;
      }
      float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      if (lane_in_row == 0) {
        y_[dv_idx] = out;
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y_ += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
"""

_PACKED_SAVE = """
    auto o_state = state_out + ((seg * Hv + hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    for (int i = 0; i < values_per_lane; ++i) {
      o_state[i] = state[i];
    }
"""

_kernels: dict[tuple[bool, bool], object] = {}


def _kernel(save: bool, packed: bool = False):
    if (save, packed) not in _kernels:
        name = "flide_gdn_segments" + ("_packed" if packed else "") + ("_save" if save else "")
        body, tail = (_PACKED, _PACKED_SAVE) if packed else (_BODY, _SAVE)
        _kernels[save, packed] = mx.fast.metal_kernel(
            name=name, input_names=["q", "k", "v", "g", "beta", "state_in", "starts", "lens"],
            output_names=["y", "state_out"] if save else ["y"], source=body + (tail if save else ""))
    return _kernels[save, packed]


PACKED = True   # the packed layout where it applies (128-dim keys, value rows in eights); False: the original one


def on_metal() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def recur(q, k, v, g, beta, state, starts: list[int], lens: list[int], save: bool = False):
    """y [N, Hv, Dv] for the stream (float32), and with `save` each segment's final state [S, Hv, Dv, Dk].
    q, k [N, Hk, Dk] (q carries the read-out scale) and v [N, Hv, Dv] in float32 or the model's dtype (the kernel
    reads them into float32), g (the decay) and beta [N, Hv] float32; state [Hv, Dv, Dk] float32, the state every
    segment starts from."""
    N, Hk, Dk = k.shape
    Hv, Dv = v.shape[1:]
    if not on_metal() or Dk % 32 or Dv % 4:
        return _recur_ops(q, k, v, g, beta, state, starts, lens, save)
    S = len(starts)
    packed = PACKED and Dk == 128 and Dv % 8 == 0
    out = _kernel(save, packed)(
        inputs=[q, k, v, g, beta, state, mx.array(starts, dtype=mx.int32), mx.array(lens, dtype=mx.int32)],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv // 8, S * Hv) if packed else (32, Dv, S * Hv), threadgroup=(32, 2, 1) if packed else (32, 4, 1),
        output_shapes=[(N, Hv, Dv)] + ([(S, Hv, Dv, Dk)] if save else []),
        output_dtypes=[mx.float32] + ([mx.float32] if save else []))
    return (out[0], out[1]) if save else (out[0], None)


def _recur_ops(q, k, v, g, beta, state, starts, lens, save):
    """The same recurrence with array operations, one token at a time (no Metal: tests on a CPU)."""
    q, k, v = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    Hk, Hv = k.shape[1], v.shape[1]
    if Hv != Hk:
        q, k = mx.repeat(q, Hv // Hk, axis=1), mx.repeat(k, Hv // Hk, axis=1)
    ys, finals = [], []
    for b, n in zip(starts, lens):
        s = state
        for t in range(b, b + n):
            s = s * g[t][:, None, None]
            kv = (s * k[t][:, None, :]).sum(-1)
            delta = (v[t] - kv) * beta[t][:, None]
            s = s + k[t][:, None, :] * delta[:, :, None]
            ys.append((s * q[t][:, None, :]).sum(-1))
        finals.append(s)
    return mx.stack(ys), (mx.stack(finals) if save else None)


COMPILE = True   # the elementwise chains fused by mx.compile (one pass over each array, the same operations in order)


def _normalize(q, k, scale, eps):
    q = q.astype(mx.float32)
    k = k.astype(mx.float32)
    q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + eps) * scale
    k = k * mx.rsqrt((k * k).sum(-1, keepdims=True) + eps)
    return q, k


def _decay(A_log, a, dt_bias):
    x = a.astype(mx.float32) + dt_bias
    soft = mx.logaddexp(x, mx.zeros_like(x))
    return mx.exp(-mx.exp(A_log) * soft)


_normalize_c = mx.compile(_normalize, shapeless=True)
_decay_c = mx.compile(_decay, shapeless=True)


def normalize(q, k, eps: float = 1e-6):
    """q and k L2-normalized over the head dimension (sum of squares plus eps under the root, as the checkpoint's
    reference does), q also scaled by the head dimension's inverse root: in float32 for float32 inputs, else in their
    dtype by the fast RMS norm with eps over the dimension (mlx-lm's normalize_qk, the same formula)."""
    d = q.shape[-1]
    if q.dtype != mx.float32:
        return mx.fast.rms_norm(q, None, eps / d) * (1.0 / d), mx.fast.rms_norm(k, None, eps / d) * (d ** -0.5)
    scale = mx.array(d ** -0.5, dtype=mx.float32)
    return (_normalize_c if COMPILE else _normalize)(q, k, scale, mx.array(eps, dtype=mx.float32))


def decay(A_log, a, dt_bias):
    """The per-token decay exp(-exp(A_log) * softplus(a + dt_bias)), float32."""
    return (_decay_c if COMPILE else _decay)(A_log, a, dt_bias)

# SPDX-License-Identifier: Apache-2.0 AND MIT
