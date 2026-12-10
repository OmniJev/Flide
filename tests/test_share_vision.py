"""Qwen3.5's `share_vision` without a GPU: sequences that each hold their own dict around one request's pixel tensor
take its features from one run of the tower over it alone, on the packed path (one call) and through the vision graphs
(one call per sequence, `memo` kept across them); the embeddings are those of running the tower on each sequence's
pictures alone; another request's pixels run on their own; the backbone without it runs the tower as before.

    python tests/test_share_vision.py
"""
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.backbones.qwen35.decoder import Qwen35  # noqa: E402

IMG, VID, D = 7, 8, 4
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def tower(pv: torch.Tensor) -> torch.Tensor:
    """A stand-in tower: each patch row to D features that depend on the row alone."""
    return pv[:, :1] * torch.arange(1, D + 1, dtype=pv.dtype) + pv.sum(1, keepdim=True)


class Vlm:
    def __init__(self):
        self.config = types.SimpleNamespace(image_token_id=IMG, video_token_id=VID)
        self.calls = []

    def get_image_features(self, pv, grid, return_dict=True):
        self.calls.append(pv.shape[0])
        return types.SimpleNamespace(pooler_output=(tower(pv),))


class Graphs:
    def __init__(self):
        self.calls = []

    def __call__(self, pv, grid):
        self.calls.append(pv.shape[0])
        return tower(pv)


def backbone(share: bool) -> Qwen35:
    bb = object.__new__(Qwen35)
    bb.vlm, bb.device, bb.share_vision = Vlm(), torch.device("cpu"), share
    return bb


def request(n_rows: int, patches: int, seed: int):
    """n_rows sequences of one request, each its own dict around the same pixel tensor, and their token ids."""
    g = torch.Generator().manual_seed(seed)
    pv = torch.randn(patches, 3, generator=g)
    grid = torch.tensor([[1, 1, patches]])
    ids = [torch.tensor([1, 2] + [IMG] * patches + [3]) for _ in range(n_rows)]
    return [{"pixel_values": pv, "image_grid_thw": grid, "row": i} for i in range(n_rows)], ids


def alone(seq_ids: torch.Tensor, v: dict) -> torch.Tensor:
    """A sequence's embeddings with its pictures' features from the tower on them alone."""
    h = torch.zeros(seq_ids.shape[0], D)
    return h.masked_scatter((seq_ids == IMG)[:, None], tower(v["pixel_values"]))


def main():
    va, ia = request(3, 5, 0)
    vb, ib = request(2, 4, 1)
    visions, ids = va + vb, ia + ib
    flat = torch.cat(ids)
    want = torch.cat([alone(i, v) for i, v in zip(ids, visions)])

    bb = backbone(True)
    got = bb.encode_vision(flat, torch.zeros(flat.shape[0], D), visions)
    check("packed: the tower runs once per pixel tensor, on it alone", bb.vlm.calls == [5, 4], bb.vlm.calls)
    check("packed: every sequence's embeddings as from its pictures alone", torch.equal(got, want))

    bb, graphs, memo = backbone(True), Graphs(), {}
    got = torch.cat([bb.encode_vision(i, torch.zeros(i.shape[0], D), [v], graphs=graphs, host_ids=i.tolist(),
                                      memo=memo) for i, v in zip(ids, visions)])
    check("graphs: one tower run per pixel tensor across the sequences' calls", graphs.calls == [5, 4], graphs.calls)
    check("graphs: every sequence's embeddings as from its pictures alone", torch.equal(got, want))

    bb, graphs = backbone(True), Graphs()
    for i, v in zip(ids, visions):
        bb.encode_vision(i, torch.zeros(i.shape[0], D), [v], graphs=graphs)
    check("graphs without a memo: a run per call", graphs.calls == [5] * 3 + [4] * 2, graphs.calls)

    bb = backbone(False)
    got = bb.encode_vision(flat, torch.zeros(flat.shape[0], D), visions)
    check("without share_vision: one tower run over every sequence's pixels, as before",
          bb.vlm.calls == [3 * 5 + 2 * 4], bb.vlm.calls)
    check("without share_vision: the same embeddings (the stand-in tower reads each row alone)", torch.equal(got, want))

    bb = backbone(True)
    try:
        bb.encode_vision(ia[0][:-2], torch.zeros(ia[0].shape[0] - 2, D), va[:1])
        check("a placeholder count that does not match the features: refused", False, "no error")
    except ValueError as e:
        check("a placeholder count that does not match the features: refused", "placeholder" in str(e), e)

    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
