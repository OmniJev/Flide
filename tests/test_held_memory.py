"""The session cache's memory, held from the start (runtime/session.reserve), stays with the allocator while CUDA graphs
are captured, where torch gives every free block back to the device first. A picture's shape that finds no memory for a
graph runs eagerly, in the memory held, and leaves none taken (backbones/captured.py); one too large to gain from a graph
never gets one.

    python tests/test_held_memory.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

M = 2 ** 20
SIZE = 256 * M


def main():
    if not torch.cuda.is_available():
        print("SKIP: needs a GPU")
        return
    from flide.backbones import captured, parallel
    from flide.runtime.session import reserve

    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")

    def capture(fail=False):
        x, y = torch.arange(1024.0, device="cuda"), torch.zeros(1024, device="cuda")
        g = torch.cuda.CUDAGraph()
        with parallel.capturing(g):
            y.copy_(x * 2 + 1)
            if fail:
                y.sum().item()   # a host sync: no capture holds one
        x.add_(1)
        g.replay()
        torch.cuda.synchronize()
        return torch.equal(y, x * 2 + 1)

    def spare():   # what the allocator holds unused, MiB
        return (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / M

    dev = torch.empty(1, device="cuda").device
    part = torch.empty(48 * M, dtype=torch.uint8, device=dev)[:M].clone()   # a free block beside the one held
    torch.empty(SIZE, dtype=torch.uint8, device=dev)
    check("a graph replays what it captured", capture())
    check("with nothing held, a capture gives the free blocks back", spare() < 128, spare())
    held = reserve(SIZE, dev)
    check("held at the start", held.numel() == 2 * M and spare() > 250, spare())
    check("a graph captured beside it replays what it captured", capture())
    check("the cache's memory stays through the capture", spare() > 250, spare())
    before = torch.cuda.current_stream()
    try:
        capture(fail=True)
        check("a host sync fails the capture", False)
    except RuntimeError:
        check("a failed capture comes back", torch.cuda.current_stream() == before
              and not torch.cuda.is_current_stream_capturing())
    check("and the next one works, the memory still there", capture() and spare() > 250, spare())

    def tower(x):   # works in 64 times what it is given
        return (x.expand(64, -1, -1) * 2).mean(0)

    def picture(patches):
        x = torch.arange(patches * 64.0, device=dev).view(patches, 64) % 1000
        return torch.equal(graphs.run(patches, lambda: tower, x), x * 2)

    graphs, room = captured.ShapeGraphs(), torch.cuda.memory_reserved() + 40 * M
    torch.cuda.set_per_process_memory_fraction(room / torch.cuda.mem_get_info()[1])   # 40 MiB more for this process
    for patches, fits in ((64, True), (8192, False), (64, True), (8192, False), (128, True)):   # 1, 128 or 2 MiB of work
        right = picture(patches)
        check(f"{patches} patches with 40 MiB left for a pool: {'from a graph' if fits else 'eagerly'}",
              right and (patches in graphs.graphs) == fits, list(graphs.graphs))
    check("a capture that found no memory left none taken", torch.cuda.memory_reserved() <= room - 16 * M,
          torch.cuda.memory_reserved() - room)
    torch.cuda.set_per_process_memory_fraction(1.0)
    check("nor is one as large tried again", picture(8192) and 8192 not in graphs.graphs and graphs.most == 8191)
    graphs = captured.ShapeGraphs()
    check("with memory it gets its graph", picture(8192) and 8192 in graphs.graphs)
    check("one past the largest that gains from a graph gets none", picture(8193) and 8193 not in graphs.graphs)
    check("the memory held is still there", spare() > 250, spare())
    held = part = graphs = None   # the graphs' buffers lie in the block too
    torch.cuda.empty_cache()
    check("let go, it goes back to the device", spare() < 128, spare())
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
