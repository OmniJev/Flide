"""A function of a few tensors run from CUDA graphs, one per shape of its inputs: the vision towers, whose pictures come
in any size."""
from __future__ import annotations

import logging
from collections import OrderedDict

import torch

from .parallel import capture_mode, capturing

log = logging.getLogger("flide.graphs")

# Patches of one run past which it goes eagerly: there the kernels take the time, not their launches, so a graph saves
# nothing, and it would hold its work space for good (a 4096 x 4096 picture's: 3 GB)
MOST = 8192


class ShapeGraphs:
    """Graphs made when a shape is first met, in one memory pool; beyond `max_graphs` the least recently used one goes.
    No request fails for want of a graph: one that finds no memory for its pool leaves its shape, and those as large,
    to run eagerly."""

    def __init__(self, max_graphs: int = 8):
        self.max_graphs = max_graphs
        self.most = MOST
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: OrderedDict = OrderedDict()   # key -> (graph, its inputs, its outputs, what it runs)

    def run(self, key, make, *inputs):
        """What `make()` returns, called on `inputs`, the first of them [..., patches, values]. `key` tells the shapes
        apart. The outputs may be the graph's own memory: the caller copies what it keeps past the next run."""
        entry = self.graphs.get(key)
        if entry is None:
            fn, patches = make(), inputs[0][..., 0].numel()
            entry = self._capture(fn, patches, inputs) if patches <= self.most else None
            if entry is None:
                return fn(*inputs)
            self.graphs[key] = entry
            while len(self.graphs) > self.max_graphs:
                self.graphs.popitem(last=False)
        else:
            self.graphs.move_to_end(key)
        graph, held, out, _ = entry
        for buf, x in zip(held, inputs):
            buf.copy_(x)
        graph.replay()
        return out

    def _capture(self, fn, patches: int, inputs) -> tuple | None:
        held = [x.clone() for x in inputs]
        for _ in range(2):   # compiles what is not compiled yet and allocates the libraries' scratch memory
            fn(*held)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with capturing(graph, self.pool, capture_mode()):
                out = fn(*held)
            torch.cuda.synchronize()
            return graph, held, out, fn
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            log.warning("CUDA graph (vision, %d patches) not captured (%s: %s); pictures of that size or more run "
                        "eagerly", patches, type(exc).__name__, str(exc)[:200])
        self.most = patches - 1
        del graph, held
        self.graphs.clear()   # a pool keeps what a failed capture took until its last graph goes
        self.pool = torch.cuda.graph_pool_handle()
        torch.cuda.empty_cache()
        return None

# SPDX-License-Identifier: Apache-2.0
