"""Gemma 4 with pictures read both ways, in a micro-batch where another request saves or resumes a session, without a
GPU: the prefix keys then come from the context buffer (source 1), and every query must read exactly the keys it reads
when its request is packed alone. Checked on Gemma4.attention_meta's packed metadata, as
test_gemma4_prefix_attention.py checks it: per query, the keys in its ranges and the keys the metadata shows agree, and
they are the keys of the request alone.

    python tests/test_gemma4_session_images.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from flide.backbones.gemma4 import Gemma4  # noqa: E402
from flide.formats.base import Read  # noqa: E402
from flide.runtime.pack import Job, pack  # noqa: E402

W = 4   # a small window, shorter than the picture, so both its edge and the picture's reach past it are covered
PIC = 999
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")


def picture_job():
    return Job([1, 2] + [PIC] * 7 + [3, 4, 5], [[10, 11], [12, 13, 14, 15, 16, 17]], [(Read(None),)] * 2, vision="image")


def text_job(kind):
    prefix = list(range(20, 32))
    if kind == "save":
        return Job(prefix, [[40, 41]], [(Read(None),)], marks=(8,))
    if kind == "resume":
        return Job(prefix, [[40, 41]], [(Read(None),)], start=6, resume=object())
    return Job(prefix, [[40, 41]], [(Read(None),)])


def metas(jobs):
    b = pack(jobs, "cpu")
    me = SimpleNamespace(config=SimpleNamespace(sliding_window=W), bidir=True, placeholders={PIC}, no_window=False)
    me._block_meta = lambda *a: Gemma4._block_meta(me, *a)
    tok = (b.job.int(), b.branch.int(), b.positions.int())
    return b, Gemma4.attention_meta(me, tok, b.key_ranges, b.input_ids.numpy(), b)


def seen(b, meta, window):
    """{query (job, branch, position): set of keys (job, branch, position)} the kernel reads, and whether the key ranges
    and the metadata agree: source 1 is the context buffer when the batch has one, else the stream; source 2 the stream,
    whose prefix rows a batch with a context buffer reads from the buffer (there only the branch rows count)."""
    q = [x.long() for x in meta.tok]
    k1 = [x.long() for x in meta.k1]
    r = meta.ranges.long()
    agree, out = True, {}
    for km, lo, hi in ((k1, 0, 1), (q, 2, 3)):
        k = torch.arange(km[0].shape[0])[None, :]
        in_range = (k >= r[:, lo:lo + 1]) & (k < r[:, hi:hi + 1])
        vis = (km[0][None, :] == q[0][:, None]) & ((km[1][None, :] == -1) | (km[1][None, :] == q[1][:, None]))
        late = km[2][None, :] <= q[2][:, None]
        if len(q) > 3:
            late = late | ((km[3][None, :] == q[3][:, None]) & (q[3][:, None] >= 0))
        vis = vis & late
        if window:
            vis = vis & ((q[2][:, None] - km[2][None, :]) < window)
        cols = slice(b.n_prefix_tokens, None) if b.ctx is not None and km is q else slice(None)
        agree &= bool(torch.equal(in_range[:, cols], vis[:, cols]))
        read = in_range & vis
        for i in range(q[0].shape[0]):
            key = (int(q[0][i]), int(q[1][i]), int(q[2][i]))
            out.setdefault(key, set()).update((int(km[0][c]), int(km[1][c]), int(km[2][c]))
                                              for c in torch.nonzero(read[i]).flatten().tolist())
    return out, agree


def by_request(table, job):
    """The rows of one request, its branches numbered from 0."""
    first = min((q[1] for q in table if q[0] == job and q[1] >= 0), default=0)
    name = lambda x: (x[1] - first if x[1] >= 0 else -1, x[2])
    return {name(q): {name(k) for k in ks} for q, ks in table.items() if q[0] == job}


def main():
    ab, alone = metas([picture_job()])
    tb, text_alone = metas([text_job("plain")])
    for kind in ("save", "resume"):
        b, mixed = metas([text_job(kind), picture_job()])
        check(f"{kind}: the batch reads its prefixes from a context buffer", b.ctx is not None)
        for layer in ("full_attention", "sliding_attention"):
            window = W if layer == "sliding_attention" else 0
            same = len(mixed[layer].k1) == len(mixed[layer].tok)   # else the kernel stops: block numbers on all or none
            check(f"{kind} {layer}: the buffer's keys carry block numbers when the queries do", same)
            if not same:
                continue
            got, agree = seen(b, mixed[layer], window)
            check(f"{kind} {layer}: key ranges and metadata agree", agree)
            want = by_request(seen(ab, alone[layer], window)[0], 0)
            check(f"{kind} {layer}: the picture's request reads what it reads alone", by_request(got, 1) == want)
            twant = by_request(seen(tb, text_alone[layer], window)[0], 0)
            tgot = by_request(got, 0)   # a resumed request has only the rows after its resume point in the stream
            check(f"{kind} {layer}: the text request reads what it reads alone",
                  len(tgot) == 2 + 12 - (6 if kind == "resume" else 0) and all(ks == twant[q] for q, ks in tgot.items()))
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
