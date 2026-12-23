"""What reads the spans of a text: the text cut into words and windows, a head that scores every word against every label
from their hidden states, and the words over a threshold joined into spans. Vela 3's rules (its vela3_span.py and
span_decode_v2.py, Apache-2.0, the word splitting after GLiNER2's), with the same words, scores and spans."""
from __future__ import annotations

import bisect
import math
import re

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from flide.formats.next_token import readout

WHOLE, WINDOW, STRIDE = 2048, 1800, 1536   # tokens: a text of more than WHOLE is read in windows of WINDOW, one every STRIDE
ROOM = 2 ** 26   # numbers the head's hidden layer holds at once: more words than fit go in turn

# characters that are a word each: CJK, kana, hangul, full-width forms. The release's word splitter has U+8C48 where its
# decoder has U+F900 (one character's two normal forms), so its words take every character from there to U+FAFF so.
_CJK = ("\u2E80-\u2FFF\u3000-\u303F\u3040-\u30FF\u3100-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uA000-\uA4CF\uAC00-\uD7AF"
        "\uF900-\uFAFF\uFE30-\uFE4F\uFF00-\uFFEF")
_ALONE = _CJK.replace("\uF900", "\u8C48")
_AFTER = ".,;:!?)\\]}>\"'”’»"
# words are found in each piece between spaces (U+3000, one of them, is a word too), addresses only in a piece with an @:
# the search for one reads a ruler of dashes to its end from every dash
_PIECE = re.compile(r"\S+|\u3000")
_WORD, _PLAIN = (re.compile(rf"""(?:https?://|www\.)[^\s{_ALONE}]+?(?=[{_AFTER}]*(?![^\s{_ALONE}]))
    {address}
    |@[a-z0-9_]+
    |[{_ALONE}]
    |[^\W{_ALONE}]+(?:[-_][^\W{_ALONE}]+)*
    |\S""", re.VERBOSE | re.IGNORECASE) for address in (r"|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", ""))
_UNIT = re.compile(rf"(?:https?://|www\.)[^\s\]\)\}}>「」『』\"'“”{_CJK}]+"
                   rf"|(?:(?![{_CJK}])[^\W_]|[@._\-+])+"
                   rf"|\S")
_EDGE = "[](){}<>「」『』【】《》〈〉\"'“”‘’«»‹›"
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")


def words(text: str, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The words of `text`: their characters [W, 2] and the token each starts in [W], by the tokens' own characters
    `offsets` [T, 2] (0 or less: ahead of the text). A word no token starts in is left out."""
    found = [m.span() for p in _PIECE.finditer(text) for m in (_WORD if "@" in p[0] else _PLAIN).finditer(text, *p.span())]
    found = np.array(found, np.int64).reshape(-1, 2)
    start, end = offsets[:, 0], offsets[:, 1]
    reach = np.maximum.accumulate(np.where(end > start, end, -1))
    at = np.searchsorted(reach, found[:, 0], side="right")
    ok = at < len(offsets)
    ok[ok] = start[at[ok]] < found[ok, 1]
    return found[ok], at[ok]


def windows(first, n: int) -> list[tuple[int, int]]:
    """The token ranges [a, b) that read a text of `n` tokens whose words start at the tokens `first`: up to WINDOW
    tokens each, cut where a word starts."""
    first = sorted({int(x) for x in first})
    if not first:
        return [(0, n)]
    out, a = [], first[0]
    while a + WINDOW < n:
        b = first[bisect.bisect_left(first, a + WINDOW) - 1]
        b = b if b > a else a + WINDOW
        out.append((a, b))
        nxt = bisect.bisect_left(first, a + STRIDE)
        a = first[nxt] if nxt < len(first) and first[nxt] < b else b
    return out + [(a, n)]


class Head:
    """Scores of words against labels in float32: a dot product and a small MLP over their normed hidden states, each
    side less its mean, each label with the embedding of its place."""

    def __init__(self, path: str, device):
        self.w = {k: t.to(device).float() for k, t in load_file(path).items()}

    def _normed(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.layer_norm(x.float(), x.shape[-1:], self.w[f"{name}.weight"], self.w[f"{name}.bias"])

    def __call__(self, words: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Logits [W, L] of word states [W, hidden] and label states [L, hidden]."""
        w, places = self.w, self.w["slot.weight"]
        x, y = self._normed(words, "wn"), self._normed(labels, "ln")
        x = x - x.mean(0, keepdim=True)
        y = y + places[torch.arange(len(y), device=y.device).clamp(max=len(places) - 1)]
        if len(y) > 1:
            y = y - y.mean(0, keepdim=True)
        dot = readout(readout(x, w["K.weight"]), readout(y, w["Q.weight"])) / math.sqrt(w["K.weight"].shape[0])
        m, n = readout(x, w["M.weight"]) + w["M.bias"], readout(y, w["N.weight"])
        step = max(1, ROOM // n.numel())
        mlp = [readout(F.gelu(part[:, None] + n[None]).flatten(0, 1), w["v.weight"]).view(len(part), -1) for part in m.split(step)]
        return dot + torch.cat(mlp)


def join(p: np.ndarray, spans: np.ndarray, text: str, threshold: float) -> list[tuple[int, int, int]]:
    """(label, start, end) of the stretches of `text` whose words (`spans` [W, 2], probabilities `p` [W, L]) one label
    holds: a word takes its likeliest label when that is over the threshold; the words of one unit of the text (an address,
    a number with its signs) take one label, the one with the most probability, from the first of them that has any to the
    last; words in a row with one label are one span, less the brackets, quotes and spaces at its ends."""
    p = p.astype(np.float32)
    best = p.argmax(1)
    top = p[np.arange(len(p)), best]
    label = np.where(top > threshold, best, -1)
    units = np.array([m.start() for m in _UNIT.finditer(text)])
    unit = np.searchsorted(units, spans[:, 0], side="right")
    blank = np.array([text[a].isspace() for a in spans[:, 0]], bool)   # U+3000, which stands between units
    for u in np.unique(unit[(label >= 0) & ~blank]):
        a, b = np.searchsorted(unit, u), np.searchsorted(unit, u, side="right")
        own = [i for i in range(a, b) if label[i] >= 0 and not blank[i]]
        votes: dict[int, float] = {}
        for i in own:
            votes[int(label[i])] = votes.get(int(label[i]), 0.0) + float(top[i])
        label[own[0]: own[-1] + 1] = max(votes, key=votes.get)
    cuts = [0, *(np.flatnonzero(np.diff(label)) + 1).tolist(), len(label)]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if a < b and label[a] >= 0:
            s, e = int(spans[a, 0]), int(spans[b - 1, 1])
            while s < e and (text[s].isspace() or text[s] in _EDGE):
                s += 1
            while e > s and (text[e - 1].isspace() or text[e - 1] in _EDGE):
                e -= 1
            if e > s:
                out.append((int(label[a]), s, e))
    return out


def sentences(p: np.ndarray, spans: np.ndarray, text: str, threshold: float, gap: int, shortest: int) -> list[tuple[int, int, int]]:
    """(0, start, end) of the sentences of `text` whose words' mean probability of the first label reaches the threshold,
    those `gap` characters apart or less joined and any under `shortest` characters dropped."""
    out: list[list[int]] = []
    for m in _SENTENCE.finditer(text):
        a, b = m.span()
        inside = (spans[:, 0] >= a) & (spans[:, 1] <= b)
        if inside.any() and p[inside, 0].mean() >= threshold:
            if out and a - out[-1][1] <= gap:
                out[-1][1] = b
            else:
                out.append([a, b])
    return [(0, a, b) for a, b in out if b - a >= shortest]

# SPDX-License-Identifier: Apache-2.0
