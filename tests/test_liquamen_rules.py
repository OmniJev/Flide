"""The liquamen family's board engine, chosen by the engine files a checkpoint ships, without a checkpoint: which rules
each set of files gives, when a request is read in more orders, and the further letterings of a choice, against the
releases' own formulas (oavg_engine.random_orders, lenavg_bayes_balanced_k5_engine.balanced_k5_orders,
lenavg_engine's L <= 939 and lenavg_bayes_l6k_engine's single question of at most 6,000 characters) written out here."""
import json

import numpy as np
import pytest
import torch

import flide_liquamen as fam

SEED, K_AVG = 20261021, 4


def random_orders(k):
    return [list(range(k))] + [[int(x) for x in np.random.default_rng(SEED + 1000 * j + k).permutation(k)]
                               for j in range(1, K_AVG)]


def balanced_k5_orders(k):
    if k <= 4:
        return random_orders(k)
    steps = [int(round(j * k / K_AVG)) % k for j in range(K_AVG)]
    used = []
    for s in steps:
        while s in used:
            s = (s + 1) % k
        used.append(s)
    return [[(i + s) % k for i in range(k)] for s in used]


def _shipping(tmp_path, *names):
    for n in names + ("dikit_engine.py", "garas_vbll_engine.py", "oavg_engine.py", "lenavg_engine.py"):
        (tmp_path / n).write_text("")
    return tmp_path


def test_rules_follow_the_most_derived_engine(tmp_path):
    liquamen = ("lenavg_bayes_balanced_k5_engine.py", "lenavg_bayes_l6k_engine.py", "lenavg_bayes_engine.py")
    cases = {"liquamen": (liquamen, (True, True, True)),
             "balanced_k5 alone": (liquamen[:1], (True, True, True)),   # it runs on l6k's rule
             "l6k": (liquamen[1:], (False, True, True)),
             "oenogarum": (liquamen[2:], (False, False, True)),
             "muria": ((), (False, False, False))}
    for name, (files, rules) in cases.items():
        d = tmp_path / name
        d.mkdir()
        assert fam._board_engine(_shipping(d, *files)) == rules, name
    assert fam._board_engine(tmp_path / "empty") == (False, False, False)


def test_averaged_by_length():
    for raw in (0, 939, 940, 6000, 6001):
        for ren in (raw, 6000, 6001):
            for n in (1, 2):
                plain = raw <= 939
                l6k = plain or (n == 1 and ren <= 6000)
                assert fam._averaged(True, False, raw, ren, n) == plain
                assert fam._averaged(True, True, raw, ren, n) == l6k
                assert fam._averaged(False, False, raw, ren, n) is False


def test_reletterings_match_the_releases():
    for k in range(2, 53):
        assert fam._reletterings(k, False) == random_orders(k)[1:], k
        assert fam._reletterings(k, True) == balanced_k5_orders(k)[1:], k
        for r in fam._reletterings(k, False) + fam._reletterings(k, True):
            assert sorted(r) == list(range(k))
    for k in range(2, 5):
        assert fam._reletterings(k, True) == fam._reletterings(k, False)


# ---- munku: its own head files, labels and BalancedEngine rules on the same reading

def _layout(root, name, arm="munku", schema="binary-laplace-head-v1", labels=True):
    d = root / name
    d.mkdir()
    (d / "head.json").write_text(json.dumps({"schema": schema}))
    (d / "PINS.json").write_text(json.dumps({"arm": arm}))
    if labels:
        (d / arm).mkdir()
        (d / arm / "labels.json").write_text(json.dumps(["A", "B"]))
    return d


def test_munku_claims_only_its_layout(tmp_path):
    claims = lambda d: (fam.Munku.detect(str(d), None, None), fam.Liquamen.detect(str(d), None, None))
    assert claims(_layout(tmp_path, "munku")) == (True, False)
    assert claims(_layout(tmp_path, "haimation", arm="haimation")) == (False, False)   # runs its route on
    assert claims(_layout(tmp_path, "other_head", schema="jev-l01post-head-v1")) == (False, False)
    assert claims(_layout(tmp_path, "no_labels", labels=False)) == (False, False)
    bad = _layout(tmp_path, "bad_pins")
    (bad / "PINS.json").write_text("[1, 2]")
    assert claims(bad) == (False, False)
    (tmp_path / "empty").mkdir()
    assert claims(tmp_path / "empty") == (False, False)
    liq = tmp_path / "liquamen"
    liq.mkdir()
    (liq / "vbll_head.json").write_text(json.dumps({"schema": fam.SCHEMA}))
    assert claims(liq) == (False, True)


def test_munku_labels_checked(tmp_path):
    d = _layout(tmp_path, "munku")
    m = fam.Munku.__new__(fam.Munku)
    m.model_dir = str(d)
    with pytest.raises(ValueError, match="sha256"):
        m._labels(d)
    assert fam.Liquamen._labels(m, d) == list(fam.LABELS)


def test_label_ids_rules():
    m, liq = fam.Munku.__new__(fam.Munku), fam.Liquamen.__new__(fam.Liquamen)
    m.model_dir = liq.model_dir = "x"
    m._check_label_ids([5, 6, 7], [5, 6])      # munku: the head's ids are the labels' first ones
    m._check_label_ids([5, 6, 7], [5, 6, 7])
    liq._check_label_ids([5, 6, 7], [5, 6, 7])
    for ids, head in (([5, 6, 7], [6, 7]), ([5, 6], [5, 6, 7]), ([5, 5, 7], [5])):
        with pytest.raises(ValueError):
            m._check_label_ids(ids, head)
    with pytest.raises(ValueError):
        liq._check_label_ids([5, 6, 7], [5, 6])   # liquamen: the 52 letters, exactly
    assert m._rules(None) == (True, True, True) and m.chunk is None and liq.chunk == fam.MAX_K
    assert m._width(torch.tensor([2, 70, 9])) == 70 and liq._width(torch.tensor([2, 7])) == fam.MAX_K


def test_balanced_past_52_options():
    for k in range(53, 257):   # munku reads every choice in one prompt, averaged with balanced shifts
        assert fam._reletterings(k, True) == balanced_k5_orders(k)[1:], k


C = {"alpha": 0.0, "beta": 0.25, "dnorm": "ratio", "infl": 10.0, "kern": 0.2, "lam_uni": 0.05, "sig": 0.0,
     "sig_uni": 0.2, "tau": 0.3}


def _head(h_dim=64, nd=8, seed=3):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    a = r(nd, nd)
    return {"E": r(52, h_dim) * 0.1, "V_E": torch.linalg.qr(r(h_dim, 52))[0], "V_perp": r(h_dim, nd) * 0.1,
            "mu": r(nd), "S": a @ a.T * 0.01, "mu_hp": r(1, h_dim) * 0.1,
            "rel_s": {"choice": 1.0, "noul": 0.9679284025962142, "score": 1.0}, "res_mean": 1.898557335407038}


def test_head_reads_the_options_shown_at_any_width():
    """The head over a request's widest choice (munku) gives what it gives over 52 columns (liquamen); a choice is
    the softmax of its centred letter logits at the temperature (no posterior: sig 0, choice rel_s 1)."""
    st, gh, t = _head(), fam._gauss_hermite(), 1.2785752198489406
    g = torch.Generator().manual_seed(5)
    ks = torch.tensor([2, 7, 30, 52, 2, 5])
    kinds = torch.tensor([0, 0, 0, 0, 1, 0])
    h = torch.randn(len(ks), 64, generator=g, dtype=torch.float64)
    ell = torch.randn(len(ks), 52, generator=g, dtype=torch.float64) * 3
    p52 = fam._probs(fam._extract(h, ell, ks, kinds, st, C), st, t, C, gh)
    p30 = fam._probs(fam._extract(h[:3], ell[:3, :30], ks[:3], kinds[:3], st, C), st, t, C, gh)
    assert torch.allclose(p52[:3, :30], p30, rtol=0, atol=1e-13)
    for b, k in enumerate(ks.tolist()):
        assert abs(float(p52[b].sum()) - 1) < 1e-12 and float(p52[b, k:].abs().sum()) == 0
        if kinds[b] == 0:
            assert torch.allclose(p52[b, :k], torch.softmax(ell[b, :k] / t, -1), rtol=0, atol=1e-12)
    wide = torch.randn(2, 200, generator=g, dtype=torch.float64) * 3
    kw = torch.tensor([200, 120])
    pw = fam._probs(fam._extract(h[:2], wide, kw, torch.tensor([0, 0]), st, C), st, t, C, gh)
    assert torch.allclose(pw[1, :120], torch.softmax(wide[1, :120] / t, -1), rtol=0, atol=1e-12)


def test_head_alpha_past_the_head_rows():
    """With alpha on, columns past E's rows take the letters' own logits (munku's binary_extract)."""
    st, c = _head(), dict(C, alpha=0.5)
    g = torch.Generator().manual_seed(9)
    h = torch.randn(2, 64, generator=g, dtype=torch.float64)
    ell = torch.randn(2, 60, generator=g, dtype=torch.float64)
    ks = torch.tensor([60, 40])
    d = fam._extract(h, ell, ks, torch.tensor([0, 0]), st, c)
    m = (torch.arange(60)[None] < ks[:, None]).double()
    centre = lambda x: (x - (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)) * m
    z = torch.cat([h @ st["E"].T, ell[:, 52:]], 1)
    assert torch.equal(d["dz_c"], centre(z) - centre(ell))
    p = fam._probs(d, st, 1.0, c, fam._gauss_hermite())
    assert torch.allclose(p.sum(1), torch.ones(2, dtype=torch.float64), atol=1e-12)


def test_every_plan_reads_in_blocks():
    """Every prompt is read whole in blocks (attention "blocks"), which the engine reads before any plan: it keeps no
    session cache for these families."""
    assert fam.Liquamen.attention == "blocks" and fam.Munku.attention == "blocks"

# SPDX-License-Identifier: Apache-2.0
