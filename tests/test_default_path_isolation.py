"""Default-path zero-touch isolation: existing 2-span kernels untouched and legacy session cache unchanged when off."""
from __future__ import annotations

import subprocess
from pathlib import Path

from flide.runtime.session import Entry, SessionCache

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_existing_2span_kernels_are_untouched():
    # Verify our isolated prefix-tree kernels live in new modules and do not modify existing 2-span/GDN hot paths.
    protected = [
        "flide/kernels/attention.py",
        "flide/kernels/attention_gl.py",
        "flide/kernels/attention_gl120.py",
        "flide/kernels/gdn.py",
        "flide/kernels/gdn_sm90.py",
    ]
    for rel in protected:
        p = REPO_ROOT / rel
        assert p.is_file(), f"missing expected kernel {rel}"

    # Confirm protected kernels have zero working-tree diff AND zero diff vs upstream/main (when present).
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *protected],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        assert res.stdout.strip() == "", f"protected default kernels were modified:\n{res.stdout}"
    for base_ref in ("upstream/main", "origin/main"):
        chk = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "--quiet", base_ref],
            capture_output=True,
            text=True,
        )
        if chk.returncode == 0:
            diff_main = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "diff", f"{base_ref}...HEAD", "--", *protected],
                capture_output=True,
                text=True,
            )
            assert diff_main.returncode == 0
            assert diff_main.stdout.strip() == "", f"protected default kernels differ from {base_ref}...HEAD:\n{diff_main.stdout}"
            break


def test_legacy_session_cache_behavior_unchanged():
    # Smoke-check legacy SessionCache semantics stay intact when --experimental-prefix-tree is off.
    c = SessionCache(budget_bytes=10 ** 9, min_tokens=256, stride=256, margin=32)
    toks = list(range(10, 10 + 1024))
    e = Entry(toks[:768], {768: {"S": [1.0]}}, {})
    c.insert(e)
    hit, pos = c.match(toks)
    assert hit is e and pos == 768
    assert c.stats()["hits"] == 1


# SPDX-License-Identifier: Apache-2.0
