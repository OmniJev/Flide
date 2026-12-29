"""Process-wide settings, fixed before an engine is built.

`batch_invariant`: matrix products, attention tiles and the final norm that keep each request's numbers the same
whatever else shares its round, so a request gets the same bits at any load (`Engine(batch_invariant=True)`,
`--batch-invariant`; slower).

`max_media_bytes`: the largest image or video a request may carry, once decoded (`--max-media-mb`, 64 by default); read
from FLIDE_MAX_MEDIA_MB, so the planning processes of `serve --frontends` hold the same.

`fp8_fast_accum`: on Ada (RTX 40, L4, L40S) the FP8 products use cuBLAS's fast accumulation, faster with less
precise sums (on an RTX 4090 1.7 to 2.6 times exact sums, as many answers right); FLIDE_FP8_FAST_ACCUM=0 before the
import turns it off."""
import hashlib
import os
import shutil
import uuid
from pathlib import Path

batch_invariant = False
fp8_fast_accum = os.environ.get("FLIDE_FP8_FAST_ACCUM", "1") != "0"
max_media_bytes = int(float(os.environ.get("FLIDE_MAX_MEDIA_MB", "64")) * 2 ** 20)


def cache_home() -> Path:
    """Where this package keeps files between runs: FLIDE_CACHE, by default ~/.cache/flide."""
    return Path(os.environ.get("FLIDE_CACHE", Path.home() / ".cache" / "flide"))


def linked(*parts: str, files: dict, also=None) -> Path:
    """A folder under `cache_home()` / `parts`, named by `files` and made once: links named as its keys to the paths it
    gives, small files with the texts it gives, and beside them what `also(folder)` writes, which follows from `files`.
    With other files, as once a broken download is whole, it is another folder. Whoever does not find it builds one under
    a name of its own, the folder `also` gets, and renames it into place, so nobody ever sees it half made; of several
    built at once, all return the first."""
    said = "\n".join(f"{name}\n{held}" for name, held in sorted(files.items()))
    out = cache_home().joinpath(*parts, hashlib.sha256(said.encode()).hexdigest()[:16])
    if out.is_dir():
        return out
    new = out.with_name(f"{out.name}.{uuid.uuid4().hex}.tmp")
    try:
        new.mkdir(parents=True)
        for name, held in files.items():
            f = new / name
            f.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(held, Path):
                f.symlink_to(held)
            else:
                f.write_text(held)
        if also is not None:
            also(new)
        try:
            new.rename(out)
        except OSError:
            if not out.is_dir():   # else another process was first
                raise
    finally:
        shutil.rmtree(new, ignore_errors=True)
    return out

# SPDX-License-Identifier: Apache-2.0
