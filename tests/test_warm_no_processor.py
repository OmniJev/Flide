"""`flide kernels export` on a checkpoint with a vision tower whose processor files did not ship (a text-only fine-tune,
a cut config) warms the text requests and leaves the pictures out, without a GPU: the processor's OSError on the first
picture is the checkpoint turning pictures down.

    python tests/test_warm_no_processor.py
"""
import logging
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.runtime.kcache import warm_requests  # noqa: E402


def engine():
    ran = []

    def decide(req):
        if getattr(req, "images", None):
            raise OSError("Can't load feature extractor for '/cut12'")

    format = types.SimpleNamespace(plan=lambda req: req)
    backbone = types.SimpleNamespace(vlm=object(), causal_len=None)
    return types.SimpleNamespace(backbone=backbone, format=format, decide=decide, model_dir="/cut12",
                                 forward=lambda plans, mode: ran.append((mode, len(plans)))), ran


def main():
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' ({detail})'}")

    eng, ran = engine()
    seen = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(record.getMessage())
    logging.getLogger("flide").addHandler(handler)
    try:
        warm_requests(eng)
        raised = None
    except OSError as e:
        raised = e
    check("the warm-up runs through", raised is None, repr(raised))
    check("the text requests ran in every mode", [m for m, _ in ran[:3]] == ["batch", "graphs", "packed"]
          and ran[0][1] == 6, ran)
    check("the log says the pictures were left out", any("pictures was turned down" in m for m in seen), seen)
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
