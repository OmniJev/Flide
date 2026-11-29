"""Command line: flide run | serve | kernels | verify | formats."""
from __future__ import annotations

import argparse
import logging


def _formats(args) -> None:
    from . import formats

    for name in formats.names():
        cls = formats.get(name)
        print(f"{name}\t{cls.__module__}\tbackbones: {', '.join(cls.backbones) or 'any'}")


def main(argv=None) -> None:
    from . import verify
    from .api import serve
    from .runtime import kernels_cli, offline

    p = argparse.ArgumentParser(prog="flide")
    sub = p.add_subparsers(dest="command", required=True)
    offline.add_parser(sub)
    serve.add_parser(sub)
    kernels_cli.add_parser(sub)
    verify.add_parser(sub)
    f = sub.add_parser("formats", help="list installed model families")
    f.set_defaults(func=_formats)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if getattr(args, "device", None):   # before a model is downloaded or a file read
        from .runtime.env import check_device, default_dtype

        if getattr(args, "dtype", "") is None:
            args.dtype = default_dtype(args.device, getattr(args, "quantize", None))

        try:
            check_device(args.device)
        except RuntimeError as e:
            p.exit(1, f"{p.prog}: {e}\n")
    args.func(args)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
