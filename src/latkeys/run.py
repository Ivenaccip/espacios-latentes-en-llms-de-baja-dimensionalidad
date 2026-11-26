"""Command-line entry point: `python -m latkeys.run --pair P0`."""

from __future__ import annotations

import argparse

from .pipeline import RunConfig, run_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", default="P0")
    ap.add_argument("--hito", default="h1")
    ap.add_argument("--max-facts", type=int, default=None, help="submuestra para pruebas de humo")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--relations", nargs="*", default=None)
    ap.add_argument("--fit-on", default="both", choices=["both", "all"])
    ap.add_argument("--extra-fit-on", nargs="*", default=None)
    ap.add_argument("--grid-step", type=int, default=None)
    ap.add_argument("--donor", default=None)
    ap.add_argument("--recipient", default=None)
    ap.add_argument("--results-subdir", default=None)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()
    kw = {k: v for k, v in vars(args).items() if v is not None}
    if "extra_fit_on" in kw:
        kw["extra_fit_on"] = tuple(kw["extra_fit_on"])
    run_all(RunConfig(**kw))


if __name__ == "__main__":
    main()
