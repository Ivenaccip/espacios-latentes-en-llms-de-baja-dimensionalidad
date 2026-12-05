"""Layer study for one pair: `python -m latkeys.run_layers --pair P0` (HANDOFF_CAPAS.md)."""

from __future__ import annotations

import argparse

from .layers import run_layers
from .pipeline import RunConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", default="P0")
    ap.add_argument("--hito", default="h1")
    ap.add_argument("--max-facts", type=int, default=None, help="submuestra para pruebas de humo")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--relations", nargs="*", default=None)
    ap.add_argument("--grid-step", type=int, default=None)
    ap.add_argument("--grid-hi", type=float, default=None, help="profundidad máxima de la rejilla (0.5 por defecto)")
    ap.add_argument("--donor", default=None)
    ap.add_argument("--recipient", default=None)
    ap.add_argument("--results-subdir", default=None, help="por defecto capas/<hito>/<pareja>")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--control-seeds", dest="n_control_seeds", type=int, default=None)
    ap.add_argument(
        "--useful-frac", type=float, default=0.5,
        help="una celda entra a test si su transferencia en val es al menos esta fracción de la mejor",
    )
    args = ap.parse_args()
    kw = {k: v for k, v in vars(args).items() if v is not None and k != "useful_frac"}
    run_layers(RunConfig(**kw), useful_frac=args.useful_frac)


if __name__ == "__main__":
    main()
