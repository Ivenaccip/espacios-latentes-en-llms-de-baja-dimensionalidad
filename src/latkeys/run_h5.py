"""Hito 5 in one command: `python -m latkeys.run_h5 --purge-models`.

Steps, ordered so that each model is downloaded once and the disk never holds
more than two models:

1. Probes of the Hito 3 recipients (no-patch rerun, paraphrase, 3-shot, ranking):
   Gemma-2-9B, Qwen2.5-7B, Llama-3.1-8B.
2. Probes of the new 14B recipient, Qwen2.5-14B.
3. The two new pairs with the 14B recipient, full pipeline with rescue:
   P5 (Qwen2.5-7B -> Qwen2.5-14B) and P6 (Llama-3.1-8B -> Qwen2.5-14B).

One step failing does not stop the others, and re-running resumes from disk.
"""

from __future__ import annotations

import argparse
import shutil
import time
import traceback
from pathlib import Path

from .data import load_pairs
from .models import get_hf_token
from .pipeline import RunConfig, run_all
from .probes import probe_recipient
from .run_pairs import check_access, free_gb, free_gpu, purge_model

# (kind, name). A model is purged after the last step that needs it.
PLAN = [
    ("probe", "google/gemma-2-9b"),
    ("probe", "Qwen/Qwen2.5-7B"),
    ("probe", "Qwen/Qwen2.5-14B"),
    ("pair", "P5"),
    ("probe", "meta-llama/Llama-3.1-8B"),
    ("pair", "P6"),
]


def models_of_step(step: tuple[str, str], pairs: dict) -> list[str]:
    kind, name = step
    if kind == "probe":
        return [name]
    spec = pairs["pairs"][name]
    return [spec["donor"], spec["recipient"]]


def run_plan(plan: list[tuple[str, str]], purge: bool, hito: str = "h5", **kw) -> dict[str, dict]:
    from huggingface_hub.constants import HF_HUB_CACHE

    pairs = load_pairs()
    print("pasos: " + " | ".join(f"{k} {n}" for k, n in plan), flush=True)
    print(f"HF_TOKEN: {'presente' if get_hf_token() else 'no está'}  |  modelos en: {HF_HUB_CACHE} "
          f"({free_gb(HF_HUB_CACHE):.0f} GB libres)", flush=True)
    blocked: dict[str, str] = {}
    for mid in dict.fromkeys(m for s in plan for m in models_of_step(s, pairs)):
        reason = check_access(mid, pairs["models"].get(mid, {}).get("revision"))
        print(f"  acceso a {mid}: {'ok' if reason is None else 'NO - ' + reason}", flush=True)
        if reason:
            blocked[mid] = reason

    status: dict[str, dict] = {}
    for i, step in enumerate(plan):
        kind, name = step
        key = f"{'sondas' if kind == 'probe' else 'pareja'} {name}"
        needed = models_of_step(step, pairs)
        print(f"\n{'=' * 78}\n{key}\n{'=' * 78}", flush=True)
        bad = [m for m in needed if m in blocked]
        if bad:
            status[key] = {"ok": False, "error": "; ".join(f"{m}: {blocked[m]}" for m in bad)}
            print(f"*** {key} se salta: {status[key]['error']} ***", flush=True)
            continue
        t0 = time.time()
        try:
            if kind == "probe":
                probe_recipient(name, hito=hito, **kw)
                out_dir = Path(kw.get("results_root", RunConfig(pair="P1").results_root)) / hito / "probes" / name.split("/")[-1]
            else:
                cfg = RunConfig(pair=name, hito=hito, per_question_parquet=True, **kw)
                run_all(cfg)
                out_dir = Path(cfg.results_root) / hito / name
            status[key] = {"ok": True, "minutes": (time.time() - t0) / 60, "out_dir": str(out_dir)}
        except Exception as e:
            tb = traceback.format_exc()
            traceback.clear_frames(e.__traceback__)
            status[key] = {"ok": False, "error": f"{type(e).__name__}: {e}", "minutes": (time.time() - t0) / 60}
            print(tb, flush=True)
            print(f"*** {key} falló; sigo con el siguiente paso. ***", flush=True)
        free_gpu()
        if purge:
            later = {m for s in plan[i + 1:] for m in models_of_step(s, pairs)}
            for m in needed:
                if m not in later:
                    gb = purge_model(m)
                    if gb:
                        print(f"[disco] borrados los pesos de {m} ({gb:.1f} GB); quedan {free_gb(HF_HUB_CACHE):.0f} GB libres",
                              flush=True)
    return status


def write_report(status: dict[str, dict], hito: str, results_root: str) -> list[Path]:
    """`summary_all.txt` plus one small archive per step (the chat takes files up to 30 MB)."""
    root = Path(results_root) / hito
    root.mkdir(parents=True, exist_ok=True)
    lines = [f"##### Estado del Hito 5 ({hito}) #####"]
    for key, st in status.items():
        lines.append(f"  {key}: listo en {st['minutes']:.1f} min" if st["ok"] else f"  {key}: NO corrió - {st['error']}")
    for st in status.values():
        summary = Path(st.get("out_dir", "")) / "summary.txt"
        if st["ok"] and summary.exists():
            lines += ["", summary.read_text().rstrip()]
    text = "\n".join(lines) + "\n"
    (root / "summary_all.txt").write_text(text)
    print("\n" + text, flush=True)

    archives = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        archives.append(Path(shutil.make_archive(str(Path(results_root) / f"{hito}_{sub.name}"), "gztar", root_dir=results_root, base_dir=f"{hito}/{sub.name}")))
    print("Paquetes de resultados (súbelos todos al chat):", flush=True)
    for a in archives:
        print(f"  {a}  ({a.stat().st_size / 2**20:.1f} MB)", flush=True)
    return archives


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hito", default="h5")
    ap.add_argument("--only", nargs="*", default=None, help="solo estos pasos, por nombre de modelo o pareja")
    ap.add_argument("--max-facts", type=int, default=None, help="submuestra para pruebas de humo")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--dtype", default=None, choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--relations", nargs="*", default=None)
    ap.add_argument("--control-seeds", dest="n_control_seeds", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--plan", nargs="*", default=None, help="para pruebas: pasos 'probe:MODELO' o 'pair:PAREJA'")
    ap.add_argument("--purge-models", action="store_true",
                    help="borra los pesos de cada modelo cuando ya no lo necesita ningún paso pendiente")
    args = ap.parse_args()
    kw = {k: v for k, v in vars(args).items() if v is not None and k not in ("hito", "only", "plan", "purge_models")}
    plan = [tuple(s.split(":", 1)) for s in args.plan] if args.plan else list(PLAN)
    if args.only:
        plan = [s for s in plan if s[1] in args.only or s[1].split("/")[-1] in args.only]
    t0 = time.time()
    status = run_plan(plan, purge=args.purge_models, hito=args.hito, **kw)
    write_report(status, args.hito, kw.get("results_root", RunConfig(pair="P1").results_root))
    print(f"tiempo total: {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
