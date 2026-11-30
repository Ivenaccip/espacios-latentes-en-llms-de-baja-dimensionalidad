"""Run several pairs in one go: `python -m latkeys.run_pairs --hito h3 --pairs P1 P3 P2 Ref P4`.

One pair failing does not stop the others. Labels and keys are cached per
model, so a model shared by several pairs (Llama-3.1-8B) is labeled once.
Re-running the same command resumes from what is on disk.
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import time
import traceback
from pathlib import Path

from .data import load_pairs
from .models import get_hf_token
from .pipeline import RunConfig, run_all

# Pairs that share a model run back to back, so its weights can be deleted early.
DEFAULT_ORDER = ["P1", "P3", "P2", "Ref", "P4"]


def models_of(pair: str, pairs: dict) -> list[str]:
    spec = pairs["pairs"][pair]
    return [spec["donor"], spec["recipient"]]


def check_access(model_id: str, revision: str | None) -> str | None:
    """None if the model can be downloaded with the current token, else the reason."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    try:
        hf_hub_download(model_id, "config.json", revision=revision, token=get_hf_token())
        return None
    except GatedRepoError:
        if not get_hf_token():
            return "modelo con licencia y no hay HF_TOKEN en el entorno"
        return "falta aceptar la licencia en Hugging Face con la cuenta del HF_TOKEN (o aún no la aprueban)"
    except HfHubHTTPError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code == 401:
            return "HF_TOKEN inválido o sin permiso de lectura"
        return f"error de Hugging Face ({code})"
    except Exception as e:  # no network, etc.
        return f"no se pudo consultar Hugging Face: {type(e).__name__}"


def _file_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def purge_model(model_id: str) -> float:
    """Delete a model's weights from the HF cache. Returns the GB freed.

    Two cache layouts exist. In the classic one each repo keeps its own
    `models--org--name/blobs`. In the other (seen with Xet downloads) every
    repo's files live in one shared `hub/blobs` and the repo folder only holds
    links, so removing the folder frees nothing: the files that no remaining
    repo links to must be removed too.
    """
    from huggingface_hub.constants import HF_HUB_CACHE

    hub = Path(HF_HUB_CACHE)
    path = hub / ("models--" + model_id.replace("/", "--"))
    if not path.exists():
        return 0.0
    freed = _file_size(path)
    shutil.rmtree(path, ignore_errors=True)

    shared = hub / "blobs"
    if shared.is_dir():
        in_use = set()
        for repo in hub.iterdir():
            if repo.is_dir() and repo.name.startswith(("models--", "datasets--", "spaces--")):
                for f in repo.rglob("*"):
                    try:
                        if f.is_file():  # follows links: the inode of the shared file
                            in_use.add(f.stat().st_ino)
                    except OSError:
                        pass
        for f in shared.rglob("*"):
            if f.is_file() and not f.name.endswith(".incomplete") and f.stat().st_ino not in in_use:
                freed += f.stat().st_size
                f.unlink(missing_ok=True)
    return freed / 2**30


def free_gb(path: str | os.PathLike) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_pairs(pair_names: list[str], purge: bool = False, **cfg_kwargs) -> dict[str, dict]:
    from huggingface_hub.constants import HF_HUB_CACHE

    pairs = load_pairs()
    unknown = [p for p in pair_names if p not in pairs["pairs"]]
    if unknown:
        raise SystemExit(f"parejas desconocidas: {unknown}; opciones: {list(pairs['pairs'])}")

    print(f"parejas: {', '.join(pair_names)}", flush=True)
    print(f"HF_TOKEN: {'presente' if get_hf_token() else 'no está'}  |  modelos en: {HF_HUB_CACHE} "
          f"({free_gb(HF_HUB_CACHE):.0f} GB libres)", flush=True)

    # Fail fast on licenses: better to know before any GPU time is spent.
    blocked: dict[str, str] = {}
    for mid in dict.fromkeys(m for p in pair_names for m in models_of(p, pairs)):
        reason = check_access(mid, pairs["models"].get(mid, {}).get("revision"))
        print(f"  acceso a {mid}: {'ok' if reason is None else 'NO - ' + reason}", flush=True)
        if reason:
            blocked[mid] = reason

    status: dict[str, dict] = {}
    for i, pair in enumerate(pair_names):
        needed = models_of(pair, pairs)
        bad = [m for m in needed if m in blocked]
        print(f"\n{'=' * 78}\n{pair}: {needed[0]} -> {needed[1]}\n{'=' * 78}", flush=True)
        if bad:
            status[pair] = {"ok": False, "error": "; ".join(f"{m}: {blocked[m]}" for m in bad)}
            print(f"*** {pair} se salta: {status[pair]['error']} ***", flush=True)
            continue
        t0 = time.time()
        try:
            cfg = RunConfig(pair=pair, **cfg_kwargs)
            metrics = run_all(cfg)
            status[pair] = {"ok": True, "minutes": (time.time() - t0) / 60, "metrics": metrics,
                            "out_dir": str(Path(cfg.results_root) / (cfg.results_subdir or f"{cfg.hito}/{pair}"))}
        except Exception as e:
            tb = traceback.format_exc()
            traceback.clear_frames(e.__traceback__)  # drop references to the model
            status[pair] = {"ok": False, "error": f"{type(e).__name__}: {e}", "minutes": (time.time() - t0) / 60}
            print(tb, flush=True)
            print(f"*** {pair} falló; sigo con la siguiente pareja. ***", flush=True)
        free_gpu()
        if purge:
            later = {m for p in pair_names[i + 1:] for m in models_of(p, pairs)}
            for m in needed:
                if m not in later:
                    gb = purge_model(m)
                    if gb:
                        print(f"[disco] borrados los pesos de {m} ({gb:.1f} GB); quedan {free_gb(HF_HUB_CACHE):.0f} GB libres",
                              flush=True)
    return status


def write_report(status: dict[str, dict], hito: str, results_root: str) -> Path:
    """One text file with every pair's summary, and an archive of the results."""
    root = Path(results_root) / hito
    root.mkdir(parents=True, exist_ok=True)
    lines = [f"##### Estado de las parejas ({hito}) #####"]
    for pair, st in status.items():
        if st["ok"]:
            lines.append(f"  {pair}: listo en {st['minutes']:.1f} min")
        else:
            lines.append(f"  {pair}: NO corrió - {st['error']}")
    for pair, st in status.items():
        summary = Path(st.get("out_dir", "")) / "summary.txt"
        if st["ok"] and summary.exists():
            lines += ["", summary.read_text().rstrip()]
    text = "\n".join(lines) + "\n"
    (root / "summary_all.txt").write_text(text)
    print("\n" + text, flush=True)
    archive = shutil.make_archive(str(Path(results_root) / hito), "gztar", root_dir=results_root, base_dir=hito)
    print(f"Paquete con todos los resultados: {archive}", flush=True)
    return root / "summary_all.txt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", nargs="+", default=DEFAULT_ORDER)
    ap.add_argument("--hito", default="h3")
    ap.add_argument("--max-facts", type=int, default=None, help="submuestra para pruebas de humo")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--dtype", default=None, choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--relations", nargs="*", default=None)
    ap.add_argument("--fit-on", default=None, choices=["both", "all"])
    ap.add_argument("--extra-fit-on", nargs="*", default=None)
    ap.add_argument("--control-seeds", dest="n_control_seeds", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--no-rescue", dest="rescue", action="store_false", default=None)
    ap.add_argument(
        "--purge-models", action="store_true",
        help="borra los pesos de cada modelo cuando ya no lo necesita ninguna pareja pendiente (ahorra disco)",
    )
    args = ap.parse_args()
    kw = {k: v for k, v in vars(args).items() if v is not None and k not in ("pairs", "purge_models")}
    if "extra_fit_on" in kw:
        kw["extra_fit_on"] = tuple(kw["extra_fit_on"])
    t0 = time.time()
    status = run_pairs(args.pairs, purge=args.purge_models, **kw)
    cfg = RunConfig(pair=args.pairs[0], **kw)
    write_report(status, cfg.hito, cfg.results_root)
    print(f"tiempo total: {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
