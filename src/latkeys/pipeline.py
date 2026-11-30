"""The experiment as resumable stages (HANDOFF §5 part A, §8).

Order for one pair (models are loaded one at a time):

    donor:      label -> extract_keys
    recipient:  label -> extract_keys -> sweep -> transfer -> rescue

Expensive outputs (labels, keys, sweep) are written to disk as they are
produced; re-running a stage resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import mapping
from .cost import CostModel
from .data import (
    frequent_answers,
    generated_answer_shares,
    REPO_ROOT,
    build_prompts,
    choose_swap_partners,
    load_facts,
    load_pairs,
    load_relations,
    model_slug,
    render,
    subsample_facts,
    _stable_int,
)
from .keys import Eta, get_keys
from .metrics import bootstrap_ci, mcnemar, rescue_damage
from .models import LM, environment_report, load_lm, unload
from .patching import answer_logprobs, run_base, run_with_patched_key
from .scoring import is_correct, normalize


@dataclass
class RunConfig:
    pair: str
    hito: str = "h1"
    max_facts: int | None = None  # smoke runs: subsample of the facts
    batch_size: int = 64
    dtype: str = "auto"
    device: str = "auto"
    grid_lo: float = 0.10
    grid_hi: float = 0.50
    grid_step: int = 2
    max_fit: int = 4000
    # Which `fit` facts the map is fitted on: "all" = every fact of the split,
    # known or not (agreed after Hito 1); "both" = facts both models know
    # (the original HANDOFF §4.2 rule, kept as a comparison).
    fit_on: str = "all"
    # Other fit sets to run as an ablation (sweep, transfer and rescue again).
    extra_fit_on: tuple[str, ...] = ()
    max_sweep_val: int = 500
    # Swaps per validation fact in the layer sweep (each with a different Y).
    sweep_partners: int = 3
    # Rotation controls (random, shuffled) are averaged over this many seeds.
    n_control_seeds: int = 5
    # Transfer protocol: Y's answer is never the relation's most frequent answer
    # nor one of the recipient's default answers for the relation, i.e. those it
    # gives in at least `default_answer_share` of the relation's `fit` questions
    # (see avoided_answers).
    avoid_default_answers: bool = True
    default_answer_share: float = 0.05
    # Hito 2 only measures transfer; the rescue protocol starts in Hito 3.
    rescue: bool = True
    # Rescue control with no intervention at all: the unpatched run repeated in
    # the same batches as the patched runs. It measures how many "rescues" are
    # numerical noise (half precision, other batch composition than the labels).
    no_patch_control: bool = True
    # Write the per-question rescue table as parquet (10x smaller than CSV).
    per_question_parquet: bool = False
    max_new_tokens: int = 8
    seed: int = 0
    cache_dir: str = str(REPO_ROOT / "cache")
    results_root: str = str(REPO_ROOT / "results")
    svd_device: str = "auto"
    results_subdir: str | None = None  # default: <hito>/<pair>
    # Debugging only: restrict to some relations, or override the pair's models.
    relations: list[str] | None = None
    donor: str | None = None
    recipient: str | None = None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False) + "\n")


def numerics_ok(lm: LM) -> bool:
    """Tiny end-to-end check that the model produces finite, non-empty output."""
    probe = [render("The capital of {subject} is", x) for x in ("France", "Japan", "the United Kingdom")]
    out = run_base(lm, probe, max_new_tokens=4, batch_size=4, verbose=False)
    keys = get_keys(lm, probe, lm.n_layers // 2, batch_size=4, verbose=False).keys
    return bool(np.isfinite(out.p1).all() and np.isfinite(out.entropy).all() and np.isfinite(keys).all()
                and any(t.strip() for t in out.text))


class Experiment:
    def __init__(self, cfg: RunConfig, verbose: bool = True):
        self.cfg = cfg
        self.verbose = verbose
        pairs = load_pairs()
        self.spec = pairs["pairs"][cfg.pair]
        self.model_cfg = pairs["models"]
        self.donor_id = cfg.donor or self.spec["donor"]
        self.recipient_id = cfg.recipient or self.spec["recipient"]

        facts = load_facts(seed=0)
        if cfg.relations:
            facts = facts[facts["relation"].isin(cfg.relations)].reset_index(drop=True)
        if cfg.max_facts:
            facts = subsample_facts(facts, cfg.max_facts, seed=cfg.seed)
        self.facts = facts.reset_index(drop=True)
        self.relations = load_relations()
        self.prompts = build_prompts(self.facts, self.relations)

        h = hashlib.sha256()
        for fid, p in zip(self.facts["fact_id"], self.prompts):
            h.update(f"{fid}\t{p.text}\n".encode())
        h.update(f"max_new_tokens={cfg.max_new_tokens}".encode())
        self.data_tag = h.hexdigest()[:12]

        sub = cfg.results_subdir or f"{cfg.hito}/{cfg.pair}"
        self.out_dir = Path(cfg.results_root) / sub
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache_root = Path(cfg.cache_dir) / self.data_tag
        self.timings: dict[str, float] = {}
        self.env: dict = {}
        self.model_info: dict[str, dict] = {}
        self.labels: dict[str, pd.DataFrame] = {}
        self._keys: dict[str, tuple[np.ndarray, list[int]]] = {}
        self._maps: dict = {}
        self.layers: dict[str, tuple[int, int]] = {}  # chosen (l_a, l_b) per fit set
        self._avoid: dict[str, list[str]] | None = None
        self._avoid_forms: dict[str, list[str]] | None = None

    # ------------------------------------------------------------------ utils

    def log(self, *a) -> None:
        if self.verbose:
            print(*a, flush=True)

    def model_id(self, role: str) -> str:
        return self.donor_id if role == "donor" else self.recipient_id

    def load(self, role: str) -> LM:
        mid = self.model_id(role)
        t0 = time.time()
        rev = self.model_cfg.get(mid, {}).get("revision")
        extra = self.model_cfg.get(mid, {}).get("load_kwargs") or {}
        lm = load_lm(mid, revision=rev, dtype=self.cfg.dtype, device=self.cfg.device, **extra)
        if not numerics_ok(lm) and self.cfg.dtype == "auto" and lm.device.type == "cuda":
            # Half precision can overflow on some model/GPU combinations (fp16 on a T4).
            self.log(f"[{role}] {mid}: salidas no finitas en {lm.dtype}; recargo en float32")
            unload(lm)
            lm = load_lm(mid, revision=rev, dtype="fp32", device=self.cfg.device, **extra)
            if not numerics_ok(lm):
                raise FloatingPointError(f"{mid}: salidas no finitas también en float32")
        self.model_info[role] = {
            "model_id": mid,
            "revision": lm.revision,
            "n_layers": lm.n_layers,
            "d_model": lm.d_model,
            "n_params": lm.n_params,
            "dtype": str(lm.dtype).replace("torch.", ""),
            "device": str(lm.device),
            "bos_prefix": lm.tokenizer.latkeys_bos_prefix,
        }
        self.log(
            f"[{role}] {mid}: {lm.n_layers} capas, d={lm.d_model}, {lm.n_params / 1e9:.2f}B parámetros, "
            f"{self.model_info[role]['dtype']} en {lm.device} (carga: {time.time() - t0:.0f} s)"
        )
        return lm

    @property
    def best_layers(self) -> tuple[int, int] | None:
        return self.layers.get(self.cfg.fit_on)

    def _fit_on(self, fit_on: str | None) -> str:
        fit_on = fit_on or self.cfg.fit_on
        if fit_on not in ("both", "all"):
            raise ValueError(f"fit_on desconocido: {fit_on}")
        return fit_on

    def _suffix(self, fit_on: str) -> str:
        """File suffix: none for the main fit set, `_fit-<name>` for ablations."""
        return "" if fit_on == self.cfg.fit_on else f"_fit-{fit_on}"

    def _model_dir(self, lm: LM) -> Path:
        dtype = str(lm.dtype).replace("torch.", "")
        d = self.cache_root / f"{model_slug(lm.model_id)}@{(lm.revision or 'main')[:8]}_{dtype}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def model_slug_donor(self) -> str:
        info = self.model_info["donor"]
        return f"{model_slug(info['model_id'])}@{(info['revision'] or 'main')[:8]}_{info['dtype']}"

    def _role_dir(self, role: str) -> Path:
        info = self.model_info[role]
        return self.cache_root / f"{model_slug(info['model_id'])}@{(info['revision'] or 'main')[:8]}_{info['dtype']}"

    def _chunks(self, items: np.ndarray) -> list[np.ndarray]:
        """First a ~1% probe chunk (for the time estimate), then regular chunks."""
        n = len(items)
        if n == 0:
            return []
        bs = self.cfg.batch_size
        first = min(n, max(bs, math.ceil(0.01 * n)))
        size = 16 * bs
        return [items[:first]] + [items[i:i + size] for i in range(first, n, size)]

    def _timed(self, name: str, t0: float) -> None:
        self.timings[name] = self.timings.get(name, 0.0) + time.time() - t0

    def save_config(self) -> None:
        if not self.env:
            self.env = environment_report(verbose=False)
        write_json(
            self.out_dir / "config.json",
            {
                "pair": self.cfg.pair,
                "spec": self.spec,
                "config": asdict(self.cfg),
                "models": self.model_info,
                "environment": self.env,
                "data_tag": self.data_tag,
                "n_facts": len(self.facts),
                "split_sizes": self.facts["split"].value_counts().to_dict(),
                "best_layers": self.best_layers,
                "best_layers_by_fit_set": self.layers,
                "timings_s": self.timings,
            },
        )

    # ----------------------------------------------------------------- labels

    def label(self, lm: LM, role: str) -> pd.DataFrame:
        """Run the model on every fact: generation, correctness, first-token stats
        and the log-prob of the full answer. Resumable."""
        t0 = time.time()
        d = self._model_dir(lm)
        final, partial = d / "labels.parquet", d / "labels.partial.parquet"
        if final.exists():
            df = pd.read_parquet(final)
            self.log(f"[{role}] etiquetas en caché: {final}")
        else:
            done = pd.read_parquet(partial) if partial.exists() else None
            seen = set(done["fact_id"]) if done is not None else set()
            todo = np.array([i for i, f in enumerate(self.facts["fact_id"]) if f not in seen], dtype=np.int64)
            if seen:
                self.log(f"[{role}] reanudando etiquetas: {len(seen)} hechos ya hechos")
            eta = Eta(len(todo), f"etiquetas {role}", self.verbose)
            for chunk in self._chunks(todo):
                part = self._label_chunk(lm, chunk)
                done = part if done is None else pd.concat([done, part], ignore_index=True)
                done.to_parquet(partial, index=False)
                eta.update(len(chunk))
            df = done.set_index("fact_id").loc[self.facts["fact_id"]].reset_index()
            df.to_parquet(final, index=False)
            partial.unlink(missing_ok=True)
        df.to_parquet(self.out_dir / f"labels_{role}.parquet", index=False)
        self.labels[role] = df
        self._timed(f"label_{role}", t0)
        self.log(
            f"[{role}] exactitud: {100 * df['correct'].mean():.1f}% de {len(df)} hechos; "
            f"sujeto localizado en {100 * df['loc_ok'].mean():.2f}% "
            f"(offsets y prefijo coinciden en {100 * df['offsets_agree'].mean():.2f}%)"
        )
        return df

    def _label_chunk(self, lm: LM, idx: np.ndarray) -> pd.DataFrame:
        sub = self.facts.iloc[idx]
        prompts = [self.prompts[i] for i in idx]
        kw = dict(batch_size=self.cfg.batch_size, verbose=False)
        g = run_base(lm, prompts, max_new_tokens=self.cfg.max_new_tokens, **kw)
        lp = answer_logprobs(lm, prompts, list(sub["answer"]), **kw)
        from .keys import encode  # flags only; cheap

        agree = np.concatenate(
            [encode(lm.tokenizer, prompts[i:i + 256]).offsets_agree for i in range(0, len(prompts), 256)]
        )
        return pd.DataFrame(
            {
                "fact_id": sub["fact_id"].to_numpy(),
                "generation": g.text,
                "correct": [is_correct(t, a) for t, a in zip(g.text, sub["aliases"])],
                "first_token": g.first_token,
                "p1": g.p1,
                "p2": g.p2,
                "entropy": g.entropy,
                "answer_logprob": lp,
                "n_pre": g.n_pre,
                "n_post": g.n_post,
                "loc_ok": g.loc_ok,
                "offsets_agree": agree,
            }
        )

    # ------------------------------------------------------------------- keys

    def extract_keys(self, lm: LM, role: str) -> tuple[np.ndarray, list[int]]:
        """Keys of every fact at every grid layer, float16 on disk. Resumable."""
        t0 = time.time()
        d = self._model_dir(lm)
        npy, meta_path = d / "keys.npy", d / "keys.json"
        layers = mapping.layer_grid(lm.n_layers, self.cfg.grid_lo, self.cfg.grid_hi, self.cfg.grid_step)
        N = len(self.facts)
        shape = (N, len(layers), lm.d_model)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        resumable = npy.exists() and meta.get("layers") == layers and meta.get("shape") == list(shape)
        start = int(meta.get("done", 0)) if resumable else 0
        if start < N:
            arr = np.lib.format.open_memmap(npy, mode="r+" if resumable else "w+", dtype=np.float16, shape=shape)
            if start:
                self.log(f"[{role}] reanudando llaves desde el hecho {start}")
            todo = np.arange(start, N)
            eta = Eta(len(todo), f"llaves {role}", self.verbose)
            for chunk in self._chunks(todo):
                out = get_keys(lm, [self.prompts[i] for i in chunk], layers, self.cfg.batch_size, verbose=False)
                arr[chunk] = out.keys
                arr.flush()
                write_json(meta_path, {"layers": layers, "shape": list(shape), "done": int(chunk[-1]) + 1})
                eta.update(len(chunk))
            del arr
        else:
            self.log(f"[{role}] llaves en caché: {npy}")
        keys = np.load(npy, mmap_mode="r")
        self._keys[role] = (keys, layers)
        self.model_info[role]["grid_layers"] = layers
        self._timed(f"keys_{role}", t0)
        self.log(f"[{role}] llaves: {keys.shape} float16 ({keys.nbytes / 2**20:.0f} MB), capas {layers}")
        return keys, layers

    def keys(self, role: str, layer: int, idx: np.ndarray) -> np.ndarray:
        arr, layers = self._keys[role]
        return np.asarray(arr[np.sort(idx), layers.index(layer)], dtype=np.float32)[np.argsort(np.argsort(idx))]

    # ----------------------------------------------------------------- splits

    def known(self) -> pd.DataFrame:
        """Per-fact table: split, who knows the fact, and whether it is usable."""
        a, b = self.labels["donor"], self.labels["recipient"]
        t = self.facts[["fact_id", "subject", "relation", "popularity", "pop_quintile", "split"]].copy()
        t["donor_correct"] = a["correct"].to_numpy()
        t["base_correct"] = b["correct"].to_numpy()
        t["usable"] = (a["loc_ok"] & b["loc_ok"]).to_numpy()
        t["both"] = t["donor_correct"] & t["base_correct"] & t["usable"]
        return t

    def split_report(self) -> pd.DataFrame:
        t = self.known()
        rep = t.groupby("split").agg(
            hechos=("fact_id", "size"),
            sujetos=("subject", "nunique"),
            receptor_sabe=("base_correct", "sum"),
            donante_sabe=("donor_correct", "sum"),
            ambos_saben=("both", "sum"),
        )
        rep["receptor_falla_donante_sabe"] = t[~t["base_correct"] & t["donor_correct"]].groupby("split").size()
        rep = rep.reindex(["fit", "val", "test"]).fillna(0).astype(int)
        rep.to_csv(self.out_dir / "split_report.csv")
        n_fit = int(rep.loc["fit", "ambos_saben"])
        if self.verbose:
            print(rep.to_string())
            print(f"\nHechos para ajustar el mapa (fit, ambos saben): {min(n_fit, self.cfg.max_fit)}")
            print(f"Hechos de fit en total (variante fit_on='all'): {len(self._fit_idx('all'))}")
            if n_fit < 2000:
                print(
                    f"*** AVISO: fit = {n_fit} < 2,000 hechos que ambos saben. Con menos hechos que dimensiones "
                    "el mapa solo queda determinado en el subespacio que cubren. ***"
                )
        return rep

    def _fit_idx(self, fit_on: str | None = None) -> np.ndarray:
        """Rows of the `fit` split the map is fitted on."""
        t = self.known()
        pool = t["both"] if self._fit_on(fit_on) == "both" else t["usable"]
        idx = np.flatnonzero((t["split"] == "fit") & pool)
        if len(idx) > self.cfg.max_fit:
            order = sorted(idx, key=lambda i: _stable_int(f"fit:{self.cfg.seed}:{self.facts.at[i, 'fact_id']}"))
            idx = np.sort(np.array(order[: self.cfg.max_fit]))
        return idx

    def avoided_answers(self) -> dict[str, list[str]]:
        """Answers a swap partner Y must not have, per relation.

        With a broken key the recipient falls back to a default answer for the
        relation ("tennis" for every athlete); when that is Y's answer the
        controls succeed by base rate. Barred, per relation: the most frequent
        answer in the dataset, and every answer the recipient gives in at least
        `default_answer_share` of the relation's `fit` questions. Both are fixed
        without looking at `val` or `test` results.
        """
        if not self.cfg.avoid_default_answers:
            return {}
        if self._avoid is None:
            freq = frequent_answers(self.facts)
            fit = self.facts["split"] == "fit"
            gens = self.labels["recipient"]["generation"].to_numpy()[fit.to_numpy()]
            shares = generated_answer_shares(self.facts[fit], gens, vocabulary=self.facts)
            rows, avoid = [], {}
            for r in freq:
                given = dict(shares.get(r, []))
                defaults = [a for a, p in given.items() if p >= self.cfg.default_answer_share]
                avoid[r] = sorted({freq[r], *defaults})
                for a in avoid[r]:
                    rows.append(
                        {
                            "relation": r,
                            "answer": a,
                            "most_frequent_in_dataset": a == freq[r],
                            "recipient_share_in_fit": round(given.get(a, 0.0), 4),
                        }
                    )
            self._avoid = avoid
            pd.DataFrame(rows).to_csv(self.out_dir / "avoided_answers.csv", index=False)
        return self._avoid

    def _avoided_forms(self) -> dict[str, list[str]]:
        """The barred answers with all their aliases, as the grader would accept them."""
        if self._avoid_forms is None:
            forms = {}
            norm = self.facts["answer"].map(normalize)
            for rel, answers in self.avoided_answers().items():
                barred = {normalize(a) for a in answers}
                rows = self.facts[(self.facts["relation"] == rel) & norm.isin(barred)]
                forms[rel] = sorted({f for aliases in rows["aliases"] for f in aliases} | set(answers))
            self._avoid_forms = forms
        return self._avoid_forms

    def _swap_pairs(self, split: str, cap: int | None = None, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(X, Y) row indices for the transfer protocol within one split."""
        t = self.known()
        pool = self.facts[(t["split"] == split) & t["both"]]
        partners = choose_swap_partners(pool, seed=self.cfg.seed, avoid=self._avoided_forms(), k=k)
        pos = {f: i for i, f in enumerate(self.facts["fact_id"])}
        x = np.array([pos[f] for f in partners["fact_id"]], dtype=np.int64)
        y = np.array([pos[f] for f in partners["partner_id"]], dtype=np.int64)
        if cap and len(x) > cap:
            keep = np.sort(np.random.default_rng(self.cfg.seed).choice(len(x), cap, replace=False))
            x, y = x[keep], y[keep]
        return x, y

    # -------------------------------------------------------------------- maps

    def _svd_device(self) -> str:
        if self.cfg.svd_device != "auto":
            return self.cfg.svd_device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def fit_map(
        self, layer_a: int, layer_b: int, kind: str = "procrustes", fit_on: str | None = None, seed: int | None = None
    ) -> mapping.KeyMap:
        """`seed` only matters for the controls ("random", "shuffled")."""
        fit_on = self._fit_on(fit_on)
        seed = self.cfg.seed if seed is None else seed
        key = (layer_a, layer_b, kind, fit_on, seed if kind != "procrustes" else None)
        if key in self._maps:
            return self._maps[key]
        idx = self._fit_idx(fit_on)
        if len(idx) < 3:
            raise RuntimeError(f"solo hay {len(idx)} hechos para ajustar el mapa (fit_on={fit_on})")
        ka, kb = self.keys("donor", layer_a, idx), self.keys("recipient", layer_b, idx)
        if kind == "procrustes":
            m = mapping.fit_procrustes(ka, kb, device=self._svd_device())
        elif kind == "shuffled":
            m = mapping.fit_shuffled(ka, kb, seed=seed, device=self._svd_device())
        elif kind == "random":
            base = self.fit_map(layer_a, layer_b, fit_on=fit_on)
            m = base.with_rotation(mapping.random_rotation(kb.shape[1], ka.shape[1], seed), "random")
        else:
            raise ValueError(kind)
        self._maps[key] = m
        return m

    # ------------------------------------------------------------------- sweep

    def sweep(self, lm_b: LM, fit_on: str | None = None) -> pd.DataFrame:
        """Transfer accuracy on `val` for every (l_a, l_b) of the grid. Resumable."""
        t0 = time.time()
        fit_on = self._fit_on(fit_on)
        n_fit = len(self._fit_idx(fit_on))
        path = self.out_dir / f"sweep{self._suffix(fit_on)}.csv"
        la_grid, lb_grid = self._keys["donor"][1], self._keys["recipient"][1]
        x, y = self._swap_pairs("val", self.cfg.max_sweep_val, k=self.cfg.sweep_partners)
        if len(x) == 0:
            raise RuntimeError("no hay pares de validación: ningún hecho de `val` lo saben ambos modelos")
        if len(x) < 100:
            self.log(f"*** AVISO: solo {len(x)} swaps de validación; la elección de capas será ruidosa. ***")
        prompts = [self.prompts[i] for i in x]
        ali_x, ali_y = [self.facts.at[i, "aliases"] for i in x], [self.facts.at[i, "aliases"] for i in y]
        ids = self.facts["fact_id"].to_numpy()
        swaps_tag = hashlib.sha256("|".join(f"{ids[i]}>{ids[j]}" for i, j in zip(x, y)).encode()).hexdigest()[:12]
        rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        rows = [r for r in rows if r.get("swaps") == swaps_tag and r.get("n_fit") == n_fit]
        done = {(r["layer_a"], r["layer_b"]) for r in rows}
        grid = [(la, lb) for la in la_grid for lb in lb_grid if (la, lb) not in done]
        self.log(
            f"[barrido, fit={fit_on}] {len(la_grid)}x{len(lb_grid)} pares de capas, {len(x)} swaps de validación "
            f"({len(np.unique(x))} hechos), "
            f"mapa ajustado con {n_fit} hechos"
        )
        eta = Eta(len(grid) * len(x), f"barrido de capas, fit={fit_on}", self.verbose)
        for la, lb in grid:
            new = self.fit_map(la, lb, fit_on=fit_on).apply(self.keys("donor", la, y))
            out = run_with_patched_key(lm_b, prompts, lb, new, self.cfg.max_new_tokens, self.cfg.batch_size, verbose=False)
            rows.append(
                {
                    "layer_a": la,
                    "layer_b": lb,
                    "transfer_acc": float(np.mean([is_correct(t, a) for t, a in zip(out.text, ali_y)])),
                    "kept_original": float(np.mean([is_correct(t, a) for t, a in zip(out.text, ali_x)])),
                    "n": len(x),
                    "n_fit": n_fit,
                    "swaps": swaps_tag,
                }
            )
            pd.DataFrame(rows).to_csv(path, index=False)
            self._maps.pop((la, lb, "procrustes", fit_on, None), None)  # keep memory flat
            eta.update(len(x))
        df = pd.DataFrame(rows).sort_values(["layer_a", "layer_b"]).reset_index(drop=True)
        best = df.sort_values(["transfer_acc", "layer_a", "layer_b"], ascending=[False, True, True]).iloc[0]
        self.layers[fit_on] = (int(best["layer_a"]), int(best["layer_b"]))
        self._timed(f"sweep{self._suffix(fit_on)}", t0)
        la, lb = self.layers[fit_on]
        self.log(
            f"[barrido, fit={fit_on}] mejores capas: l_A={la} ({100 * la / self.model_info['donor']['n_layers']:.0f}% de profundidad), "
            f"l_B={lb} ({100 * lb / self.model_info['recipient']['n_layers']:.0f}%), "
            f"transferencia en val = {100 * best['transfer_acc']:.1f}%"
        )
        self.save_config()
        return df

    # ---------------------------------------------------------------- transfer

    def transfer(self, lm_b: LM, fit_on: str | None = None) -> tuple[pd.DataFrame, dict]:
        """Transfer accuracy on `test` at the chosen layers, with controls."""
        t0 = time.time()
        fit_on = self._fit_on(fit_on)
        la, lb = self.layers[fit_on]
        x, y = self._swap_pairs("test")
        prompts = [self.prompts[i] for i in x]
        ali_x, ali_y = [self.facts.at[i, "aliases"] for i in x], [self.facts.at[i, "aliases"] for i in y]
        ka = self.keys("donor", la, y)
        seeds = [self.cfg.seed + i for i in range(max(1, self.cfg.n_control_seeds))]
        # (condition, seed, keys). The controls are repeated over several seeds.
        runs = [("rotation", self.cfg.seed, self.fit_map(la, lb, fit_on=fit_on).apply(ka))]
        runs += [("random_rotation", sd, self.fit_map(la, lb, "random", fit_on, sd).apply(ka)) for sd in seeds]
        runs += [("shuffled_rotation", sd, self.fit_map(la, lb, "shuffled", fit_on, sd).apply(ka)) for sd in seeds]
        runs.append(("self_swap", self.cfg.seed, self.keys("recipient", lb, y)))
        frames, metrics = [], {
            "n_swaps": len(x), "layer_a": la, "layer_b": lb, "fit_on": fit_on, "n_fit": len(self._fit_idx(fit_on)),
            "n_control_seeds": len(seeds), "avoided_answers": self.avoided_answers(),
        }
        eta = Eta(len(runs) * len(x), f"transferencia (test), fit={fit_on}", self.verbose)
        for name, sd, new in runs:
            out = run_with_patched_key(lm_b, prompts, lb, new, self.cfg.max_new_tokens, self.cfg.batch_size, verbose=False)
            frames.append(
                pd.DataFrame(
                    {
                        "fact_id": self.facts["fact_id"].to_numpy()[x],
                        "partner_id": self.facts["fact_id"].to_numpy()[y],
                        "pair": self.cfg.pair,
                        "condition": name,
                        "seed": sd,
                        "relation": self.facts["relation"].to_numpy()[x],
                        "subject": self.facts["subject"].to_numpy()[x],
                        "success": [is_correct(t, a) for t, a in zip(out.text, ali_y)],
                        "kept_original": [is_correct(t, a) for t, a in zip(out.text, ali_x)],
                        "generation": out.text,
                        "layer_a": la,
                        "layer_b": lb,
                        "map_fit": fit_on,
                    }
                )
            )
            eta.update(len(x))
        df = pd.concat(frames, ignore_index=True)
        for name, f in df.groupby("condition", sort=False):
            # Seeds are pooled; resampling subjects keeps a subject's repeats together.
            metrics[name] = bootstrap_ci(f["success"].to_numpy(), f["subject"].to_numpy(), seed=self.cfg.seed)
            if f["seed"].nunique() > 1:
                metrics[name]["per_seed"] = [float(v) for v in f.groupby("seed")["success"].mean()]
        df.to_csv(self.out_dir / f"transfer_per_question{self._suffix(fit_on)}.csv", index=False)
        ss = metrics["self_swap"]["estimate"]
        metrics["retention_vs_self_swap"] = metrics["rotation"]["estimate"] / ss if ss else float("nan")
        self._timed(f"transfer{self._suffix(fit_on)}", t0)
        return df, metrics

    # ------------------------------------------------------------------ rescue

    def rescue(self, lm_b: LM, fit_on: str | None = None, n_identity_check: int = 256) -> tuple[pd.DataFrame, dict]:
        """Rescue protocol on `test`: the donor key of the *same* subject.

        Every test question is run under every key condition, so both the oracle
        detector (intervene exactly on base failures) and "always intervene" can
        be read from the same table.
        """
        t0 = time.time()
        fit_on = self._fit_on(fit_on)
        la, lb = self.layers[fit_on]
        t = self.known()
        idx = np.flatnonzero((t["split"] == "test") & t["usable"])
        prompts = [self.prompts[i] for i in idx]
        aliases = [self.facts.at[i, "aliases"] for i in idx]
        lab_a, lab_b = self.labels["donor"].iloc[idx], self.labels["recipient"].iloc[idx]
        base = lab_b["correct"].to_numpy()
        own = self.keys("recipient", lb, idx)
        ka = self.keys("donor", la, idx)
        donor_mapped = self.fit_map(la, lb, fit_on=fit_on).apply(ka)
        seeds = [self.cfg.seed + i for i in range(max(1, self.cfg.n_control_seeds))]
        # (condition, seed, keys as a thunk). The controls are repeated over several seeds.
        runs = [("donor_key", self.cfg.seed, lambda: donor_mapped)]
        runs += [("random_rotation", sd, lambda sd=sd: self.fit_map(la, lb, "random", fit_on, sd).apply(ka)) for sd in seeds]
        runs += [("shuffled_rotation", sd, lambda sd=sd: self.fit_map(la, lb, "shuffled", fit_on, sd).apply(ka)) for sd in seeds]
        runs += [("noise", sd, lambda sd=sd: mapping.noise_keys(own, donor_mapped, seed=sd)) for sd in seeds]
        if self.cfg.no_patch_control:
            runs.append(("no_patch", self.cfg.seed, None))
        metrics: dict = {
            "n_test": len(idx), "layer_a": la, "layer_b": lb, "acc_base": float(base.mean()),
            "fit_on": fit_on, "n_fit": len(self._fit_idx(fit_on)), "n_control_seeds": len(seeds),
        }

        # Sanity check of the patching machinery: the recipient's own key must
        # reproduce the unpatched run. The reference is a fresh unpatched run in
        # the same batches, so the check is exact even in half precision. The
        # agreement with the stored labels (other batches, other padding) is
        # reported apart: it measures numerical noise, not the patching.
        k = min(n_identity_check, len(idx))
        gen = dict(max_new_tokens=self.cfg.max_new_tokens, batch_size=self.cfg.batch_size, verbose=False)
        ident = run_with_patched_key(lm_b, prompts[:k], lb, own[:k], **gen)
        fresh = run_base(lm_b, prompts[:k], **gen)
        same = np.mean([a == b for a, b in zip(ident.text, fresh.text)])
        same_labels = np.mean([a == b for a, b in zip(fresh.text, lab_b["generation"].iloc[:k])])
        metrics["identity_patch_agreement"] = float(same)
        metrics["rebatch_agreement"] = float(same_labels)
        self.log(
            f"[rescate] parche identidad (llave propia): {100 * same:.1f}% de {k} generaciones idénticas a la base"
            f" | misma corrida base en otros lotes: {100 * same_labels:.1f}%"
        )
        if same < 1:
            # The own keys were read in other batches (other padding). In half
            # precision the state at the subject depends slightly on the batch, so
            # putting the stored key back is not a perfect no-op, and bf16 amplifies
            # the difference enough to flip a late token now and then. Every key
            # condition runs in these same batches, so comparisons between them
            # are not affected. In fp32 the check is exact.
            self.log("[rescate] (no es exacto en media precisión: las llaves se leyeron en otros lotes; "
                     "es ruido numérico, no un fallo del parche)")

        cm = CostModel(
            self.model_info["donor"]["n_params"], self.model_info["recipient"]["n_params"],
            la, self.model_info["donor"]["n_layers"], lb, self.model_info["recipient"]["n_layers"],
        )
        frames = []
        eta = Eta(len(runs) * len(idx), f"rescate (test), fit={fit_on}", self.verbose)
        fact_ids = self.facts["fact_id"].to_numpy()[idx]
        for name, sd, make_keys in runs:
            # Each condition is cached as soon as it finishes, so a dropped
            # session resumes at the next condition.
            tag = name if sd == self.cfg.seed else f"{name}_s{sd}"
            cache = self._role_dir("recipient") / f"rescue_{self.model_slug_donor()}_{fit_on}_{la}-{lb}_{tag}.parquet"
            done = pd.read_parquet(cache) if cache.exists() else None
            if done is not None and done["fact_id"].tolist() == fact_ids.tolist() and int(done["n_fit"].iloc[0]) == metrics["n_fit"]:
                self.log(f"[rescate, fit={fit_on}] {tag}: en caché")
                out_text, out_p1 = done["generation"].tolist(), done["p1"].to_numpy()
            else:
                if make_keys is None:  # no intervention
                    out = run_base(lm_b, prompts, max_new_tokens=self.cfg.max_new_tokens,
                                   batch_size=self.cfg.batch_size, verbose=False)
                else:
                    out = run_with_patched_key(lm_b, prompts, lb, make_keys(), self.cfg.max_new_tokens,
                                               self.cfg.batch_size, verbose=False)
                out_text, out_p1 = out.text, out.p1
                pd.DataFrame(
                    {"fact_id": fact_ids, "generation": out_text, "p1": out_p1, "n_fit": metrics["n_fit"]}
                ).to_parquet(cache, index=False)
            patched = np.array([is_correct(tx, a) for tx, a in zip(out_text, aliases)])
            fired = ~base
            f = pd.DataFrame(
                {
                    "fact_id": fact_ids,
                    "pair": self.cfg.pair,
                    "condition": name,
                    "relation": self.facts["relation"].to_numpy()[idx],
                    "subject": self.facts["subject"].to_numpy()[idx],
                    "popularity": self.facts["popularity"].to_numpy()[idx],
                    "base_correct": base,
                    "donor_correct": lab_a["correct"].to_numpy(),
                    "gate_score": np.nan,
                    "fired": fired,
                    "patched_correct": patched,
                    "accepted": fired,
                    "final_correct": np.where(fired, patched, base),
                    "n_pre": lab_b["n_pre"].to_numpy(),
                    "n_post": lab_b["n_post"].to_numpy(),
                    "layer_a": la,
                    "layer_b": lb,
                    "gate": "oracle",
                    "map_fit": fit_on,
                    "n_pre_donor": lab_a["n_pre"].to_numpy(),
                    "p1_base": lab_b["p1"].to_numpy(),
                    "p1_patched": out_p1,
                    "base_generation": lab_b["generation"].to_numpy(),
                    "patched_generation": out_text,
                    "seed": sd,
                }
            )
            frames.append(f)
            eta.update(len(idx))
        df = pd.concat(frames, ignore_index=True)
        for name, f in df.groupby("condition", sort=False):
            metrics[name] = self._rescue_metrics(f, cm)
        metrics["donor_minus_control"] = self._rescue_vs_controls(df)
        if self.cfg.per_question_parquet:
            df.to_parquet(self.out_dir / f"per_question{self._suffix(fit_on)}.parquet", index=False, compression="zstd")
        else:
            df.to_csv(self.out_dir / f"per_question{self._suffix(fit_on)}.csv", index=False)
        self._timed(f"rescue{self._suffix(fit_on)}", t0)
        return df, metrics

    def _rescue_metrics(self, f: pd.DataFrame, cm: CostModel) -> dict:
        """Metrics of one key condition. `f` may hold several seeds of a control.

        Seeds are pooled: rates are means over seeds, counts are per-seed means,
        and the bootstrap resamples subjects, which keeps a question's repeats
        together. McNemar needs one outcome per question, so it is only reported
        for single-seed conditions.
        """
        n_seeds = int(f["seed"].nunique()) if "seed" in f else 1
        base, patched = f["base_correct"].to_numpy(), f["patched_correct"].to_numpy()
        subj = f["subject"].to_numpy()
        rescued = ~base & patched
        seed = self.cfg.seed

        def per_seed(d: dict) -> dict:
            if n_seeds == 1:
                return d
            # sizes are the same for every seed; outcomes become per-seed means
            d = {k: (v // n_seeds if k in SIZE_KEYS else v) for k, v in d.items()}
            return {k: (v / n_seeds if k in OUTCOME_KEYS else v) for k, v in d.items()}

        one = f[f["seed"] == f["seed"].iloc[0]] if "seed" in f else f
        out = {
            "n_seeds": n_seeds,
            "oracle": {
                **per_seed(rescue_damage(base, f["final_correct"].to_numpy())),
                "rescue_rate_ci": bootstrap_ci(rescued, subj, weights=~base, seed=seed),
                "extra_cost": cm.extra_cost("oracle", one["n_pre_donor"], one["n_pre"], one["n_post"], one["fired"]),
            },
            "always": {
                **per_seed(rescue_damage(base, patched)),
                "mcnemar": mcnemar(base, patched) if n_seeds == 1 else None,
                "delta_acc_ci": bootstrap_ci(patched.astype(float) - base.astype(float), subj, seed=seed),
                "extra_cost": cm.extra_cost("G0", one["n_pre_donor"], one["n_pre"], one["n_post"]),
            },
            "by_donor_knowledge": {},
        }
        if n_seeds > 1:
            out["oracle"]["rescue_rate_per_seed"] = [
                float(g["patched_correct"][~g["base_correct"]].mean()) for _, g in f.groupby("seed")
            ]
        for label, mask in (("donor_knows", f["donor_correct"].to_numpy()), ("donor_does_not_know", ~f["donor_correct"].to_numpy())):
            miss = ~base & mask
            out["by_donor_knowledge"][label] = {
                "n_base_miss": int(miss.sum()) // n_seeds,
                "rescued": float((rescued & mask).sum()) / n_seeds if n_seeds > 1 else int((rescued & mask).sum()),
                "rescue_rate_ci": bootstrap_ci(rescued & mask, subj, weights=miss, seed=seed),
            }
        return out

    def _rescue_vs_controls(self, df: pd.DataFrame) -> dict:
        """Rescue rate of the donor key minus each control, paired by question.

        For every base failure: rescued by the donor key (0/1) minus the share of
        the control's seeds that rescued it. Bootstrap over subjects. Reported on
        all base failures and on those where the donor does / does not know the fact.
        """
        d = df[df["condition"] == "donor_key"].set_index("fact_id")
        miss = ~d["base_correct"].to_numpy()
        subj, knows = d["subject"].to_numpy(), d["donor_correct"].to_numpy()
        got = d["patched_correct"].to_numpy().astype(float)
        out = {}
        for name, f in df[df["condition"] != "donor_key"].groupby("condition", sort=False):
            ctrl = f.groupby("fact_id")["patched_correct"].mean().reindex(d.index).to_numpy()
            diff = got - ctrl
            # bootstrap_ci computes sum(values) / sum(weights): values must be 0 outside the subset
            out[name] = {
                label: bootstrap_ci(diff * mask, subj, weights=mask, seed=self.cfg.seed)
                for label, mask in (("all", miss), ("donor_knows", miss & knows), ("donor_does_not_know", miss & ~knows))
            }
        return out

    # ----------------------------------------------------------------- summary

    def figures(self, sweep: pd.DataFrame, transfer: dict, rescue: dict | None = None, fit_on: str | None = None) -> list[Path]:
        from . import plots

        fit_on = self._fit_on(fit_on)
        suf = self._suffix(fit_on)
        a, b = self.model_info["donor"], self.model_info["recipient"]
        name = f"{self.cfg.pair}: {self.donor_id.split('/')[-1]} -> {self.recipient_id.split('/')[-1]}"
        la, lb = self.layers[fit_on]
        sub = f"{name} · mapa ajustado con {FIT_LABELS[fit_on]} ({transfer['n_fit']})"
        figs = [
            plots.plot_sweep(
                sweep, a["n_layers"], b["n_layers"], self.out_dir / f"fig_sweep{suf}.png",
                "Transferencia en validación por par de capas", sub,
            ),
            plots.plot_transfer(
                transfer, self.out_dir / f"fig_transfer{suf}.png",
                f"Transferencia: llave de otro sujeto (l_A={la}, l_B={lb})", sub,
            ),
        ]
        if rescue:
            figs.append(
                plots.plot_rescue(
                    rescue, self.out_dir / f"fig_rescue{suf}.png",
                    f"Rescate con detector oráculo: llave del mismo sujeto (l_A={la}, l_B={lb})", sub,
                )
            )
        return figs

    def save_metrics(self, variants: dict[str, dict]) -> dict:
        """`variants[fit_on]` holds {"sweep": DataFrame, "transfer": dict, "rescue": dict}.

        The main fit set (cfg.fit_on) is also written at the top level.
        """
        out_variants = {}
        for fit_on, v in variants.items():
            out_variants[fit_on] = {
                "n_fit_map": int(len(self._fit_idx(fit_on))),
                "best_layers": self.layers.get(fit_on),
                "sweep_best_val": float(v["sweep"]["transfer_acc"].max()),
                "sweep_n_val": int(v["sweep"]["n"].iloc[0]),
                "transfer": v.get("transfer"),
                "rescue": v.get("rescue"),
            }
        main = out_variants[self.cfg.fit_on]
        metrics = {
            "pair": self.cfg.pair,
            "hito": self.cfg.hito,
            "donor": self.donor_id,
            "recipient": self.recipient_id,
            "n_facts": len(self.facts),
            "acc_donor": float(self.labels["donor"]["correct"].mean()),
            "acc_recipient": float(self.labels["recipient"]["correct"].mean()),
            "fit_on": self.cfg.fit_on,
            **main,
            "variants": out_variants,
        }
        write_json(self.out_dir / "metrics.json", metrics)
        self.save_config()
        return metrics


SIZE_KEYS = ("n", "n_base_miss", "n_base_hit")
OUTCOME_KEYS = ("rescued", "damaged", "net_gain")

FIT_LABELS = {"both": "hechos de fit que ambos saben", "all": "todos los hechos de fit"}


def pct(ci: dict) -> str:
    """'12.3% [10.1, 14.6]' from a bootstrap dict."""
    e, lo, hi = ci["estimate"], ci["ci_low"], ci["ci_high"]
    if e is None or not math.isfinite(e):
        return "n/d"
    return f"{100 * e:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def pts(ci: dict) -> str:
    """'+1.2 [+0.3, +2.1]' in percentage points, from a bootstrap dict of a difference."""
    e, lo, hi = ci["estimate"], ci["ci_low"], ci["ci_high"]
    if e is None or not math.isfinite(e):
        return "n/d"
    return f"{100 * e:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def _variant_lines(v: dict, fit_on: str) -> list[str]:
    L = [
        f"## Mapa ajustado con {FIT_LABELS[fit_on]}: {v['n_fit_map']} hechos | capas (l_A, l_B) = "
        f"{tuple(v['best_layers'])} | transferencia en val {100 * v['sweep_best_val']:.1f}% ({v['sweep_n_val']} swaps)"
    ]
    tr = v.get("transfer")
    if tr:
        L.append(f"-- Transferencia en test ({tr['n_swaps']} swaps), IC 95% por sujeto --")
        for k in ("rotation", "self_swap", "random_rotation", "shuffled_rotation"):
            line = f"  {k:<18} {pct(tr[k])}"
            if tr[k].get("per_seed"):
                ps = tr[k]["per_seed"]
                line += f" | media de {len(ps)} semillas, de {100 * min(ps):.1f}% a {100 * max(ps):.1f}%"
            L.append(line)
        r = tr["retention_vs_self_swap"]
        L.append(f"  retención vs self-swap: {100 * r:.0f}%" if r is not None and math.isfinite(r) else "  retención: n/d")
    rs = v.get("rescue")
    if rs:
        L.append(
            f"-- Rescate en test ({rs['n_test']} preguntas, exactitud base {100 * rs['acc_base']:.1f}%), detector oráculo --"
        )
        line = f"  parche identidad: {100 * rs['identity_patch_agreement']:.1f}% idéntico a la base"
        if "rebatch_agreement" in rs:
            line += f" | base repetida en otros lotes: {100 * rs['rebatch_agreement']:.1f}% idéntica"
        L.append(line)
        num = lambda v: f"{v:d}" if isinstance(v, int) else f"{v:.1f}"
        conds = tuple(k for k in ("donor_key", "random_rotation", "shuffled_rotation", "noise", "no_patch") if k in rs)
        for k in conds:
            o, a = rs[k]["oracle"], rs[k]["always"]
            line = (
                f"  {k:<18} rescate {pct(o['rescue_rate_ci'])} ({num(o['rescued'])}/{num(o['n_base_miss'])}) | "
                f"si interviene siempre: daño {100 * a['damage_rate']:.1f}% ({num(a['damaged'])}/{num(a['n_base_hit'])}), "
                f"neto {a['net_gain']:+.0f}"
            )
            if o.get("rescue_rate_per_seed"):
                ps = o["rescue_rate_per_seed"]
                line += f" | {len(ps)} semillas, de {100 * min(ps):.1f}% a {100 * max(ps):.1f}%"
            L.append(line)
        L.append("  rescate según si el donante sabe el hecho (H3):")
        for k in conds:
            dk = rs[k]["by_donor_knowledge"]
            yes, no = dk["donor_knows"], dk["donor_does_not_know"]
            L.append(
                f"    {k:<18} sabe: {pct(yes['rescue_rate_ci'])} ({num(yes['rescued'])}/{num(yes['n_base_miss'])}) | "
                f"no sabe: {pct(no['rescue_rate_ci'])} ({num(no['rescued'])}/{num(no['n_base_miss'])})"
            )
        if rs.get("donor_minus_control"):
            L.append("  llave del donante menos cada control, en puntos (pareado por pregunta, IC 95% por sujeto):")
            for k, v in rs["donor_minus_control"].items():
                L.append(
                    f"    vs {k:<18} todos: {pts(v['all'])} | donante sabe: {pts(v['donor_knows'])} | "
                    f"no sabe: {pts(v['donor_does_not_know'])}"
                )
    return L


H2_MIN_TRANSFER = 0.30  # HANDOFF §8: "como guía, >= ~30%"
H2_MAX_CONTROL = 0.03  # HANDOFF §8: "los controles quedan <= ~3%"


def h2_guide(metrics: dict) -> dict:
    """The Hito 2 condition to go on (HANDOFF §8), on the main fit set."""
    tr = metrics["transfer"]
    rot = tr["rotation"]["estimate"]
    controls = {k: tr[k]["estimate"] for k in ("random_rotation", "shuffled_rotation")}
    return {
        "transfer": rot,
        "transfer_ok": bool(rot >= H2_MIN_TRANSFER),
        "controls": controls,
        "controls_ok": bool(max(controls.values()) <= H2_MAX_CONTROL),
        "fit_on": metrics["fit_on"],
    }


def h2_guide_lines(metrics: dict) -> list[str]:
    g = h2_guide(metrics)
    yes = lambda ok: "cumple" if ok else "NO cumple"
    worst = max(g["controls"].values())
    L = [
        f"## Guía del Hito 2 (mapa principal: {FIT_LABELS[g['fit_on']]})",
        f"  transferencia {100 * g['transfer']:.1f}% (guía: >= {100 * H2_MIN_TRANSFER:.0f}%): {yes(g['transfer_ok'])}",
        f"  peor control {100 * worst:.1f}% (guía: <= {100 * H2_MAX_CONTROL:.0f}%): {yes(g['controls_ok'])}",
    ]
    return L


def summary_text(metrics: dict, config: dict | None = None) -> str:
    """Compact text block to paste back in the chat."""
    L = [
        f"=== Resumen {metrics['pair']}: {metrics['donor']} -> {metrics['recipient']} ===",
        f"hechos: {metrics['n_facts']} | exactitud donante {100 * metrics['acc_donor']:.1f}% | "
        f"receptor {100 * metrics['acc_recipient']:.1f}%",
    ]
    if config:
        ss = config.get("split_sizes", {})
        L.append(f"splits (hechos): fit {ss.get('fit')} | val {ss.get('val')} | test {ss.get('test')}")
    for fit_on, v in metrics["variants"].items():
        L += _variant_lines(v, fit_on)
    if str(metrics.get("hito", "")).startswith("h2") and metrics.get("transfer"):
        L += h2_guide_lines(metrics)
    if config:
        env = config.get("environment", {})
        total = sum(v for k, v in config.get("timings_s", {}).items() if k != "wall_total")
        L.append(
            f"entorno: {env.get('gpu') or 'CPU'} | torch {env.get('torch')} | transformers {env.get('transformers')} | "
            f"commit {str(env.get('commit'))[:10]} | tiempo de cómputo {total / 60:.1f} min"
        )
    return "\n".join(L)


def run_all(cfg: RunConfig, verbose: bool = True) -> dict:
    """Every stage for one pair, one model in memory at a time."""
    exp = Experiment(cfg, verbose)
    exp.env = environment_report(verbose)
    lm = exp.load("donor")
    exp.label(lm, "donor")
    exp.extract_keys(lm, "donor")
    unload(lm)
    lm = exp.load("recipient")
    exp.label(lm, "recipient")
    exp.extract_keys(lm, "recipient")
    exp.split_report()
    variants = {}
    for fit_on in (cfg.fit_on, *cfg.extra_fit_on):
        sweep = exp.sweep(lm, fit_on)
        _, transfer = exp.transfer(lm, fit_on)
        rescue = exp.rescue(lm, fit_on)[1] if cfg.rescue else None
        variants[fit_on] = {"sweep": sweep, "transfer": transfer, "rescue": rescue}
        exp.figures(sweep, transfer, rescue, fit_on)
    unload(lm)
    metrics = exp.save_metrics(variants)
    text = summary_text(metrics, json.loads((exp.out_dir / "config.json").read_text()))
    (exp.out_dir / "summary.txt").write_text(text + "\n")
    if verbose:
        print()
        print(text)
    return metrics
