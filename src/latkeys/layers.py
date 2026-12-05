"""Does one rotation per model pair serve every pair of layers? (HANDOFF_CAPAS.md)

The map of the first experiment is fitted per cell (l_A, l_B) of the layer grid:

    z_hat_B = mu_B(l_B) + s(l_A, l_B) * R(l_A, l_B) (z_A - mu_A(l_A))

Here R is fitted once, at a reference cell, and reused at every other cell.
Means and scale are still taken at the layers where the key is read and written:
they are per-layer statistics that need no correspondence between facts.

Conditions at a cell:

    refit            the cell's own map (the ceiling; what the layer sweep measures)
    frozen_rotation  the reference R with the cell's means and scale
    frozen_all       the reference map as is: R, means and scale   (validation only)
    random_rotation  a Haar rotation with the cell's means and scale (control)

Stages, all resumable: `run_val` (every cell, validation swaps), `run_selfswap`
(the recipient's own key at every layer, no map involved) and `run_test` (the
useful cells, test swaps, with the control).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import mapping
from .keys import Eta
from .mapping import KeyMap
from .metrics import bootstrap_ci
from .models import LM, environment_report, unload
from .patching import run_with_patched_key
from .pipeline import Experiment, RunConfig, pct, summary_text, write_json
from .scoring import is_correct

Cell = tuple[int, int]
VAL_CONDITIONS = ("frozen_rotation", "frozen_all")
TEST_CONDITIONS = ("refit", "frozen_rotation", "random_rotation")


# ------------------------------------------------------------------ pure parts


def layer_moments(keys: np.ndarray) -> tuple[np.ndarray, float]:
    """Mean key and Frobenius norm of the centered keys of one layer."""
    k = np.asarray(keys, dtype=np.float64)
    mu = k.mean(0)
    return mu, float(np.linalg.norm(k - mu))


def frozen_map(ref: KeyMap, mu_a: np.ndarray, mu_b: np.ndarray, s: float) -> KeyMap:
    """The reference rotation with the means and scale of another cell."""
    return KeyMap(mu_a, mu_b, ref.R, s, ref.rank, ref.n_fit, "frozen_rotation")


def rotation_agreement(r1: np.ndarray, r2: np.ndarray) -> float:
    """Cosine between two rotations as vectors: <R1, R2>_F / (|R1| |R2|).

    1 for the same rotation; about 0 for unrelated ones in high dimension.
    """
    den = np.linalg.norm(r1) * np.linalg.norm(r2)
    return float(np.sum(r1 * r2) / den) if den else float("nan")


def centered_cosine(keys_1: np.ndarray, keys_2: np.ndarray) -> float:
    """Mean cosine between the centered keys of the same facts at two layers.

    How much of a key survives from one layer to another *in the model's own
    coordinates*: if it is high, a rotation fitted at one layer has reason to
    work at the other.
    """
    a = np.asarray(keys_1, dtype=np.float64)
    b = np.asarray(keys_2, dtype=np.float64)
    a, b = a - a.mean(0), b - b.mean(0)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ok = den > 0
    return float(np.mean(np.sum(a[ok] * b[ok], axis=1) / den[ok])) if ok.any() else float("nan")


def useful_cells(sweep: pd.DataFrame, frac: float) -> list[Cell]:
    """Cells whose refit transfer on validation is at least `frac` of the best.

    Where the cell's own map barely transfers, the ratio frozen / refit says
    nothing; those cells are left out of the test stage.
    """
    best = float(sweep["transfer_acc"].max())
    # The tolerance keeps a cell that sits exactly on the threshold (13 hits against 26)
    # on the same side whether the rates were just computed or read back from sweep.csv.
    keep = sweep[sweep["transfer_acc"] >= frac * best - 1e-9] if best > 0 else sweep.iloc[:0]
    return sorted((int(a), int(b)) for a, b in zip(keep["layer_a"], keep["layer_b"]))


def grid_distance(cell: Cell, ref: Cell, la_grid: list[int], lb_grid: list[int]) -> tuple[int, int]:
    """Signed distance to the reference in grid steps, per axis."""
    return la_grid.index(cell[0]) - la_grid.index(ref[0]), lb_grid.index(cell[1]) - lb_grid.index(ref[1])


def neighbor_cells(ref: Cell, la_grid: list[int], lb_grid: list[int]) -> list[Cell]:
    """Cells one grid step away from the reference along exactly one axis."""
    out = []
    for la in la_grid:
        for lb in lb_grid:
            da, db = grid_distance((la, lb), ref, la_grid, lb_grid)
            if abs(da) + abs(db) == 1:
                out.append((la, lb))
    return out


def wide_table(per_question: pd.DataFrame) -> pd.DataFrame:
    """One row per (cell, swap): success under each condition.

    The control is averaged over its seeds, so `random_rotation` is a rate.
    """
    keys = ["layer_a", "layer_b", "fact_id", "partner_id"]
    t = per_question.groupby(keys + ["condition"], sort=False)["success"].mean().unstack("condition")
    return t.reset_index()


def retention(wide: pd.DataFrame, cells: list[Cell], seed: int = 0) -> dict:
    """sum(frozen successes) / sum(refit successes) over `cells`, CI by subject.

    The same swaps are used in every cell, so resampling subjects resamples them
    in all cells at once.
    """
    idx = pd.MultiIndex.from_arrays([wide["layer_a"], wide["layer_b"]])
    t = wide[idx.isin(cells)]
    if t.empty:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_cells": 0}
    ci = bootstrap_ci(t["frozen_rotation"].to_numpy(), t["subject"].to_numpy(), t["refit"].to_numpy(), seed=seed)
    ci["n_cells"] = len(set(zip(t["layer_a"], t["layer_b"])))
    ci["frozen"] = float(t["frozen_rotation"].mean())
    ci["refit"] = float(t["refit"].mean())
    return ci


# ------------------------------------------------------------------ the study


class LayerStudy:
    def __init__(self, exp: Experiment, sweep: pd.DataFrame, useful_frac: float = 0.5):
        self.exp = exp
        self.sweep = sweep
        self.useful_frac = useful_frac
        self.fit_on = exp.cfg.fit_on
        self.ref: Cell = exp.layers[self.fit_on]
        self.la_grid: list[int] = list(exp._keys["donor"][1])
        self.lb_grid: list[int] = list(exp._keys["recipient"][1])
        self.fit_idx = exp._fit_idx(self.fit_on)
        self.ref_map = exp.fit_map(*self.ref, fit_on=self.fit_on)
        self._moments: dict[tuple[str, int], tuple[np.ndarray, float]] = {}
        self._random: dict[int, np.ndarray] = {}
        self._cos: dict[tuple[str, int], float] = {}

    # ---------------------------------------------------------------- maps

    def moments(self, role: str, layer: int) -> tuple[np.ndarray, float]:
        if (role, layer) not in self._moments:
            self._moments[(role, layer)] = layer_moments(self.exp.keys(role, layer, self.fit_idx))
        return self._moments[(role, layer)]

    def cell_stats(self, cell: Cell) -> tuple[np.ndarray, np.ndarray, float]:
        (mu_a, norm_a), (mu_b, norm_b) = self.moments("donor", cell[0]), self.moments("recipient", cell[1])
        return mu_a, mu_b, norm_b / norm_a

    def map_for(self, condition: str, cell: Cell, seed: int | None = None) -> KeyMap:
        if condition == "refit":
            return self.exp.fit_map(*cell, fit_on=self.fit_on)
        if condition == "frozen_all":
            return self.ref_map
        mu_a, mu_b, s = self.cell_stats(cell)
        if condition == "frozen_rotation":
            return frozen_map(self.ref_map, mu_a, mu_b, s)
        if condition == "random_rotation":
            if seed not in self._random:
                self._random[seed] = mapping.random_rotation(len(mu_b), len(mu_a), seed)
            R = self._random[seed]
            return KeyMap(mu_a, mu_b, R, s, min(R.shape), self.ref_map.n_fit, "random")
        raise ValueError(condition)

    def key_cosine(self, role: str, layer: int) -> float:
        """Cosine between a model's keys at `layer` and at its reference layer."""
        if (role, layer) not in self._cos:
            ref_layer = self.ref[0] if role == "donor" else self.ref[1]
            self._cos[(role, layer)] = centered_cosine(
                self.exp.keys(role, layer, self.fit_idx), self.exp.keys(role, ref_layer, self.fit_idx)
            )
        return self._cos[(role, layer)]

    # --------------------------------------------------------------- helpers

    def _swaps(self, split: str) -> tuple[np.ndarray, np.ndarray, str]:
        exp = self.exp
        if split == "val":
            x, y = exp._swap_pairs("val", exp.cfg.max_sweep_val, k=exp.cfg.sweep_partners)
        else:
            x, y = exp._swap_pairs("test")
        ids = exp.facts["fact_id"].to_numpy()
        tag = hashlib.sha256("|".join(f"{ids[i]}>{ids[j]}" for i, j in zip(x, y)).encode()).hexdigest()[:12]
        return x, y, f"{tag}@{self.ref[0]}-{self.ref[1]}"

    def _generate(self, lm_b: LM, x: np.ndarray, layer_b: int, new_keys: np.ndarray):
        exp = self.exp
        return run_with_patched_key(
            lm_b, [exp.prompts[i] for i in x], layer_b, new_keys, exp.cfg.max_new_tokens, exp.cfg.batch_size,
            verbose=False,
        )

    def _aliases(self, idx: np.ndarray) -> list:
        return [self.exp.facts.at[i, "aliases"] for i in idx]

    @staticmethod
    def _resume(path: Path, tag: str) -> list[dict]:
        rows = pd.read_csv(path, dtype={"tag": str}).to_dict("records") if path.exists() else []
        return [r for r in rows if r.get("tag") == tag]

    # ------------------------------------------------------------ validation

    def run_val(self, lm_b: LM) -> pd.DataFrame:
        """Every cell on the validation swaps of the sweep: frozen maps vs the refit."""
        exp, t0 = self.exp, time.time()
        path = exp.out_dir / "layers_val.csv"
        x, y, tag = self._swaps("val")
        ali_y = self._aliases(y)
        refit = {(int(r.layer_a), int(r.layer_b)): float(r.transfer_acc) for r in self.sweep.itertuples()}
        rows = self._resume(path, tag)
        done = {(r["layer_a"], r["layer_b"]) for r in rows}
        todo = [(la, lb) for la in self.la_grid for lb in self.lb_grid if (la, lb) not in done]
        exp.log(
            f"[capas, val] referencia (l_A, l_B) = {self.ref}; {len(todo)} celdas por correr, {len(x)} swaps, "
            f"{len(VAL_CONDITIONS)} condiciones"
        )
        eta = Eta(len(todo) * len(VAL_CONDITIONS) * len(x), "capas (val)", exp.verbose)
        for cell in todo:
            la, lb = cell
            ka = exp.keys("donor", la, y)
            row = {"layer_a": la, "layer_b": lb, "refit": refit.get(cell, float("nan")), "n": len(x), "tag": tag}
            for cond in VAL_CONDITIONS:
                out = self._generate(lm_b, x, lb, self.map_for(cond, cell).apply(ka))
                row[cond] = float(np.mean([is_correct(t, a) for t, a in zip(out.text, ali_y)]))
                eta.update(len(x))
            row["rotation_agreement"] = rotation_agreement(self.map_for("refit", cell).R, self.ref_map.R)
            row["key_cosine_donor"] = self.key_cosine("donor", la)
            row["key_cosine_recipient"] = self.key_cosine("recipient", lb)
            if cell != self.ref:
                exp._maps.pop((la, lb, "procrustes", self.fit_on, None), None)  # keep memory flat
            rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)
        exp._timed("layers_val", t0)
        return pd.DataFrame(rows).sort_values(["layer_a", "layer_b"]).reset_index(drop=True)

    def run_selfswap(self, lm_b: LM) -> pd.DataFrame:
        """The recipient's own key of Y at every grid layer (no map): the ceiling
        of each write layer, measured on the validation swaps."""
        exp, t0 = self.exp, time.time()
        path = exp.out_dir / "selfswap_val.csv"
        x, y, tag = self._swaps("val")
        ali_y = self._aliases(y)
        rows = self._resume(path, tag)
        todo = [lb for lb in self.lb_grid if lb not in {r["layer_b"] for r in rows}]
        eta = Eta(len(todo) * len(x), "self-swap por capa (val)", exp.verbose)
        for lb in todo:
            out = self._generate(lm_b, x, lb, exp.keys("recipient", lb, y))
            rows.append({
                "layer_b": lb, "self_swap": float(np.mean([is_correct(t, a) for t, a in zip(out.text, ali_y)])),
                "n": len(x), "tag": tag,
            })
            pd.DataFrame(rows).to_csv(path, index=False)
            eta.update(len(x))
        exp._timed("layers_selfswap", t0)
        return pd.DataFrame(rows).sort_values("layer_b").reset_index(drop=True)

    # ------------------------------------------------------------------ test

    def test_cells(self) -> list[Cell]:
        return sorted(set(useful_cells(self.sweep, self.useful_frac)) | {self.ref})

    def run_test(self, lm_b: LM) -> pd.DataFrame:
        """The useful cells on the test swaps: refit, frozen rotation and the control."""
        exp, t0 = self.exp, time.time()
        path = exp.out_dir / "layers_per_question.csv"
        x, y, tag = self._swaps("test")
        ali_x, ali_y = self._aliases(x), self._aliases(y)
        ids = exp.facts["fact_id"].to_numpy()
        seeds = [exp.cfg.seed + i for i in range(max(1, exp.cfg.n_control_seeds))]
        runs = [("refit", exp.cfg.seed), ("frozen_rotation", exp.cfg.seed)] + [("random_rotation", s) for s in seeds]
        done = pd.read_csv(path, dtype={"tag": str}) if path.exists() else None
        done = done[done["tag"] == tag] if done is not None else None
        seen = set(zip(done["layer_a"], done["layer_b"])) if done is not None else set()
        cells = self.test_cells()
        todo = [c for c in cells if c not in seen]
        exp.log(
            f"[capas, test] {len(cells)} celdas útiles (transferencia en val >= {100 * self.useful_frac:.0f}% de la "
            f"mejor), {len(todo)} por correr; {len(x)} swaps x {len(runs)} corridas por celda"
        )
        eta = Eta(len(todo) * len(runs) * len(x), "capas (test)", exp.verbose)
        for cell in todo:
            la, lb = cell
            ka = exp.keys("donor", la, y)
            frames = []
            for cond, sd in runs:
                out = self._generate(lm_b, x, lb, self.map_for(cond, cell, sd).apply(ka))
                frames.append(pd.DataFrame({
                    "fact_id": ids[x], "partner_id": ids[y], "layer_a": la, "layer_b": lb, "condition": cond,
                    "seed": sd, "success": [is_correct(t, a) for t, a in zip(out.text, ali_y)],
                    "kept_original": [is_correct(t, a) for t, a in zip(out.text, ali_x)], "tag": tag,
                }))
                eta.update(len(x))
            if cell != self.ref:
                exp._maps.pop((la, lb, "procrustes", self.fit_on, None), None)
            done = pd.concat([d for d in (done, *frames) if d is not None], ignore_index=True)
            done.to_csv(path, index=False)
        exp._timed("layers_test", t0)
        return done if done is not None else pd.DataFrame()

    # --------------------------------------------------------------- metrics

    def metrics(self, val: pd.DataFrame, selfswap: pd.DataFrame, per_question: pd.DataFrame) -> dict:
        exp = self.exp
        subject = dict(zip(exp.facts["fact_id"], exp.facts["subject"]))
        wide = wide_table(per_question)
        wide["subject"] = wide["fact_id"].map(subject)
        cells = self.test_cells()
        others = [c for c in cells if c != self.ref]
        val_by_cell = {(int(r.layer_a), int(r.layer_b)): r for r in val.itertuples()}
        per_cell = []
        for cell in cells:
            t = wide[(wide["layer_a"] == cell[0]) & (wide["layer_b"] == cell[1])]
            subj = t["subject"].to_numpy()
            v = val_by_cell[cell]
            da, db = grid_distance(cell, self.ref, self.la_grid, self.lb_grid)
            per_cell.append({
                "layer_a": cell[0], "layer_b": cell[1], "steps_a": da, "steps_b": db,
                "is_reference": cell == self.ref,
                "refit": bootstrap_ci(t["refit"].to_numpy(), subj, seed=exp.cfg.seed),
                "frozen_rotation": bootstrap_ci(t["frozen_rotation"].to_numpy(), subj, seed=exp.cfg.seed),
                "random_rotation": float(t["random_rotation"].mean()),
                "retention": retention(wide, [cell], exp.cfg.seed),
                "frozen_minus_random": bootstrap_ci(
                    (t["frozen_rotation"] - t["random_rotation"]).to_numpy(), subj, seed=exp.cfg.seed
                ),
                "val_refit": float(v.refit), "val_frozen_rotation": float(v.frozen_rotation),
                "val_frozen_all": float(v.frozen_all), "rotation_agreement": float(v.rotation_agreement),
                "key_cosine_donor": float(v.key_cosine_donor), "key_cosine_recipient": float(v.key_cosine_recipient),
            })
        near = [c for c in neighbor_cells(self.ref, self.la_grid, self.lb_grid) if c in others]
        groups = {
            "neighbors": near,
            "useful": others,
            "donor_axis": [c for c in others if c[1] == self.ref[1]],
            "recipient_axis": [c for c in others if c[0] == self.ref[0]],
        }
        # The reference cell is run twice with what must be the same map: the gap
        # between both runs is the noise of the procedure itself.
        ref_rows = wide[(wide["layer_a"] == self.ref[0]) & (wide["layer_b"] == self.ref[1])]
        same = float((ref_rows["refit"] == ref_rows["frozen_rotation"]).mean()) if len(ref_rows) else float("nan")
        return {
            "pair": exp.cfg.pair, "donor": exp.donor_id, "recipient": exp.recipient_id,
            "reference": list(self.ref), "la_grid": self.la_grid, "lb_grid": self.lb_grid,
            "useful_frac": self.useful_frac, "n_cells_grid": len(self.la_grid) * len(self.lb_grid),
            "n_cells_test": len(cells), "n_swaps_test": int(len(ref_rows)), "n_swaps_val": int(val["n"].iloc[0]),
            "n_control_seeds": int(per_question.loc[per_question["condition"] == "random_rotation", "seed"].nunique()),
            "n_fit": int(self.ref_map.n_fit),
            "pooled": {k: {"cells": [list(c) for c in v], **retention(wide, v, exp.cfg.seed)} for k, v in groups.items()},
            "reference_repeat_agreement": same,
            "per_cell": per_cell,
            "val": val.drop(columns=["tag"]).to_dict("records"),
            "selfswap_val": selfswap.drop(columns=["tag"]).to_dict("records"),
        }


# ------------------------------------------------------------------- reporting

GROUP_LABELS = {
    "neighbors": "celdas vecinas (un paso de rejilla en un eje)",
    "useful": "todas las celdas útiles",
    "donor_axis": "solo cambia la capa del donante",
    "recipient_axis": "solo cambia la capa del receptor",
}


def layers_summary(m: dict) -> str:
    la0, lb0 = m["reference"]
    L = [
        f"=== Capas {m['pair']}: {m['donor']} -> {m['recipient']} ===",
        f"giro de referencia ajustado en (l_A, l_B) = ({la0}, {lb0}) con {m['n_fit']} hechos",
        f"celdas: {m['n_cells_grid']} en la rejilla, {m['n_cells_test']} útiles en test "
        f"(transferencia en val >= {100 * m['useful_frac']:.0f}% de la mejor) | swaps: {m['n_swaps_val']} en val, "
        f"{m['n_swaps_test']} en test",
        "-- Retención del giro congelado en test: aciertos con el giro de referencia / aciertos reajustando el mapa --",
    ]
    for k, label in GROUP_LABELS.items():
        g = m["pooled"][k]
        if not g["n_cells"]:
            L.append(f"  {label}: sin celdas")
            continue
        L.append(
            f"  {label}: {pct(g)} | {g['n_cells']} celdas | congelado {100 * g['frozen']:.1f}%, "
            f"reajustado {100 * g['refit']:.1f}%"
        )
    L.append("-- Por celda (test): capas, pasos desde la referencia, reajustado, congelado, control, retención --")
    for c in m["per_cell"]:
        mark = "  <- referencia" if c["is_reference"] else ""
        L.append(
            f"  ({c['layer_a']:>2}, {c['layer_b']:>2}) pasos ({c['steps_a']:+d}, {c['steps_b']:+d}) | "
            f"{100 * c['refit']['estimate']:5.1f}% | {100 * c['frozen_rotation']['estimate']:5.1f}% | "
            f"{100 * c['random_rotation']:4.1f}% | {pct(c['retention'])}{mark}"
        )
    worst = min(m["per_cell"], key=lambda c: c["frozen_minus_random"]["ci_low"])
    L.append(
        f"menor ventaja del giro congelado sobre la rotación aleatoria ({m['n_control_seeds']} semillas): "
        f"celda ({worst['layer_a']}, {worst['layer_b']}), {100 * worst['frozen_minus_random']['estimate']:+.1f} puntos "
        f"[{100 * worst['frozen_minus_random']['ci_low']:+.1f}, {100 * worst['frozen_minus_random']['ci_high']:+.1f}]"
    )
    L.append(
        f"repetición en la celda de referencia (mismo mapa, dos corridas): "
        f"{100 * m['reference_repeat_agreement']:.1f}% de swaps con el mismo resultado"
    )
    ss = ", ".join(f"{r['layer_b']}: {100 * r['self_swap']:.0f}%" for r in m["selfswap_val"])
    L.append(f"self-swap del receptor por capa (val): {ss}")
    return "\n".join(L)


def layers_figure(m: dict, path: Path) -> Path:
    """The figure of one pair, drawn from its saved metrics (no model needed)."""
    from . import plots

    cells = pd.DataFrame([
        {"layer_a": c["layer_a"], "layer_b": c["layer_b"], "refit": c["refit"]["estimate"],
         "frozen_rotation": c["frozen_rotation"]["estimate"], "retention": c["retention"]["estimate"]}
        for c in m["per_cell"]
    ])
    return plots.plot_layers(
        cells, tuple(m["reference"]), m["la_grid"], m["lb_grid"], m["depth_donor"], m["depth_recipient"], path,
        "Transferencia en test: mapa reajustado en cada celda, giro congelado y retención",
        f"{m['pair']}: {m['donor'].split('/')[-1]} -> {m['recipient'].split('/')[-1]} · giro ajustado en "
        f"(l_A, l_B) = {tuple(m['reference'])} · {m['n_swaps_test']} swaps por celda",
    )


def run_layers(cfg: RunConfig, useful_frac: float = 0.5, verbose: bool = True) -> dict:
    """Standard stages for one pair, then the layer study. One model in memory at a time."""
    if cfg.results_subdir is None:
        cfg.results_subdir = f"capas/{cfg.hito}/{cfg.pair}"
    cfg.rescue = False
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
    sweep = exp.sweep(lm)
    _, transfer = exp.transfer(lm)
    study = LayerStudy(exp, sweep, useful_frac)
    val = study.run_val(lm)
    selfswap = study.run_selfswap(lm)
    per_question = study.run_test(lm)
    unload(lm)
    exp.figures(sweep, transfer)
    base = exp.save_metrics({cfg.fit_on: {"sweep": sweep, "transfer": transfer, "rescue": None}})
    config = json.loads((exp.out_dir / "config.json").read_text())
    (exp.out_dir / "summary.txt").write_text(summary_text(base, config) + "\n")
    m = study.metrics(val, selfswap, per_question)
    m["transfer_at_reference"] = transfer["rotation"]
    a, b = exp.model_info["donor"], exp.model_info["recipient"]
    m["depth_donor"], m["depth_recipient"] = a["n_layers"], b["n_layers"]
    write_json(exp.out_dir / "layers_metrics.json", m)
    layers_figure(m, exp.out_dir / "fig_layers.png")
    text = layers_summary(m)
    (exp.out_dir / "layers_summary.txt").write_text(text + "\n")
    exp.save_config()
    if verbose:
        print()
        print(text)
    return m
