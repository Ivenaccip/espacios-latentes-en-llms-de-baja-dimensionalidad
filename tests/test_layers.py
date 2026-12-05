"""Layer study (HANDOFF_CAPAS.md): the pure parts on synthetic keys, and one
end-to-end run on a real small model paired with itself."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import TINY_MODEL
from latkeys.layers import (
    centered_cosine,
    frozen_map,
    grid_distance,
    layer_moments,
    layers_figure,
    layers_summary,
    neighbor_cells,
    retention,
    rotation_agreement,
    run_layers,
    useful_cells,
    wide_table,
)
from latkeys.mapping import fit_procrustes, random_rotation
from latkeys.pipeline import RunConfig


def _two_models(n=400, d_a=16, d_b=24, layers=3, shared_basis=True, seed=0):
    """Keys of two toy models at several layers.

    Within each model a layer rescales and shifts the keys. With `shared_basis`
    the rotation between the models is the same at every layer; otherwise each
    layer of B has its own.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, d_a)) * rng.uniform(0.5, 2.0, size=d_a)
    R = random_rotation(d_b, d_a, seed=seed + 1)
    za, zb = [], []
    for l in range(layers):
        a = (1.0 + 0.7 * l) * base + rng.normal(size=d_a)
        Rl = R if shared_basis else random_rotation(d_b, d_a, seed=seed + 10 + l)
        za.append(a)
        zb.append((2.0 + l) * (a - a.mean(0)) @ Rl.T + rng.normal(size=d_b) * 3)
    return za, zb


def _frozen_error(za, zb, ref=0, cell=2):
    m = fit_procrustes(za[ref], zb[ref])
    (mu_a, norm_a), (mu_b, norm_b) = layer_moments(za[cell]), layer_moments(zb[cell])
    out = frozen_map(m, mu_a, mu_b, norm_b / norm_a).apply(za[cell])
    return np.linalg.norm(out - zb[cell]) / np.linalg.norm(zb[cell] - zb[cell].mean(0))


def test_frozen_rotation_is_exact_when_layers_share_a_basis():
    za, zb = _two_models(shared_basis=True)
    assert _frozen_error(za, zb) < 1e-5


def test_frozen_rotation_fails_when_each_layer_has_its_own_rotation():
    za, zb = _two_models(shared_basis=False)
    assert _frozen_error(za, zb) > 0.5


def test_frozen_map_at_the_reference_is_the_fitted_map():
    za, zb = _two_models()
    m = fit_procrustes(za[1], zb[1])
    (mu_a, norm_a), (mu_b, norm_b) = layer_moments(za[1]), layer_moments(zb[1])
    f = frozen_map(m, mu_a, mu_b, norm_b / norm_a)
    np.testing.assert_array_equal(f.apply(za[1]), m.apply(za[1]))
    assert f.kind == "frozen_rotation" and f.rank == m.rank


def test_rotation_agreement():
    za, zb = _two_models(shared_basis=True)
    r0, r2 = fit_procrustes(za[0], zb[0]).R, fit_procrustes(za[2], zb[2]).R
    assert rotation_agreement(r0, r2) == pytest.approx(1.0, abs=1e-8)
    za, zb = _two_models(shared_basis=False, d_a=64, d_b=64)
    r0, r2 = fit_procrustes(za[0], zb[0]).R, fit_procrustes(za[2], zb[2]).R
    assert abs(rotation_agreement(r0, r2)) < 0.2


def test_centered_cosine():
    rng = np.random.default_rng(0)
    k = rng.normal(size=(200, 32))
    assert centered_cosine(k, 3.0 * k + 5.0) == pytest.approx(1.0)
    assert abs(centered_cosine(k, rng.normal(size=(200, 32)))) < 0.05


def test_cells_of_the_grid():
    sweep = pd.DataFrame({
        "layer_a": [3, 3, 5, 5, 7, 7], "layer_b": [4, 6, 4, 6, 4, 6],
        "transfer_acc": [0.10, 0.19, 0.40, 0.21, 0.20, 0.05],
    })
    assert useful_cells(sweep, 0.5) == [(5, 4), (5, 6), (7, 4)]
    assert useful_cells(sweep, 1.0) == [(5, 4)]
    # A cell exactly on the threshold stays in after a round trip through a CSV file,
    # which can move the last digit of a rate (13/115 against half of 26/115).
    tie = pd.DataFrame({"layer_a": [1, 2], "layer_b": [1, 1],
                        "transfer_acc": [0.1130434782608695, 0.2260869565217391]})
    assert useful_cells(tie, 0.5) == [(1, 1), (2, 1)]
    la, lb = [3, 5, 7], [4, 6]
    assert grid_distance((7, 6), (5, 4), la, lb) == (1, 1)
    assert grid_distance((3, 4), (5, 4), la, lb) == (-1, 0)
    assert sorted(neighbor_cells((5, 4), la, lb)) == [(3, 4), (5, 6), (7, 4)]


def test_wide_table_and_retention():
    rows = []
    # 4 swaps of 2 subjects in two cells. Cell (1, 1): frozen keeps 1 of 2 refit hits.
    for cell, refit, frozen in [((1, 1), [1, 1, 0, 0], [1, 0, 0, 0]), ((1, 2), [1, 0, 1, 0], [1, 0, 1, 0])]:
        for i in range(4):
            base = {"fact_id": f"f{i}", "partner_id": f"p{i}", "layer_a": cell[0], "layer_b": cell[1]}
            rows.append({**base, "condition": "refit", "seed": 0, "success": bool(refit[i])})
            rows.append({**base, "condition": "frozen_rotation", "seed": 0, "success": bool(frozen[i])})
            for seed in (0, 1):
                rows.append({**base, "condition": "random_rotation", "seed": seed, "success": seed == 1 and i == 0})
    wide = wide_table(pd.DataFrame(rows))
    assert len(wide) == 8
    assert wide.loc[(wide["layer_b"] == 1) & (wide["fact_id"] == "f0"), "random_rotation"].item() == 0.5
    wide["subject"] = wide["fact_id"].map({"f0": "s0", "f1": "s0", "f2": "s1", "f3": "s1"})
    one = retention(wide, [(1, 1)])
    assert one["estimate"] == pytest.approx(0.5) and one["n_cells"] == 1
    both = retention(wide, [(1, 1), (1, 2)])
    assert both["estimate"] == pytest.approx(3 / 4) and both["n_cells"] == 2
    assert both["frozen"] == pytest.approx(3 / 8) and both["refit"] == pytest.approx(4 / 8)
    assert retention(wide, [])["n_cells"] == 0


def test_figure_from_saved_metrics(tmp_path):
    cell = lambda a, b, refit, frozen: {
        "layer_a": a, "layer_b": b, "refit": {"estimate": refit}, "frozen_rotation": {"estimate": frozen},
        "retention": {"estimate": frozen / refit},
    }
    m = {"pair": "P0", "donor": "org/a", "recipient": "org/b", "reference": [5, 4], "la_grid": [3, 5, 7],
         "lb_grid": [4, 6], "depth_donor": 24, "depth_recipient": 28, "n_swaps_test": 10,
         # (3, 6) and (7, 6) were not useful cells: they stay blank.
         "per_cell": [cell(5, 4, 0.4, 0.4), cell(5, 6, 0.3, 0.2), cell(3, 4, 0.2, 0.22), cell(7, 4, 0.4, 0.1)]}
    assert layers_figure(m, tmp_path / "fig.png").stat().st_size > 10_000


@pytest.mark.hub
@pytest.mark.slow
def test_end_to_end_on_a_model_paired_with_itself(tmp_path, tiny_lm):
    del tiny_lm  # only to skip when the model is not available
    cfg = RunConfig(
        pair="P0", donor=TINY_MODEL, recipient=TINY_MODEL, dtype="fp32", device="cpu",
        relations=["capital", "country", "sport"], max_facts=700, batch_size=32,
        grid_lo=0.2, grid_hi=0.4, grid_step=3, n_control_seeds=2,
        cache_dir=str(tmp_path / "cache"), results_root=str(tmp_path / "results"),
    )
    m = run_layers(cfg, useful_frac=0.5, verbose=False)
    out = tmp_path / "results" / "capas" / "h1" / "P0"
    for name in ("layers_metrics.json", "layers_summary.txt", "layers_val.csv", "selfswap_val.csv",
                 "layers_per_question.csv", "fig_layers.png", "sweep.csv", "metrics.json", "summary.txt"):
        assert (out / name).stat().st_size > 0, name
    saved = json.loads((out / "layers_metrics.json").read_text())
    assert saved["reference"] == m["reference"] and "Capas P0" in layers_summary(saved)

    val = pd.read_csv(out / "layers_val.csv")
    assert len(val) == m["n_cells_grid"] == len(m["la_grid"]) * len(m["lb_grid"])
    ref = val[(val["layer_a"] == m["reference"][0]) & (val["layer_b"] == m["reference"][1])].iloc[0]
    # At the reference cell every condition is the same map, so they must agree exactly.
    assert ref["frozen_rotation"] == ref["frozen_all"] == ref["refit"]
    assert ref["rotation_agreement"] == pytest.approx(1.0)
    assert ref["key_cosine_donor"] == pytest.approx(1.0) and ref["key_cosine_recipient"] == pytest.approx(1.0)

    pq = pd.read_csv(out / "layers_per_question.csv")
    assert pq.groupby("condition")["seed"].nunique().to_dict() == {
        "refit": 1, "frozen_rotation": 1, "random_rotation": 2,
    }
    assert len(pq) == m["n_cells_test"] * m["n_swaps_test"] * 4
    assert m["reference_repeat_agreement"] == 1.0
    # The refit at the reference is the standard transfer measurement.
    std = pd.read_csv(out / "transfer_per_question.csv")
    std = std[std["condition"] == "rotation"].set_index(["fact_id", "partner_id"])["success"]
    mine = pq[(pq["condition"] == "refit") & (pq["layer_a"] == m["reference"][0])
              & (pq["layer_b"] == m["reference"][1])].set_index(["fact_id", "partner_id"])["success"]
    assert (std.sort_index() == mine.sort_index()).all()
    ref_cell = next(c for c in m["per_cell"] if c["is_reference"])
    assert ref_cell["retention"]["estimate"] == pytest.approx(1.0)
    assert ref_cell["frozen_rotation"]["estimate"] > ref_cell["random_rotation"] + 0.2

    # Resuming reuses every stage: nothing is generated again.
    before = {p.name: p.stat().st_mtime_ns for p in out.glob("layers_*.csv")}
    again = run_layers(cfg, useful_frac=0.5, verbose=False)
    assert again["pooled"] == m["pooled"]
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("layers_*.csv")} == before
