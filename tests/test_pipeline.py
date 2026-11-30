"""End-to-end run of every stage on a real small model (slow: a few minutes on CPU).

The pair is the model with itself. Then the right map between layer l and
layer l is the identity, so with enough fit facts the rotated key must transfer
about as well as the recipient's own key (self-swap), and far better than the
controls. It is the strongest whole-pipeline check that needs no GPU.
"""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import TINY_MODEL
from latkeys.pipeline import Experiment, RunConfig, run_all, summary_text
from latkeys.scoring import is_correct

pytestmark = [pytest.mark.hub, pytest.mark.slow]

PER_QUESTION_COLUMNS = [
    "fact_id", "pair", "condition", "relation", "subject", "popularity", "base_correct", "donor_correct",
    "gate_score", "fired", "patched_correct", "accepted", "final_correct", "n_pre", "n_post", "layer_a", "layer_b",
]


@pytest.fixture(scope="module")
def run(tmp_path_factory, tiny_lm):
    del tiny_lm  # only to skip when the model is not available
    tmp = tmp_path_factory.mktemp("pipeline")
    cfg = RunConfig(
        pair="P0", donor=TINY_MODEL, recipient=TINY_MODEL, dtype="fp32", device="cpu",
        relations=["capital", "country", "sport"], max_facts=700, batch_size=32,
        grid_lo=0.2, grid_hi=0.4, grid_step=3, fit_on="both", extra_fit_on=("all",), n_control_seeds=2,
        cache_dir=str(tmp / "cache"), results_root=str(tmp / "results"),
    )
    metrics = run_all(cfg, verbose=False)
    return cfg, metrics, tmp / "results" / "h1" / "P0"


def test_outputs_exist(run):
    _, _, out = run
    for name in ("config.json", "metrics.json", "per_question.csv", "transfer_per_question.csv", "sweep.csv",
                 "split_report.csv", "labels_donor.parquet", "labels_recipient.parquet",
                 "fig_sweep.png", "fig_transfer.png", "fig_rescue.png",
                 "per_question_fit-all.csv", "sweep_fit-all.csv", "fig_rescue_fit-all.png"):
        assert (out / name).stat().st_size > 0, name
    config = json.loads((out / "config.json").read_text())
    assert config["models"]["donor"]["n_layers"] == 24 and config["best_layers"]
    assert "Resumen P0" in summary_text(json.loads((out / "metrics.json").read_text()), config)


def test_transfer_protocol(run):
    _, metrics, out = run
    df = pd.read_csv(out / "transfer_per_question.csv")
    assert df.groupby("condition")["seed"].nunique().to_dict() == {
        "rotation": 1, "self_swap": 1, "random_rotation": 2, "shuffled_rotation": 2,
    }
    avoided = pd.read_csv(out / "avoided_answers.csv")
    assert set(avoided["relation"]) == {"capital", "country", "sport"}
    top = avoided[avoided["most_frequent_in_dataset"]].set_index("relation")["answer"]
    assert top["sport"] == "association football" and len(top) == 3
    assert (avoided["most_frequent_in_dataset"] | (avoided["recipient_share_in_fit"] >= 0.05)).all()
    barred = metrics["transfer"]["avoided_answers"]
    assert {r: sorted(g) for r, g in avoided.groupby("relation")["answer"]} == barred
    facts = Experiment(run[0], verbose=False).facts.set_index("fact_id")
    y = facts.loc[df["partner_id"]]
    assert not any(a in barred[r] for a, r in zip(y["answer"], y["relation"]))
    # nor an alias in common with a barred answer ("football" is American football too)
    assert not any(is_correct(b, list(al)) for al, r in zip(y["aliases"], y["relation"]) for b in barred[r])
    sweep = pd.read_csv(out / "sweep.csv")
    assert sweep["n"].iloc[0] > metrics["transfer"]["n_swaps"] / 4  # 3 partners per validation fact


def test_per_question_schema(run):
    _, _, out = run
    df = pd.read_csv(out / "per_question.csv")
    assert list(df.columns[: len(PER_QUESTION_COLUMNS)]) == PER_QUESTION_COLUMNS
    assert set(df["condition"]) == {"donor_key", "random_rotation", "shuffled_rotation", "noise", "no_patch"}
    # with no intervention and full precision, the repeated run is the base run
    again = df[df["condition"] == "no_patch"]
    assert (again["patched_correct"] == again["base_correct"]).all()
    assert df.groupby("condition")["fact_id"].nunique().nunique() == 1
    oracle = df[df["gate"] == "oracle"]
    assert (oracle["fired"] == ~oracle["base_correct"]).all()
    assert (oracle["final_correct"] >= oracle["base_correct"]).all()  # the oracle never damages


def test_identity_pair_transfers_and_controls_do_not(run):
    _, metrics, _ = run
    both, full = metrics["variants"]["both"], metrics["variants"]["all"]
    assert full["n_fit_map"] > 2 * both["n_fit_map"]
    tr = full["transfer"]
    rot, own = tr["rotation"]["estimate"], tr["self_swap"]["estimate"]
    assert own > 0.2
    assert rot > 0.6 * own
    # Y never has the relation's default answer, so the controls have no base rate to hit
    assert tr["random_rotation"]["estimate"] < 0.03 and tr["shuffled_rotation"]["estimate"] < 0.03
    assert len(tr["random_rotation"]["per_seed"]) == 2 and "per_seed" not in tr["rotation"]
    # more fit facts, better map
    assert rot > both["transfer"]["rotation"]["estimate"]
    for v in (both, full):
        assert v["rescue"]["identity_patch_agreement"] == 1.0
        assert v["rescue"]["rebatch_agreement"] > 0.95
    # the main fit set is mirrored at the top level
    assert metrics["transfer"] == both["transfer"] and metrics["fit_on"] == "both"


def test_resume_uses_the_cache(run):
    cfg, metrics, _ = run
    exp = Experiment(cfg, verbose=False)
    assert exp.cache_root.exists()
    again = run_all(cfg, verbose=False)
    assert again["transfer"]["rotation"]["estimate"] == metrics["transfer"]["rotation"]["estimate"]
    assert np.isclose(again["acc_recipient"], metrics["acc_recipient"])
