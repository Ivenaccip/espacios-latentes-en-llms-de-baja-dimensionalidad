import numpy as np
import pytest

from latkeys.cost import CostModel
from latkeys.gates import apply_gate, choose_threshold, fit_g2_probe, g1_score, gate_curve
from latkeys.metrics import auroc, bootstrap_ci, mcnemar, precision_recall, rescue_damage


def test_rescue_damage():
    base = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    final = np.array([1, 1, 0, 1, 1, 0, 0, 0], bool)
    m = rescue_damage(base, final)
    assert (m["rescued"], m["damaged"], m["net_gain"]) == (2, 1, 1)
    assert m["rescue_rate"] == pytest.approx(2 / 5) and m["damage_rate"] == pytest.approx(1 / 3)
    assert m["delta_acc_pp"] == pytest.approx(12.5)


def test_mcnemar_exact():
    base = np.array([0] * 10 + [1] * 10, bool)
    final = np.array([1] * 9 + [0] + [1] * 9 + [0], bool)
    m = mcnemar(base, final)
    assert (m["miss_to_hit"], m["hit_to_miss"]) == (9, 1)
    assert m["p_value"] == pytest.approx(2 * (1 + 10) / 2**10)  # two-sided binomial
    assert mcnemar(base, base)["p_value"] == 1.0


def test_bootstrap_resamples_clusters():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(200), 5)
    effect = np.repeat(rng.random(200) < 0.3, 5).astype(float)  # perfectly correlated within cluster
    ci = bootstrap_ci(effect, clusters, n_boot=2000, seed=0)
    naive_se = np.sqrt(0.3 * 0.7 / 1000)
    assert ci["ci_low"] < ci["estimate"] < ci["ci_high"]
    assert (ci["ci_high"] - ci["ci_low"]) / 3.92 > 1.8 * naive_se  # wider than the i.i.d. interval
    # ratio statistic: rate over a subset
    w = (np.arange(1000) % 2 == 0).astype(float)
    r = bootstrap_ci(effect * w, clusters, weights=w, seed=0)
    assert r["estimate"] == pytest.approx((effect * w).sum() / w.sum())


def test_auroc_and_precision_recall():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert np.isnan(auroc([1, 2], [1, 1]))
    pr = precision_recall([1, 1, 0, 0], [1, 0, 1, 0])
    assert pr == {"fire_rate": 0.5, "precision": 0.5, "recall": 0.5}


def test_cost_formulas_match_the_handoff():
    cm = CostModel(p_a=1.5e9, p_b=7.6e9, l_a=8, big_l_a=28, l_b=10, big_l_b=28)
    n_pre, n_post = np.array([6, 9]), np.array([1, 3])
    n = n_pre + n_post
    donor = n_pre * 1.5e9 * 8 / 28
    recompute = n_post * 7.6e9 * (1 - 10 / 28)
    assert cm.extra_cost("G0", n_pre, n_pre, n_post) == pytest.approx(donor.sum() / (n * 7.6e9).sum())
    fired = np.array([True, False])
    assert cm.extra_cost("G1", n_pre, n_pre, n_post, fired) == pytest.approx((donor + recompute)[0] / (n * 7.6e9).sum())
    assert cm.extra_cost("G2", n_pre, n_pre, n_post, fired) == pytest.approx(donor[0] / (n * 7.6e9).sum())
    assert cm.extra_cost("G2", n_pre, n_pre, n_post, ~fired | fired) == cm.extra_cost("G0", n_pre, n_pre, n_post)
    assert cm.extra_cost("G0", n_pre, n_pre, n_post) < 0.10  # a small donor is cheap


def test_gate_curve_and_threshold():
    #          score  base  patched
    rows = [(0.9, 0, 1), (0.8, 0, 1), (0.7, 1, 0), (0.6, 0, 0), (0.5, 0, 1), (0.2, 1, 0), (0.1, 1, 1)]
    score, base, patched = (np.array(c) for c in zip(*rows))
    curve = gate_curve(score, base, patched)
    assert curve["n_fired"].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert curve["net_gain"].tolist() == [0, 1, 2, 1, 1, 2, 1, 1]
    assert choose_threshold(score, base, patched) == 0.8  # ties: fire less
    fired = score >= 0.8
    accepted, final = apply_gate(fired, base, patched)
    assert final.sum() - base.sum() == 2 and accepted.sum() == 2


def test_gate_curve_handles_ties():
    score = np.array([1.0, 1.0, 1.0, 0.0])
    curve = gate_curve(score, [0, 0, 1, 1], [1, 1, 0, 1])
    assert curve["n_fired"].tolist() == [0, 3, 4]
    assert curve["net_gain"].tolist() == [0, 1, 1]


def test_acceptance_rule():
    base, patched = np.array([0, 0, 1], bool), np.array([1, 1, 0], bool)
    fired = np.array([1, 1, 1], bool)
    accepted, final = apply_gate(fired, base, patched, p1_base=[0.2, 0.9, 0.9], p1_patched=[0.6, 0.5, 0.3], acceptance=True)
    assert accepted.tolist() == [True, False, False]
    assert final.tolist() == [True, False, True]


def test_g1_scores_and_g2_probe():
    assert g1_score(entropy=[1.0, 2.0]).tolist() == [1.0, 2.0]
    assert g1_score(p1=[0.9, 0.4], p2=[0.05, 0.3], kind="margin").tolist() == pytest.approx([-0.85, -0.1])
    rng = np.random.default_rng(0)
    w = rng.normal(size=32)
    x = rng.normal(size=(600, 32)).astype(np.float32)
    fails = x @ w + 0.3 * rng.normal(size=600) > 0
    probe = fit_g2_probe(x[:400], ~fails[:400])
    assert auroc(probe.score(x[400:]), fails[400:]) > 0.9


def test_rescue_vs_controls_is_a_paired_difference_over_base_failures():
    from types import SimpleNamespace

    import pandas as pd

    from latkeys.pipeline import Experiment

    # 4 questions: q0 is a base hit (must not count), q1-q3 are base failures.
    base = [True, False, False, False]
    knows = [True, True, False, False]

    def frame(condition, seed, patched):
        return pd.DataFrame(
            {
                "fact_id": ["q0", "q1", "q2", "q3"], "subject": ["a", "b", "c", "d"], "condition": condition,
                "seed": seed, "base_correct": base, "donor_correct": knows, "patched_correct": patched,
            }
        )

    df = pd.concat(
        [
            frame("donor_key", 0, [True, True, True, False]),  # rescues q1, q2: 2/3
            frame("noise", 0, [True, False, True, False]),  # rescues q2
            frame("noise", 1, [False, False, False, False]),  # rescues nothing -> 0.5/3 on average
        ],
        ignore_index=True,
    )
    fake = SimpleNamespace(cfg=SimpleNamespace(seed=0))
    out = Experiment._rescue_vs_controls(fake, df)["noise"]
    assert np.isclose(out["all"]["estimate"], 2 / 3 - 0.5 / 3)
    assert np.isclose(out["donor_knows"]["estimate"], 1.0)  # q1: donor 1, control 0
    assert np.isclose(out["donor_does_not_know"]["estimate"], (1 - 0.5) / 2)  # q2 and q3
