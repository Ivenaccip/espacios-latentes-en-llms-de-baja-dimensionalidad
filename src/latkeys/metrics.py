"""Metrics and statistics (HANDOFF §6).

All functions take boolean arrays aligned by question: the same questions with
and without the intervention.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, rankdata


def _b(x) -> np.ndarray:
    return np.asarray(x, dtype=bool)


def rescue_damage(base_correct, final_correct) -> dict:
    """Rescue rate, damage rate, net gain and accuracies."""
    base, final = _b(base_correct), _b(final_correct)
    n = len(base)
    n_miss, n_hit = int((~base).sum()), int(base.sum())
    rescued = int((~base & final).sum())
    damaged = int((base & ~final).sum())
    return {
        "n": n,
        "n_base_miss": n_miss,
        "n_base_hit": n_hit,
        "rescued": rescued,
        "damaged": damaged,
        "net_gain": rescued - damaged,
        "rescue_rate": rescued / n_miss if n_miss else float("nan"),
        "damage_rate": damaged / n_hit if n_hit else float("nan"),
        "acc_base": n_hit / n if n else float("nan"),
        "acc_sys": float(final.mean()) if n else float("nan"),
        "delta_acc_pp": 100 * (float(final.mean()) - n_hit / n) if n else float("nan"),
    }


def mcnemar(base_correct, final_correct) -> dict:
    """Exact McNemar test on paired outcomes (two-sided binomial on discordants)."""
    base, final = _b(base_correct), _b(final_correct)
    b = int((~base & final).sum())  # miss -> hit
    c = int((base & ~final).sum())  # hit -> miss
    p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    return {"miss_to_hit": b, "hit_to_miss": c, "p_value": p}


def bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    weights: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap CI resampling whole clusters (subjects).

    The statistic is the ratio sum(values) / sum(weights).

    With weights=None it is the mean of `values`. Rows with weight 0 do not
    count, which makes it usable for rates over a subset (e.g. rescue rate:
    values = rescued, weights = base miss).
    """
    values = np.asarray(values, dtype=float)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, dtype=float)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    k = inv.max() + 1
    num = np.bincount(inv, weights=values, minlength=k)
    den = np.bincount(inv, weights=weights, minlength=k)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, k, size=(n_boot, k))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = num[pick].sum(1) / den[pick].sum(1)
        est = num.sum() / den.sum()
    boots = boots[np.isfinite(boots)]
    lo, hi = (np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if len(boots) else (np.nan, np.nan))
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi), "n_boot": int(len(boots))}


def auroc(scores, positives) -> float:
    """Area under the ROC curve; `positives` marks the class the score predicts."""
    scores = np.asarray(scores, dtype=float)
    pos = _b(positives)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def precision_recall(fired, positives) -> dict:
    fired, pos = _b(fired), _b(positives)
    tp = int((fired & pos).sum())
    return {
        "fire_rate": float(fired.mean()) if len(fired) else float("nan"),
        "precision": tp / int(fired.sum()) if fired.any() else float("nan"),
        "recall": tp / int(pos.sum()) if pos.any() else float("nan"),
    }
