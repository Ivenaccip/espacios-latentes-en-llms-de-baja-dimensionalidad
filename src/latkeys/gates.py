"""Detectors that decide when to intervene (HANDOFF §5).

Every detector produces a score where higher means "more likely to fail", and
fires when the score is at or above a threshold chosen on `val`.

    G0      always fires
    G1      entropy, or -(p1 - p2), of the recipient's first answer token
    G2      linear probe on the recipient's key at l_b
    oracle  fires exactly on the real failures (ceiling)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def g1_score(entropy=None, p1=None, p2=None, kind: str = "entropy") -> np.ndarray:
    if kind == "entropy":
        return np.asarray(entropy, dtype=float)
    if kind == "margin":
        return -(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float))
    raise ValueError(kind)


@dataclass
class G2Probe:
    """Logistic regression on standardized keys; predicts recipient failure."""

    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float

    def score(self, keys: np.ndarray) -> np.ndarray:
        x = (np.asarray(keys, dtype=np.float32) - self.mean) / self.std
        return x @ self.coef + self.intercept  # logit of P(fail)


def fit_g2_probe(keys: np.ndarray, base_correct, C: float = 0.01, max_iter: int = 2000) -> G2Probe:
    """Train on `fit` + `val` keys only. Strong L2 by default: d >> n is common."""
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(keys, dtype=np.float32)
    mean, std = x.mean(0), x.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced")
    clf.fit((x - mean) / std, ~np.asarray(base_correct, dtype=bool))
    return G2Probe(mean, std, clf.coef_[0].astype(np.float32), float(clf.intercept_[0]))


def apply_gate(fired, base_correct, patched_correct, p1_base=None, p1_patched=None, acceptance: bool = False):
    """Final outcome per question.

    With the acceptance rule, the patched answer is kept only if its first-token
    probability is higher than that of the original answer.
    Returns (accepted, final_correct).
    """
    fired = np.asarray(fired, dtype=bool)
    accepted = fired.copy()
    if acceptance:
        accepted &= np.asarray(p1_patched, dtype=float) > np.asarray(p1_base, dtype=float)
    final = np.where(accepted, np.asarray(patched_correct, dtype=bool), np.asarray(base_correct, dtype=bool))
    return accepted, final


def gate_curve(score, base_correct, patched_correct, p1_base=None, p1_patched=None, acceptance=False):
    """Net gain and fire rate at every threshold (fire when score >= threshold).

    Returns a dict of arrays sorted from "fire on nothing" to "fire on everything".
    """
    score = np.asarray(score, dtype=float)
    base = np.asarray(base_correct, dtype=bool)
    patched = np.asarray(patched_correct, dtype=bool)
    ok = np.ones(len(score), dtype=bool)
    if acceptance:
        ok = np.asarray(p1_patched, dtype=float) > np.asarray(p1_base, dtype=float)
    gain = ((~base & patched).astype(int) - (base & ~patched).astype(int)) * ok
    order = np.argsort(-score, kind="stable")
    thresholds = np.concatenate([[np.inf], score[order]])
    net = np.concatenate([[0], np.cumsum(gain[order])])
    fired = np.arange(len(score) + 1)
    # Keep the last point of each run of tied scores: a threshold fires on all ties.
    last = np.concatenate([thresholds[1:] != thresholds[:-1], [True]])
    return {
        "threshold": thresholds[last],
        "n_fired": fired[last],
        "fire_rate": fired[last] / max(len(score), 1),
        "net_gain": net[last],
    }


def choose_threshold(score, base_correct, patched_correct, **kwargs) -> float:
    """Threshold that maximizes net gain on `val` (ties: fire less)."""
    curve = gate_curve(score, base_correct, patched_correct, **kwargs)
    return float(curve["threshold"][int(np.argmax(curve["net_gain"]))])
