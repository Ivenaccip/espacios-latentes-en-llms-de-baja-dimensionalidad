"""Analytic extra cost of the system, in FLOPs (HANDOFF §5).

Approximation: one token through a model with P parameters costs ~2*P FLOPs, and
running only the first l of L layers costs the fraction l/L of that.

Notation: n = prompt tokens, n_pre = tokens up to the subject (inclusive),
n_post = n - n_pre, P = parameters, L = layers, l_a / l_b = swap layers.

    donor cost      = n_pre  * P_A * (l_a / L_A)          (early exit at l_a)
    recompute cost  = n_post * P_B * (1 - l_b / L_B)      (above l_b, after the subject)
    base cost       = n * P_B

    G0 (always, decided before answering):  extra = donor
    G1 (decided after the recipient's output): extra = donor + recompute, if fired
    G2 (probe at l_b, single pass):         extra = donor, if fired

The reported number is sum(extra) / sum(base) over the questions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    p_a: float  # donor parameters
    p_b: float  # recipient parameters
    l_a: int
    big_l_a: int
    l_b: int
    big_l_b: int

    def donor(self, n_pre_donor) -> np.ndarray:
        return np.asarray(n_pre_donor, dtype=float) * self.p_a * (self.l_a / self.big_l_a)

    def recompute(self, n_post) -> np.ndarray:
        return np.asarray(n_post, dtype=float) * self.p_b * (1 - self.l_b / self.big_l_b)

    def base(self, n_pre, n_post) -> np.ndarray:
        return (np.asarray(n_pre, dtype=float) + np.asarray(n_post, dtype=float)) * self.p_b

    def extra(self, gate: str, n_pre_donor, n_post, fired=None) -> np.ndarray:
        """Extra cost per question for a detector ("G0", "G1", "G2", "oracle").

        `n_pre_donor` is counted with the donor's tokenizer, `n_post` with the
        recipient's. The oracle is costed like G1: it also acts after seeing the
        recipient's answer.
        """
        n_pre_donor = np.asarray(n_pre_donor, dtype=float)
        fired = np.ones(len(n_pre_donor), dtype=bool) if fired is None else np.asarray(fired, dtype=bool)
        if gate == "G0":
            return self.donor(n_pre_donor)
        if gate in ("G1", "oracle"):
            return fired * (self.donor(n_pre_donor) + self.recompute(n_post))
        if gate == "G2":
            return fired * self.donor(n_pre_donor)
        raise ValueError(f"detector desconocido: {gate}")

    def extra_cost(self, gate: str, n_pre_donor, n_pre, n_post, fired=None) -> float:
        """Extra cost as a fraction of the recipient-only cost, over all questions."""
        return float(self.extra(gate, n_pre_donor, n_post, fired).sum() / self.base(n_pre, n_post).sum())

    @staticmethod
    def extra_pass_cost() -> float:
        """A competitor that runs the recipient once more (paraphrase, 3-shot)."""
        return 1.0
