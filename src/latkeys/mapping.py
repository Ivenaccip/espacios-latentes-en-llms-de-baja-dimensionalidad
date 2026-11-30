"""The map between key spaces: rotation + one global scale (HANDOFF §1, §4.3).

    z_hat_B = mu_B + s * R (z_A - mu_A)

    R = U V^T          with  U S V^T = thin SVD of  Zc_B Zc_A^T   (d_B x d_A)
    s = ||Zc_B||_F / ||Zc_A||_F

Conventions: keys are stored one per *row* (n, d). R has shape (d_B, d_A) and is
semi-orthogonal when the widths differ. Everything is closed form; no gradients.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class KeyMap:
    mu_a: np.ndarray  # (d_A,)
    mu_b: np.ndarray  # (d_B,)
    R: np.ndarray  # (d_B, d_A)
    s: float
    rank: int  # directions of R actually determined by the fit data
    n_fit: int
    kind: str = "procrustes"

    def apply(self, z_a: np.ndarray) -> np.ndarray:
        """Map donor keys (n, d_A) into the recipient space (n, d_B), float32."""
        z = np.asarray(z_a, dtype=np.float64) - self.mu_a
        return (self.mu_b + self.s * (z @ self.R.T)).astype(np.float32)

    def with_rotation(self, R: np.ndarray, kind: str) -> "KeyMap":
        """Same means and scale, another rotation (controls)."""
        return KeyMap(self.mu_a, self.mu_b, R, self.s, min(R.shape), self.n_fit, kind)


def _svd_via_gram(m: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD of `m` from the eigendecomposition of its smaller Gram matrix.

    On a GPU `torch.linalg.svd` of a 4096 x 4096 float64 matrix takes tens of
    seconds (longer when it is rank deficient), and the layer sweep fits one map
    per pair of layers. `eigh` of M^T M is many times faster. The price is
    precision on tiny singular values: a direction with s_i / s_max below ~1e-7
    comes out inaccurate. Those carry no usable signal in the keys, and the rank
    cut in `fit_procrustes` drops the ones that are exactly null.
    """
    t = torch.as_tensor(m, dtype=torch.float64, device=device)
    tall = t.shape[0] >= t.shape[1]
    gram = t.T @ t if tall else t @ t.T
    w, q = torch.linalg.eigh(gram)
    order = torch.argsort(w, descending=True)
    sv = torch.sqrt(torch.clamp(w[order], min=0.0))
    q = q[:, order]
    safe = torch.where(sv > 0, sv, torch.ones_like(sv))
    if tall:  # q holds the right singular vectors
        u, vt = (t @ q) / safe, q.T
    else:  # q holds the left singular vectors
        u, vt = q, (q.T @ t) / safe[:, None]
    return u.cpu().numpy(), sv.cpu().numpy(), vt.cpu().numpy()


def _svd(m: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if device == "cpu":
        u, sv, vt = np.linalg.svd(m, full_matrices=False)
        return u, sv, vt
    try:
        return _svd_via_gram(m, device)
    except RuntimeError:  # eigh did not converge: fall back to the slow, exact route
        t = torch.as_tensor(m, dtype=torch.float64, device=device)
        u, sv, vt = torch.linalg.svd(t, full_matrices=False)
        return u.cpu().numpy(), sv.cpu().numpy(), vt.cpu().numpy()


# Relative singular-value cut. With the Gram route (GPU) values below ~1e-8 of
# the largest are numerical noise, so the cut sits just above that.
RANK_TOL = {"cpu": 1e-12, "gram": 1e-7}


def fit_procrustes(
    keys_a: np.ndarray,
    keys_b: np.ndarray,
    device: str = "cpu",
    rank_tol: float | None = None,
) -> KeyMap:
    """Fit the map on paired keys: row i of both matrices is the same fact.

    With n fit facts, Zc_B Zc_A^T has rank at most n - 1. If that is below the
    model widths, the singular vectors of its null space are arbitrary. Those
    directions are left out of R, so the part of a donor key outside the span of
    the fit keys maps to the recipient mean instead of to noise. With more fit
    facts than dimensions this changes nothing.
    """
    a = np.asarray(keys_a, dtype=np.float64)
    b = np.asarray(keys_b, dtype=np.float64)
    if a.shape[0] != b.shape[0]:
        raise ValueError("keys_a y keys_b deben tener el mismo número de hechos")
    mu_a, mu_b = a.mean(0), b.mean(0)
    ac, bc = a - mu_a, b - mu_b
    u, sv, vt = _svd(bc.T @ ac, device)
    if rank_tol is None:
        rank_tol = RANK_TOL["cpu" if device == "cpu" else "gram"]
    rank = min(a.shape[0] - 1, int((sv > rank_tol * sv[0]).sum())) if sv[0] > 0 else 0
    R = u[:, :rank] @ vt[:rank]
    s = float(np.linalg.norm(bc) / np.linalg.norm(ac))
    return KeyMap(mu_a, mu_b, R, s, rank, a.shape[0])


def fit_shuffled(keys_a: np.ndarray, keys_b: np.ndarray, seed: int = 0, device: str = "cpu") -> KeyMap:
    """Control: Procrustes with the fact correspondence permuted."""
    perm = np.random.default_rng(seed).permutation(len(keys_a))
    m = fit_procrustes(np.asarray(keys_a)[perm], keys_b, device=device)
    m.kind = "shuffled"
    return m


def random_rotation(d_b: int, d_a: int, seed: int = 0) -> np.ndarray:
    """Haar-distributed semi-orthogonal matrix of shape (d_b, d_a).

    Orthonormal columns if d_b >= d_a, orthonormal rows otherwise.
    """
    rng = np.random.default_rng(seed)
    tall = d_b >= d_a
    g = rng.standard_normal((max(d_b, d_a), min(d_b, d_a)))
    q, r = np.linalg.qr(g)
    q = q * np.sign(np.diag(r))  # makes the distribution exactly Haar
    return q if tall else q.T


def noise_keys(own_keys: np.ndarray, mapped_keys: np.ndarray, seed: int = 0) -> np.ndarray:
    """Control: the recipient's own key plus isotropic noise of matched norm.

    For each fact the noise has the same norm as (mapped_key - own_key), i.e. the
    key is shaken as hard as the donor key shakes it, in a random direction.
    """
    own = np.asarray(own_keys, dtype=np.float32)
    delta = np.linalg.norm(np.asarray(mapped_keys, dtype=np.float32) - own, axis=1, keepdims=True)
    g = np.random.default_rng(seed).standard_normal(own.shape).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return own + delta * g


def layer_grid(n_layers: int, lo: float = 0.10, hi: float = 0.50, step: int = 2) -> list[int]:
    """Layers between `lo` and `hi` of the depth, every `step` layers.

    Layer l means "the residual stream after l blocks" (1..n_layers), which is
    `hidden_states[l]` in transformers.
    """
    first = max(1, int(np.ceil(lo * n_layers)))
    last = int(np.floor(hi * n_layers))
    return list(range(first, last + 1, step))
