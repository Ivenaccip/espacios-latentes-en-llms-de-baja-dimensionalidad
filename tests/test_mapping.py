import numpy as np
import pytest

from latkeys import mapping
from latkeys.mapping import fit_procrustes, fit_shuffled, layer_grid, noise_keys, random_rotation


def _synthetic(n, d_a, d_b, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    R = random_rotation(d_b, d_a, seed=seed + 1)
    s, mu_a, mu_b = 2.5, rng.normal(size=d_a), rng.normal(size=d_b) * 3
    za = rng.normal(size=(n, d_a)) * rng.uniform(0.5, 2.0, size=d_a) + mu_a
    zb = mu_b + s * (za - mu_a) @ R.T + noise * rng.normal(size=(n, d_b))
    return za, zb, R, s, mu_a, mu_b


@pytest.mark.parametrize("d_a, d_b", [(24, 24), (16, 40)])
def test_recovers_known_rotation_scale_and_means(d_a, d_b):
    za, zb, R, s, mu_a, mu_b = _synthetic(400, d_a, d_b)
    m = fit_procrustes(za, zb)
    assert m.R.shape == (d_b, d_a)
    np.testing.assert_allclose(m.R, R, atol=1e-8)
    np.testing.assert_allclose(m.s, s, rtol=1e-10)
    np.testing.assert_allclose(m.mu_a, za.mean(0))
    np.testing.assert_allclose(m.mu_b, zb.mean(0))
    # held-out keys map exactly
    za2, zb2, *_ = _synthetic(50, d_a, d_b, seed=0)
    np.testing.assert_allclose(m.apply(za2[:50]), zb2[:50], atol=1e-4)


def test_wide_to_narrow_is_semi_orthogonal():
    # d_b < d_a: an exact map does not exist in general; R must have orthonormal rows.
    za, zb, *_ = _synthetic(500, 40, 16)
    m = fit_procrustes(za, zb)
    assert m.R.shape == (16, 40)
    np.testing.assert_allclose(m.R @ m.R.T, np.eye(16), atol=1e-8)


def test_square_rotation_is_orthogonal_and_may_reflect():
    za, zb, R, *_ = _synthetic(300, 12, 12, seed=3)
    m = fit_procrustes(za, zb)
    np.testing.assert_allclose(m.R.T @ m.R, np.eye(12), atol=1e-8)
    assert np.isclose(abs(np.linalg.det(m.R)), 1.0)


def test_robust_to_noise():
    za, zb, R, s, *_ = _synthetic(2000, 20, 30, noise=0.05)
    m = fit_procrustes(za, zb)
    assert np.abs(m.R - R).max() < 0.02
    # the scale is the ratio of spreads, so noise in B inflates it slightly
    assert abs(m.s - s) / s < 0.01


def test_fewer_facts_than_dimensions_does_not_inject_noise():
    d_a, d_b, n = 64, 96, 20
    za, zb, R, s, *_ = _synthetic(n, d_a, d_b)
    m = fit_procrustes(za, zb)
    assert m.rank == n - 1
    # exact on the fit facts
    np.testing.assert_allclose(m.apply(za), zb, atol=1e-4)
    # a direction orthogonal to all fit keys maps to the recipient mean
    q, _ = np.linalg.qr((za - za.mean(0)).T, mode="complete")
    outside = za.mean(0) + 5.0 * q[:, -1]
    np.testing.assert_allclose(m.apply(outside[None])[0], m.mu_b, atol=1e-4)


def test_torch_backend_matches_numpy():
    za, zb, *_ = _synthetic(300, 16, 24)
    a, b = fit_procrustes(za, zb, device="cpu"), fit_procrustes(za, zb, device="cpu:0")
    np.testing.assert_allclose(a.R, b.R, atol=1e-8)


@pytest.mark.parametrize("d_b, d_a", [(30, 30), (50, 20), (20, 50)])
def test_random_rotation_is_semi_orthogonal(d_b, d_a):
    R = random_rotation(d_b, d_a, seed=0)
    assert R.shape == (d_b, d_a)
    if d_b >= d_a:
        np.testing.assert_allclose(R.T @ R, np.eye(d_a), atol=1e-10)
    else:
        np.testing.assert_allclose(R @ R.T, np.eye(d_b), atol=1e-10)
    assert not np.allclose(R, random_rotation(d_b, d_a, seed=1))
    np.testing.assert_array_equal(R, random_rotation(d_b, d_a, seed=0))


def test_controls_do_not_recover_the_map():
    za, zb, R, *_ = _synthetic(500, 32, 32)
    good = fit_procrustes(za, zb)
    shuffled = fit_shuffled(za, zb, seed=0)
    rand = good.with_rotation(random_rotation(32, 32, seed=0), "random")
    err = lambda m: np.linalg.norm(m.apply(za) - zb) / np.linalg.norm(zb - zb.mean(0))
    assert err(good) < 1e-5
    assert err(shuffled) > 0.9 and err(rand) > 0.9
    assert rand.s == good.s and shuffled.kind == "shuffled"


def test_noise_keys_have_matched_norm():
    rng = np.random.default_rng(123)
    own, mapped = rng.normal(size=(40, 64)), rng.normal(size=(40, 64))
    noisy = noise_keys(own, mapped, seed=0)
    np.testing.assert_allclose(
        np.linalg.norm(noisy - own, axis=1), np.linalg.norm(mapped - own, axis=1), rtol=1e-4
    )
    # random direction: uncorrelated with the real displacement
    cos = np.sum((noisy - own) * (mapped - own), 1) / np.linalg.norm(mapped - own, axis=1) ** 2
    assert np.abs(cos).mean() < 0.3


def test_layer_grid():
    assert layer_grid(24) == [3, 5, 7, 9, 11]
    assert layer_grid(28) == [3, 5, 7, 9, 11, 13]
    assert layer_grid(32) == [4, 6, 8, 10, 12, 14, 16]
    assert layer_grid(42) == [5, 7, 9, 11, 13, 15, 17, 19, 21]


def _steep_keys(d_a, d_b, n, decades, seed=3):
    """Paired keys whose spread across directions covers `decades` orders of magnitude."""
    rng = np.random.default_rng(seed)
    scale = np.logspace(0, -decades, d_a)
    a = rng.standard_normal((n, d_a)) * scale
    q, _ = np.linalg.qr(rng.standard_normal((max(d_a, d_b), max(d_a, d_b))))
    b = 1.7 * a @ q[:d_b, :d_a].T + 0.01 * scale.mean() * rng.standard_normal((n, d_b))
    return a, b, rng.standard_normal((50, d_a)) * scale


def _gram_rotation(a, b):
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, sv, vt = mapping._svd_via_gram(bc.T @ ac, "cpu")
    rank = min(len(a) - 1, int((sv > mapping.RANK_TOL["gram"] * sv[0]).sum()))
    return u[:, :rank] @ vt[:rank], rank


@pytest.mark.parametrize("d_a,d_b,n", [(48, 64, 400), (64, 48, 400), (64, 64, 30)])
def test_gram_route_matches_svd(d_a, d_b, n):
    """The fast route used on the GPU gives the same map as the exact SVD.

    Real keys: the singular values of the cross-covariance span ~3-4 orders of
    magnitude (measured on Qwen2.5 keys), as here.
    """
    a, b, x = _steep_keys(d_a, d_b, n, decades=2)
    exact = mapping.fit_procrustes(a, b, device="cpu")
    R, rank = _gram_rotation(a, b)
    assert rank == exact.rank
    assert np.allclose(x @ R.T, x @ exact.R.T, atol=1e-6 * np.abs(x @ exact.R.T).max())


def test_gram_route_drops_directions_it_cannot_resolve():
    """Past ~7 orders of magnitude the Gram route loses precision: those
    directions are cut (mapped to the mean), not filled with noise."""
    a, b, x = _steep_keys(48, 64, 400, decades=4)
    exact = mapping.fit_procrustes(a, b, device="cpu")
    R, rank = _gram_rotation(a, b)
    assert rank < exact.rank
    assert np.abs(x @ R.T - x @ exact.R.T).max() < 1e-3 * np.abs(x @ exact.R.T).max()
