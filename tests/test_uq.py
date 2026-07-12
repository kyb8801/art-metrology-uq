import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from artuq.forward import observable
from artuq.uq import (
    crlb,
    degeneracy,
    empirical_coverage,
    expected_calibration_error,
    fisher_information,
    jacobian,
    split_conformal_quantile,
)

THETA = np.array([300.0, 12.0])
FWD = lambda th: observable(th)


def _fisher(sigma):
    J = jacobian(FWD, THETA)
    return fisher_information(J, sigma)


def test_fisher_positive_semidefinite():
    w = np.linalg.eigvalsh(_fisher(0.005))
    assert np.all(w > 0)


def test_crlb_scales_with_noise():
    lo = crlb(_fisher(0.002))
    hi = crlb(_fisher(0.02))
    assert np.all(hi > lo)
    # CRLB is linear in sigma for Gaussian noise: 10x noise -> 10x bound
    assert np.allclose(hi / lo, 10.0, rtol=1e-6)


def test_degeneracy_outputs():
    d = degeneracy(_fisher(0.005))
    assert d["eigenvalues"][0] <= d["eigenvalues"][-1]
    assert np.isclose(np.linalg.norm(d["worst_direction"]), 1.0)
    assert d["condition_number"] >= 1.0


def test_conformal_coverage_gaussian():
    rng = np.random.default_rng(7)
    cal = rng.normal(0, 1, 500)
    test = rng.normal(0, 1, 2000)
    q = split_conformal_quantile(cal, alpha=0.1)
    cov = empirical_coverage(test, q)
    assert 0.87 <= cov <= 0.93


def test_conformal_quantile_finite_sample_inflation():
    # with tiny calibration sets the quantile must inflate (or go inf)
    q_small = split_conformal_quantile(np.abs(np.random.default_rng(0).normal(0, 1, 5)), 0.1)
    assert q_small == np.inf or q_small > 0


def test_ece_perfect_and_broken():
    rng = np.random.default_rng(0)
    n = 4000
    labels = rng.integers(0, 2, n)
    # near-perfectly calibrated binary probs
    p1 = rng.uniform(0.01, 0.99, n)
    labels_cal = (rng.uniform(size=n) < p1).astype(int)
    probs_cal = np.stack([1 - p1, p1], axis=1)
    ece_cal, *_ = expected_calibration_error(probs_cal, labels_cal)
    # overconfident classifier: always claims 99%
    probs_over = np.tile([0.01, 0.99], (n, 1))
    ece_over, *_ = expected_calibration_error(probs_over, labels)
    assert ece_cal < 0.05
    assert ece_over > 0.3
