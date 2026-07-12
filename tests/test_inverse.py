import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from artuq.forward import DEFAULT_FREQS, observable
from artuq.inverse import invert, make_case


def test_noiseless_recovery():
    theta = np.array([310.0, 14.0])
    y = observable(theta)
    theta_hat, cost = invert(y, seed=0)
    assert abs(theta_hat[0] - theta[0]) < 5.0     # depth nm
    assert abs(theta_hat[1] - theta[1]) < 1.0     # thickness nm


def test_noisy_recovery_reasonable():
    rng = np.random.default_rng(3)
    sigma = 0.005
    ok = 0
    for _ in range(5):
        theta, y = make_case(rng, sigma)
        theta_hat, _ = invert(y, seed=int(rng.integers(1e9)))
        if abs(theta_hat[0] - theta[0]) < 40 and abs(theta_hat[1] - theta[1]) < 5:
            ok += 1
    assert ok >= 3  # majority succeed; failures are the conformal layer's job


def test_make_case_shapes():
    rng = np.random.default_rng(0)
    theta, y = make_case(rng, 0.005)
    assert theta.shape == (2,)
    assert y.shape == DEFAULT_FREQS.shape
