"""P/S polarization channels and E-optimal design.

Physics claims under test:
- shear TMM conserves energy (lossless |r|^2 <= 1);
- S and P spectra genuinely differ (independent channel);
- a fluid layer is a total reflector for shear (vT = 0);
- adding S raises the smallest Fisher eigenvalue for (depth, thickness)
  — the acoustic analogue of TE -> TE+TM;
- the greedy E-optimal recipe beats every single-channel recipe and
  its lambda_min trajectory is monotone non-decreasing.
"""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from artuq.design import default_catalogue, greedy_e_optimal, channel_jacobian, lambda_min
from artuq.forward import DEFAULT_FREQS, beol_stack, observable, reflection_spectrum
from artuq.uq import degeneracy, fisher_information, jacobian

THETA = np.array([300.0, 12.0])
SIGMA = 0.02


def test_shear_lossless_energy_bound():
    stack = beol_stack(300.0, 12.0)
    r2 = reflection_spectrum(stack, DEFAULT_FREQS, q_factor=np.inf, wave="S")
    assert np.all(r2 <= 1.0 + 1e-9)
    assert np.all(r2 >= 0.0)


def test_s_differs_from_p():
    yP = observable(THETA, mode="P")
    yS = observable(THETA, mode="S")
    assert np.linalg.norm(yP - yS) > 0.5


def test_ps_concatenates():
    yPS = observable(THETA, mode="PS")
    assert yPS.shape[0] == 2 * DEFAULT_FREQS.shape[0]


def test_fluid_layer_total_shear_reflection():
    stack = [("SiO2", 100e-9), ("Air", 10e-9), ("SiO2", 100e-9)]
    r2 = reflection_spectrum(stack, DEFAULT_FREQS, q_factor=np.inf, wave="S")
    assert np.all(r2 > 0.999)  # free boundary behind lossless SiO2


def test_invalid_wave_raises():
    with pytest.raises(ValueError):
        reflection_spectrum(beol_stack(300.0, 12.0), DEFAULT_FREQS, wave="X")


def _lmin(mode):
    J = jacobian(lambda th: observable(th, DEFAULT_FREQS, mode=mode), THETA)
    return degeneracy(fisher_information(J, SIGMA))["eigenvalues"][0]


def test_adding_s_raises_lambda_min():
    lP, lPS = _lmin("P"), _lmin("PS")
    assert lPS > lP * 1.3  # measured ~1.7x at the reference point
    # information never decreases when channels are added
    assert lPS >= lP and lPS >= _lmin("S")


def test_e_optimal_greedy():
    cat = default_catalogue(n_bands=3)
    out = greedy_e_optimal(cat, THETA, budget=3, noise_sigma=SIGMA)
    traj = out["lambda_min_trajectory"]
    assert len(out["selected"]) == 3
    # monotone non-decreasing (adding channels cannot hurt lambda_min)
    assert all(b >= a - 1e-9 for a, b in zip(traj, traj[1:]))
    # beats every standalone channel
    assert traj[-1] >= max(out["standalone_scores"].values()) - 1e-9
    # first pick is the best standalone channel by construction
    assert out["standalone_scores"][out["labels"][0]] == pytest.approx(traj[0])
