"""Least-squares inversion of the toy BEOL observable.

Estimates theta = (defect_depth_nm, void_thickness_nm) from a noisy
reflection spectrum. Deliberately classical (coarse grid seeding +
trust-region least squares): a transparent baseline whose error
statistics feed the conformal layer. No learned prior, no magic.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .forward import DEFAULT_FREQS, observable

BOUNDS_LO = np.array([20.0, 2.0])     # depth_nm, thickness_nm
BOUNDS_HI = np.array([700.0, 40.0])


def invert(
    y_obs: np.ndarray,
    freqs_hz: np.ndarray = DEFAULT_FREQS,
    q_factor: float = 80.0,
    n_starts: int = 6,
    seed: int | None = None,
    grid: tuple[int, int] = (96, 12),
) -> tuple[np.ndarray, float]:
    """Grid-seeded least squares.

    The depth landscape has O(40) local minima (interference fringes) --
    random multi-start fails routinely, an honest and typical inverse-
    problem pathology. A coarse grid scan is cheap and deterministic, so
    we seed the trust-region refiner from the best grid cells.

    Returns (theta_hat, final_cost).
    """
    def resid(theta):
        return observable(theta, freqs_hz, q_factor) - y_obs

    # 1) coarse grid scan
    nd, nt = grid
    depths = np.linspace(BOUNDS_LO[0], BOUNDS_HI[0], nd)
    thicks = np.linspace(BOUNDS_LO[1], BOUNDS_HI[1], nt)
    cost_grid = np.empty((nd, nt))
    for i, d in enumerate(depths):
        for j, t in enumerate(thicks):
            r = resid(np.array([d, t]))
            cost_grid[i, j] = 0.5 * float(r @ r)

    # 2) refine from the n_starts best cells
    order = np.argsort(cost_grid, axis=None)[:max(n_starts, 8)]
    best_theta, best_cost = None, np.inf
    for flat in order:
        i, j = np.unravel_index(flat, cost_grid.shape)
        x0 = np.array([depths[i], thicks[j]])
        try:
            sol = least_squares(
                resid, x0, bounds=(BOUNDS_LO, BOUNDS_HI), method="trf",
                xtol=1e-10, ftol=1e-10, max_nfev=200,
            )
        except Exception:
            continue
        if sol.cost < best_cost:
            best_cost, best_theta = float(sol.cost), sol.x.copy()
    if best_theta is None:
        raise RuntimeError("inversion failed from all starts")
    return best_theta, best_cost


def make_case(
    rng: np.random.Generator,
    noise_sigma: float,
    freqs_hz: np.ndarray = DEFAULT_FREQS,
    q_factor: float = 80.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Random ground-truth theta and its noisy observation."""
    theta = BOUNDS_LO + rng.random(2) * (BOUNDS_HI - BOUNDS_LO)
    y = observable(theta, freqs_hz, q_factor) + rng.normal(0, noise_sigma, freqs_hz.size)
    return theta, y
