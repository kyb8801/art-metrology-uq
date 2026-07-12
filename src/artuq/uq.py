"""Uncertainty-quantification layer: the "predicted spec sheet".

Answers, for a given measurement configuration, the questions a tool
owner actually asks:

- Sensitivity: how much does the observable move per unit parameter?
- Precision floor: Cramer-Rao lower bound (CRLB) at a given noise level.
- Degeneracy: which parameter *combinations* are nearly invisible
  (small Fisher eigenvalues) — the honest failure mode of inverse problems.
- Guarantees: distribution-free conformal intervals with empirical
  coverage checked on held-out synthetic data.

All of this is standard estimation theory applied honestly to the toy
forward model; none of it assumes the model is a perfect description of
a real instrument (see LIMITS.md).
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------
# Fisher information / CRLB / degeneracy
# ----------------------------------------------------------------------

def jacobian(fwd, theta: np.ndarray, rel_step: float = 1e-3) -> np.ndarray:
    """Central-difference Jacobian J[i, j] = d fwd_i / d theta_j."""
    theta = np.asarray(theta, dtype=float)
    y0 = fwd(theta)
    J = np.zeros((y0.size, theta.size))
    for j in range(theta.size):
        h = max(abs(theta[j]) * rel_step, 1e-8)
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        J[:, j] = (fwd(tp) - fwd(tm)) / (2.0 * h)
    return J


def fisher_information(J: np.ndarray, noise_sigma: float) -> np.ndarray:
    """Gaussian iid noise: F = J^T J / sigma^2 (symmetrized)."""
    F = J.T @ J / noise_sigma**2
    return 0.5 * (F + F.T)


def crlb(F: np.ndarray) -> np.ndarray:
    """Per-parameter lower bound on std of any unbiased estimator."""
    return np.sqrt(np.diag(np.linalg.inv(F)))


def degeneracy(F: np.ndarray) -> dict:
    """Eigen-analysis of Fisher information.

    Returns eigenvalues (ascending), the worst (least-identifiable)
    direction in parameter space, and the condition number.
    """
    w, V = np.linalg.eigh(F)
    return {
        "eigenvalues": w,
        "worst_direction": V[:, 0],
        "best_direction": V[:, -1],
        "condition_number": float(w[-1] / max(w[0], 1e-300)),
    }


# ----------------------------------------------------------------------
# Split conformal prediction
# ----------------------------------------------------------------------

def split_conformal_quantile(cal_residuals: np.ndarray, alpha: float = 0.1) -> float:
    """Finite-sample-valid quantile of |residuals| for (1-alpha) coverage.

    q = the ceil((n+1)(1-alpha))/n empirical quantile (Vovk et al.).
    Intervals theta_hat +/- q then have >= 1-alpha marginal coverage
    under exchangeability.
    """
    r = np.sort(np.abs(np.asarray(cal_residuals, dtype=float)))
    n = r.size
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.inf)
    return float(r[k - 1])


def empirical_coverage(test_residuals: np.ndarray, q: float) -> float:
    r = np.abs(np.asarray(test_residuals, dtype=float))
    return float(np.mean(r <= q))


# ----------------------------------------------------------------------
# Calibration metrics for classifiers
# ----------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """ECE over max-probability bins.

    Returns (ece, bin_confidence, bin_accuracy, bin_counts).
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bc, ba, bn = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            bn[i] = m.sum()
            bc[i] = conf[m].mean()
            ba[i] = correct[m].mean()
    ece = float(np.sum(bn / max(bn.sum(), 1) * np.abs(ba - bc)))
    return ece, bc, ba, bn
