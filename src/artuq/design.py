"""E-optimal measurement-recipe design: choose channels before measuring.

The question a tool owner actually asks is not "what did we measure?"
but "what SHOULD we measure?". Given a catalogue of candidate channels
(polarization x frequency band), this module selects the subset that
maximizes the smallest eigenvalue of the Fisher information matrix
(E-optimality) — i.e. the recipe that most strongly breaks the
least-identifiable parameter combination.

Everything is computed from the forward model alone (Jacobians via
finite differences), so the recipe is optimized *before* any physical
measurement — simulation-driven design of experiments.

Greedy selection is used deliberately: it is transparent, near-optimal
for this small catalogue, and its trajectory (lambda_min after each
pick) is itself a diagnostic worth reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forward import DEFAULT_FREQS, observable
from .uq import fisher_information, jacobian


@dataclass(frozen=True)
class Channel:
    """One candidate measurement block: a polarization + a frequency band."""

    wave: str          # "P" or "S"
    band: tuple[float, float]  # (f_lo_hz, f_hi_hz)
    n_points: int = 60

    @property
    def label(self) -> str:
        return f"{self.wave} {self.band[0]/1e9:.0f}-{self.band[1]/1e9:.0f} GHz"

    def freqs(self) -> np.ndarray:
        return np.linspace(self.band[0], self.band[1], self.n_points)


def default_catalogue(n_bands: int = 3) -> list[Channel]:
    """P and S polarizations x equal sub-bands of the default range."""
    edges = np.linspace(DEFAULT_FREQS[0], DEFAULT_FREQS[-1], n_bands + 1)
    return [
        Channel(wave, (float(edges[i]), float(edges[i + 1])))
        for wave in ("P", "S")
        for i in range(n_bands)
    ]


def channel_jacobian(ch: Channel, theta: np.ndarray, q_factor: float = 80.0) -> np.ndarray:
    fwd = lambda th: observable(th, ch.freqs(), q_factor=q_factor, mode=ch.wave)
    return jacobian(fwd, theta)


def lambda_min(J: np.ndarray, noise_sigma: float) -> float:
    if J.size == 0:
        return 0.0
    F = fisher_information(J, noise_sigma)
    return float(np.linalg.eigvalsh(F)[0])


def greedy_e_optimal(
    catalogue: list[Channel],
    theta: np.ndarray,
    budget: int,
    noise_sigma: float = 0.02,
    q_factor: float = 80.0,
) -> dict:
    """Pick `budget` channels greedily maximizing lambda_min at each step.

    Returns dict with selected channels, the lambda_min trajectory, and
    per-candidate standalone scores (for the spec-sheet table).
    """
    theta = np.asarray(theta, dtype=float)
    jacs = {ch: channel_jacobian(ch, theta, q_factor) for ch in catalogue}
    standalone = {ch.label: lambda_min(jacs[ch], noise_sigma) for ch in catalogue}

    selected: list[Channel] = []
    trajectory: list[float] = []
    remaining = list(catalogue)
    J_acc = np.zeros((0, theta.size))
    for _ in range(min(budget, len(catalogue))):
        best_ch, best_val = None, -np.inf
        for ch in remaining:
            val = lambda_min(np.vstack([J_acc, jacs[ch]]), noise_sigma)
            if val > best_val:
                best_val, best_ch = val, ch
        selected.append(best_ch)
        remaining.remove(best_ch)
        J_acc = np.vstack([J_acc, jacs[best_ch]])
        trajectory.append(best_val)

    return {
        "selected": selected,
        "labels": [ch.label for ch in selected],
        "lambda_min_trajectory": trajectory,
        "standalone_scores": standalone,
        "noise_sigma": noise_sigma,
    }
