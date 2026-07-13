"""Forward acoustic models.

Two validated physics blocks:

1. Lamb breathing mode of a free elastic sphere (Lamb 1882).
   Characteristic equation for the fundamental radial (l=0) mode:

       xi * cot(xi) = 1 - xi^2 / (4 * (vT/vL)^2),   xi = omega * R / vL

   Validation (tests/test_forward.py): reproduces the canonical Au
   eigenvalue xi0 ~ 2.93 and published breathing-mode frequencies of
   Au/Ag/Cu/Si nanospheres (f0 proportional to 1/D, e.g. Au 40 nm ->
   ~76 GHz), which is the model-V&V basis documented for the ART patent.

2. 1-D acoustic transfer-matrix (transmission-line) reflection of a
   layered BEOL-like stack, used as the *toy observable* for inversion
   and UQ. Implemented as the standard input-impedance recursion, which
   is numerically stable. A buried defect is modeled as a thin compliant
   low-impedance layer at a given depth (see beol_stack docstring for
   why an ideal air gap is a degenerate, thickness-blind choice).
   Both longitudinal (P) and shear (S) polarizations are supported —
   adding the S channel is the acoustic analogue of adding a second
   optical polarization, and measurably breaks near-degeneracy.

This is deliberately simple, reproducible physics. It is NOT a claim of
system-level ART performance on real chips (see LIMITS.md).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .materials import Material, get


# ----------------------------------------------------------------------
# 1. Lamb breathing mode
# ----------------------------------------------------------------------

def lamb_char_eq(xi: float, vL: float, vT: float) -> float:
    """xi*cot(xi) - (1 - xi^2/(4*(vT/vL)^2))."""
    return xi / np.tan(xi) - (1.0 - xi**2 / (4.0 * (vT / vL) ** 2))


def breathing_eigenvalue(material: Material | str) -> float:
    """Lowest root xi0 of the l=0 breathing-mode equation."""
    m = get(material) if isinstance(material, str) else material
    if m.vT <= 0:
        raise ValueError(f"{m.name}: breathing mode needs a solid (vT>0)")
    xs = np.linspace(0.05, np.pi - 1e-3, 4000)
    vals = np.array([lamb_char_eq(x, m.vL, m.vT) for x in xs])
    for i in range(len(xs) - 1):
        a, b = vals[i], vals[i + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            root = brentq(lamb_char_eq, xs[i], xs[i + 1], args=(m.vL, m.vT))
            if root > 0.5:  # skip spurious near-zero crossing
                return float(root)
    raise RuntimeError(f"no breathing-mode root found for {m.name}")


def breathing_f0(material: Material | str, diameter_m: float) -> float:
    """Fundamental breathing-mode frequency (Hz) of a sphere of given diameter."""
    m = get(material) if isinstance(material, str) else material
    xi0 = breathing_eigenvalue(m)
    R = diameter_m / 2.0
    return xi0 * m.vL / (2.0 * np.pi * R)


def identify_material(
    f0_hz: float, diameter_m: float, candidates: list[str] | None = None
) -> tuple[str, float]:
    """Nearest-f0 material identification.

    Returns (best_name, margin) where margin = (second_best_error -
    best_error) / best_f0; small margin means ambiguous identification.
    """
    cands = candidates or ["Au", "Ag", "Cu", "Si", "Al", "W"]
    errs = []
    for c in cands:
        fc = breathing_f0(c, diameter_m)
        errs.append((abs(fc - f0_hz) / fc, c))
    errs.sort()
    best_err, best = errs[0]
    second_err = errs[1][0] if len(errs) > 1 else np.inf
    return best, float(second_err - best_err)


# ----------------------------------------------------------------------
# 2. 1-D layered-stack reflection (transfer matrix / input impedance)
# ----------------------------------------------------------------------

def _velocity(m: Material, wave: str) -> float:
    """Phase velocity for the chosen polarization ("P" longitudinal, "S" shear)."""
    return m.vL if wave == "P" else m.vT


def _impedance(m: Material, wave: str) -> float:
    """Acoustic impedance rho*v for the chosen polarization."""
    return m.rho * _velocity(m, wave)


def _kz(m: Material, f: np.ndarray, q_factor: float, wave: str = "P") -> np.ndarray:
    """Complex wavenumber with a simple constant-Q loss model."""
    k = 2.0 * np.pi * f / _velocity(m, wave)
    if q_factor and np.isfinite(q_factor):
        k = k * (1.0 + 0.5j / q_factor)
    return k


def reflection_spectrum(
    layers: list[tuple[str, float]],
    freqs_hz: np.ndarray,
    incident: str = "Si",
    substrate: str = "Si",
    q_factor: float = np.inf,
    wave: str = "P",
) -> np.ndarray:
    """|r|^2 of a layer stack between two half-spaces.

    layers: [(material_name, thickness_m), ...] from the incident side.
    Uses the transmission-line input-impedance recursion:

        Z_in = Z_j * (Z_load - i Z_j tan(k d)) / (Z_j - i Z_load tan(k d))

    wave="P" uses longitudinal velocity/impedance; wave="S" uses shear
    (normal-incidence SH polarization — the acoustic analogue of adding
    a second optical polarization channel). Fluids (vT=0) cannot support
    shear: an S-wave meeting a fluid layer sees a zero-impedance (free)
    boundary, i.e. total reflection. Lossless energy |r|^2 <= 1 is
    enforced in tests for both polarizations.
    """
    if wave not in ("P", "S"):
        raise ValueError(f"wave must be 'P' or 'S', got {wave!r}")
    f = np.asarray(freqs_hz, dtype=float)
    z_load = np.full_like(f, _impedance(get(substrate), wave), dtype=complex)
    for name, d in reversed(layers):
        m = get(name)
        if wave == "S" and m.vT <= 0:
            # fluid layer: shear cannot propagate -> free (Z=0) boundary
            z_load = np.zeros_like(z_load)
            continue
        kd = _kz(m, f, q_factor, wave) * d
        t = np.tan(kd)
        Z = _impedance(m, wave)
        z_load = Z * (z_load - 1j * Z * t) / (Z - 1j * z_load * t)
    z0 = _impedance(get(incident), wave)
    r = (z_load - z0) / (z_load + z0)
    return np.abs(r) ** 2


def beol_stack(
    defect_depth_nm: float,
    void_thickness_nm: float,
    n_pairs: int = 4,
    pair: tuple[tuple[str, float], tuple[str, float]] = (("SiO2", 120.0), ("Cu", 80.0)),
    defect_material: str = "low-k",
) -> list[tuple[str, float]]:
    """Toy BEOL-like stack with a buried compliant defect layer.

    The intact stack is n_pairs of (SiO2/Cu). A defect layer of given
    thickness is inserted at defect_depth_nm from the incident surface,
    splitting whatever layer it lands in. Thicknesses in nm.

    Why not an air void by default: an air gap has a ~1e-5 impedance
    ratio to Cu and acts as a near-total reflector, so its *thickness*
    is almost invisible to the spectrum (we verified this numerically —
    two very different gap thicknesses produce near-identical spectra).
    A compliant low-impedance layer ("low-k": delamination seam /
    porous interface with residual contact stiffness) is partially
    reflective, which keeps both depth and thickness identifiable and
    is closer to real bonded-interface defects. Air remains available
    via defect_material="Air"; its degeneracy is discussed in LIMITS.md.
    """
    stack: list[tuple[str, float]] = []
    for _ in range(n_pairs):
        stack.append(pair[0])
        stack.append(pair[1])
    if void_thickness_nm <= 0:
        return [(n, t * 1e-9) for n, t in stack]

    out: list[tuple[str, float]] = []
    remaining = float(defect_depth_nm)
    inserted = False
    for name, t in stack:
        if not inserted and remaining < t:
            if remaining > 1e-3:
                out.append((name, remaining))
            out.append((defect_material, float(void_thickness_nm)))
            rest = t - remaining
            if rest > 1e-3:
                out.append((name, rest))
            inserted = True
        else:
            out.append((name, t))
            remaining -= t
    if not inserted:  # deeper than stack: put on top of substrate
        out.append((defect_material, float(void_thickness_nm)))
    return [(n, t * 1e-9) for n, t in out]


DEFAULT_FREQS = np.linspace(20e9, 250e9, 240)


def observable(
    theta: np.ndarray,
    freqs_hz: np.ndarray = DEFAULT_FREQS,
    q_factor: float = 80.0,
    mode: str = "P",
) -> np.ndarray:
    """Forward map theta = (defect_depth_nm, void_thickness_nm) -> spectra.

    mode="P" (default) returns the longitudinal |r|^2(f); mode="S" the
    shear channel; mode="PS" concatenates both — the acoustic analogue
    of measuring two optical polarizations. Adding the S channel raises
    the smallest Fisher eigenvalue for (depth, thickness) by ~1.7x at
    the reference point (see SPECSHEET.md) — extra channels break
    near-degeneracy by adding independent information. Finite Q models
    attenuation losses.
    """
    depth, thick = float(theta[0]), float(theta[1])
    stack = beol_stack(depth, thick)
    if mode == "PS":
        return np.concatenate([
            reflection_spectrum(stack, freqs_hz, q_factor=q_factor, wave="P"),
            reflection_spectrum(stack, freqs_hz, q_factor=q_factor, wave="S"),
        ])
    return reflection_spectrum(stack, freqs_hz, q_factor=q_factor, wave=mode)
