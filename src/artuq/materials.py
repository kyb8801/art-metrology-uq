"""Acoustic material database — literature values.

Sources (longitudinal/transverse sound velocities, densities):
- Metals (Au, Ag, Cu, Al, W): standard handbook values consistent with
  picosecond-ultrasonics literature (e.g., Voisin et al., Vallee group
  nanoparticle acoustics; values reproduce published breathing-mode
  frequencies to within a few percent — see tests/test_forward.py).
- Si, SiO2, TaN, TiN, low-k: values used in BEOL acoustic modeling
  literature (also used in the ART patent simulations).

All velocities in m/s, densities in kg/m^3. Acoustic impedance Z = rho * vL.
These are isotropic approximations; real thin films are anisotropic and
process-dependent (see LIMITS.md).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    rho: float  # kg/m^3
    vL: float   # longitudinal velocity, m/s
    vT: float   # transverse velocity, m/s (0 for fluids)

    @property
    def Z(self) -> float:
        """Longitudinal acoustic impedance (Pa*s/m)."""
        return self.rho * self.vL


MATERIALS = {
    "Au":    Material("Au", 19300, 3240, 1200),
    "Ag":    Material("Ag", 10500, 3650, 1660),
    "Cu":    Material("Cu", 8960, 4760, 2325),
    "Al":    Material("Al", 2700, 6420, 3040),
    "W":     Material("W", 19300, 5220, 2890),
    "Si":    Material("Si", 2329, 8433, 5843),
    "SiO2":  Material("SiO2", 2200, 5900, 3750),
    "TaN":   Material("TaN", 16300, 4920, 2900),
    "TiN":   Material("TiN", 5430, 8000, 5000),
    "low-k": Material("low-k", 1200, 3000, 1500),
    "Air":   Material("Air", 1.225, 343, 0.0),
}


def get(name: str) -> Material:
    try:
        return MATERIALS[name]
    except KeyError:
        raise KeyError(f"Unknown material '{name}'. Known: {sorted(MATERIALS)}")
