"""artuq — acoustic metrology physics + honest uncertainty quantification.

Companion codebase to the ART invention (KR patent application
10-2026-0109370, filed 2026-06-16): validated forward physics, classical
inversion, an estimation-theoretic "predicted spec sheet" (Fisher /
CRLB / degeneracy / conformal), and a from-scratch CNN defect classifier
on synthetic C-scans.
"""

from .forward import (
    breathing_eigenvalue,
    breathing_f0,
    identify_material,
    observable,
    reflection_spectrum,
)
from .design import Channel, default_catalogue, greedy_e_optimal
from .inverse import invert, make_case
from .metrics import aurc, winkler
from .uq import (
    crlb,
    degeneracy,
    expected_calibration_error,
    fisher_information,
    jacobian,
    split_conformal_quantile,
)

__version__ = "0.1.0"
__all__ = [
    "breathing_eigenvalue",
    "breathing_f0",
    "identify_material",
    "observable",
    "reflection_spectrum",
    "invert",
    "make_case",
    "Channel",
    "default_catalogue",
    "greedy_e_optimal",
    "aurc",
    "winkler",
    "crlb",
    "degeneracy",
    "expected_calibration_error",
    "fisher_information",
    "jacobian",
    "split_conformal_quantile",
    "__version__",
]
