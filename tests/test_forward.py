"""Physics validation — the repo's credibility rests on these.

Targets are published/known values: Lamb breathing-mode eigenvalue for
Au ~2.93; Au/Ag/Cu/Si 30 nm breathing modes ~101/109/140/192 GHz
(model-V&V documented for the ART patent); Au 40 nm ~76 GHz (Vallee-
group-era nanoparticle acoustics scale); f0 proportional to 1/D.
"""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from artuq.forward import (
    DEFAULT_FREQS,
    beol_stack,
    breathing_eigenvalue,
    breathing_f0,
    identify_material,
    observable,
    reflection_spectrum,
)


def test_lamb_eigenvalue_au():
    assert breathing_eigenvalue("Au") == pytest.approx(2.93, abs=0.03)


@pytest.mark.parametrize(
    "mat,f0_ghz",
    [("Au", 101.0), ("Ag", 109.0), ("Cu", 140.0), ("Si", 192.0)],
)
def test_breathing_f0_30nm(mat, f0_ghz):
    assert breathing_f0(mat, 30e-9) / 1e9 == pytest.approx(f0_ghz, rel=0.04)


def test_au_40nm_near_76ghz():
    assert breathing_f0("Au", 40e-9) / 1e9 == pytest.approx(75.9, rel=0.03)


def test_inverse_diameter_scaling():
    f1 = breathing_f0("Au", 20e-9)
    f2 = breathing_f0("Au", 40e-9)
    assert f1 / f2 == pytest.approx(2.0, rel=1e-6)


def test_material_identification_roundtrip():
    for m in ["Au", "Ag", "Cu", "Si"]:
        best, margin = identify_material(breathing_f0(m, 30e-9), 30e-9)
        assert best == m
        assert margin > 0


def test_lossless_energy_bound():
    stack = beol_stack(300.0, 12.0)
    r2 = reflection_spectrum(stack, DEFAULT_FREQS, q_factor=np.inf)
    assert np.all(r2 <= 1.0 + 1e-9)
    assert np.all(r2 >= 0.0)


def test_void_changes_spectrum():
    intact = observable(np.array([300.0, 0.0]))
    void = observable(np.array([300.0, 12.0]))
    assert np.linalg.norm(void - intact) > 0.1


def test_observable_sensitive_to_both_params():
    base = observable(np.array([300.0, 12.0]))
    d_depth = observable(np.array([330.0, 12.0]))
    d_thick = observable(np.array([300.0, 15.0]))
    assert np.linalg.norm(d_depth - base) > 1e-3
    assert np.linalg.norm(d_thick - base) > 1e-3
