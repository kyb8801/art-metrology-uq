# art-metrology-uq

**Acoustic metrology physics + honest uncertainty quantification** — companion codebase to the ART invention (acoustic resonance tomography of buried semiconductor defects; KR patent application **10-2026-0109370**, filed 2026-06-16, sole inventor).

> One-line pitch: subsurface structures that optics and SEM cannot see (EUV mask absorber interiors, HBM bond lines, glass-core vias) can be probed acoustically — and this repo shows not just the physics and the inversion, but *how much to trust every number it produces*.

```
validated forward physics  ->  inversion  ->  predicted spec sheet  ->  AI-native inspection
 (Lamb modes, layer TMM)      (grid+LSQ)     (Fisher/CRLB/conformal)    (from-scratch CNN)
```

## Why this exists

Most metrology-ML portfolios show a model fitting data. Tool owners ask different questions: *what is the precision floor? which parameter combinations are invisible? when should I distrust the output?* This repo answers those questions end-to-end on a reproducible toy version of the ART measurement, using estimation theory (Fisher information, Cramér-Rao bounds) and distribution-free calibration (split conformal) — the same discipline as an instrument datasheet, hence **[SPECSHEET.md](SPECSHEET.md)**.

## 1. Validated forward physics

Two blocks, both tested against known results (`tests/test_forward.py`):

- **Lamb breathing modes** of elastic spheres — reproduces the canonical Au eigenvalue ξ₀ ≈ 2.93 and published nanoparticle acoustics: Au/Ag/Cu/Si at 30 nm → 101/109/140/192 GHz, f₀ ∝ 1/D. This is the material-fingerprint physics behind resonance-based material ID.
- **1-D layered-stack reflection** (acoustic transfer matrix / input-impedance recursion) — a BEOL-like SiO₂/Cu stack with a buried compliant defect layer; lossless energy bound enforced.

**Polarization channels (v0.2).** The forward model now supports shear (S) waves alongside longitudinal (P) — the acoustic analogue of adding a second optical polarization. Adding S raises the smallest Fisher eigenvalue for (depth, thickness) by ~1.7x, and `src/artuq/design.py` turns this into E-optimal recipe design: greedy channel selection maximizing worst-direction information, computed from the forward model before any measurement (see SPECSHEET.md sections 3b-3c).

A physics finding worth reading in `src/artuq/forward.py`: an *ideal air void* is a near-total reflector (impedance ratio ~10⁻⁵ to Cu), so its thickness is nearly invisible to the spectrum — we detected this as a numerical degeneracy and switched the default defect model to a compliant (delamination-like) layer, documenting why.

## 2. Inversion

`src/artuq/inverse.py` — grid-seeded trust-region least squares for θ = (defect depth, defect thickness). The depth landscape has ~40 interference-fringe local minima; random multi-start fails routinely. A deterministic coarse scan + refinement solves it. No learned prior, fully transparent.

## 3. Predicted spec sheet — the centerpiece

`python scripts/run_specsheet.py` regenerates **[SPECSHEET.md](SPECSHEET.md)**:

- **Sensitivity** of the spectrum to each parameter,
- **CRLB precision floor** vs noise (what no unbiased estimator can beat),
- **Degeneracy**: Fisher eigen-analysis naming the least-identifiable parameter *combination* — the failure mode a per-parameter error bar hides,
- **Split conformal intervals** at two noise regimes, with empirical coverage. The two-regime contrast is the point: at high noise the estimator occasionally fringe-hops, residuals grow heavy tails, and conformal intervals inflate to stay honest **while the local CRLB still promises sub-nm precision**. Local theory lies in multimodal landscapes; distribution-free calibration does not.

![inversion + conformal](figures/inversion_conformal.png)

## 4. AI-native inspection demo

`python scripts/run_cnn_demo.py` — synthetic C-scan maps (intact / void / delamination) classified by a **CNN implemented from scratch in numpy** (im2col convolution, backprop, SGD+momentum; gradient-checked in tests). Reports accuracy *and calibration* (ECE + reliability diagram), because a classifier's confidence is part of the measurement. See [CNN_REPORT.md](CNN_REPORT.md).

## 5. Honest limits

This is a methodology demonstration on a 1-D toy observable with synthetic data. It is **not** measured performance of a physical ART instrument. Read **[LIMITS.md](LIMITS.md)** — sim-to-real gaps, the air-void degeneracy, attenuation risks, and what a real validation would require. The invention's own claim-level status is documented in the patent filing; this repo makes no claims beyond what its tests reproduce.

## Reproduce everything

```bash
pip install -r requirements.txt   # numpy, scipy, matplotlib, pytest — nothing else
python -m pytest tests/ -q        # 25 tests: physics vs published values, UQ math, CNN gradient check
python scripts/run_validation.py  # Lamb-mode table + material fingerprints
python scripts/run_specsheet.py   # regenerate SPECSHEET.md + figures
python scripts/run_cnn_demo.py    # train CNN, write CNN_REPORT.md
```

Deterministic seeds; CPU-only; no framework dependencies.

## Relation to the ART patent

The patent (KR 10-2026-0109370) covers the measurement method and apparatus. This repo contains only public-domain physics (Lamb 1882, standard TMM), classical estimation theory, and generic ML — it is the *reliability engineering layer around* the invention, not a disclosure of unfiled subject matter.

## License

MIT (code). The ART invention itself is subject to the patent application above.
