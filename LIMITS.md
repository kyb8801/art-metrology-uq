# LIMITS — what this repo does NOT show

Written deliberately, in the spirit of an instrument datasheet's "conditions of validity" section. The credibility ladder we use:

arbitrary curves < simulation with literature properties < **model V&V against published measurements (this repo)** < in-house measurement on real samples (not yet done).

## Model vs reality

- **1-D toy observable.** The inversion/UQ pipeline runs on a 1-D layered transfer-matrix model. Real BEOL structures are 3-D, anisotropic, polycrystalline, and laterally patterned. The pipeline's *methodology* transfers; its *numbers* do not.
- **Validation scope.** The Lamb breathing-mode block is verified against published nanoparticle/thin-film acoustics (eigenvalue ξ₀ ≈ 2.93 for Au; f₀ ∝ 1/D down to nm scales; 4-material fingerprint separation). That validates the *physics scaling*, not the system-level claim "ART detects real BEOL defects." The system claim remains unvalidated pending instrument access.
- **Air-void degeneracy (found honestly, kept honestly).** An ideal air gap is a near-total acoustic reflector; its thickness is nearly invisible in reflection. Two very different gap thicknesses produced numerically indistinguishable spectra (cost ~5e-7). Default defect model is therefore a compliant low-impedance layer (delamination seam with residual contact). Any claim of "void thickness metrology" through pure reflection spectra should be treated with suspicion — ours included.
- **Shear channel is normal-incidence SH only.** The S-polarization TMM assumes normal incidence with no P<->S mode conversion at interfaces; real oblique-incidence elastic scattering mixes modes. The 1.7x lambda_min gain is a property of this simplified model — the qualitative point (independent channels break degeneracy) is robust, the number is not.
- **Attenuation.** High-frequency acoustic attenuation in Cu and low-k dielectrics (literature-reported, strong at 100+ GHz) is modeled only as a constant-Q factor. This is a known physics risk for the real method, stated in the patent's honest assessment as well.
- **Continuum limit.** Bulk sound velocities at nm thicknesses / GHz frequencies stretch continuum elasticity; sub-nm gaps and interface stiffness effects are not modeled.

## Statistics

- **CRLB** assumes an unbiased estimator, iid Gaussian noise, and local (single-basin) behavior. The spec sheet itself demonstrates where this breaks (fringe-hopping regime).
- **Conformal coverage** is marginal, not conditional; with 60 calibration / 60 test cases, empirical coverage fluctuates by several percent around target (binomial). Guarantees hold under exchangeability — synthetic ensembles satisfy it by construction; real drifting instruments would not without recalibration.
- **CNN results are synthetic-only.** 99%+ accuracy on our generated C-scans says the task as generated is easy, not that real defect inspection is solved. The reported ECE (~0.1) shows even this toy classifier is miscalibrated out of the box — which is precisely why the calibration layer exists.

## What real validation would require

Access to a picosecond-ultrasonics / GHz acoustic bench (university lab, KRISS, or fab metrology group), one reference sample with a known buried defect, and a pre-registered comparison of predicted vs measured spectra. One such measured data point outweighs everything in this repository.
