#!/usr/bin/env python3
"""Model V&V: reproduce published breathing-mode physics (the honest anchor).

Prints the four-material identification table and saves the f0 ~ 1/D
scaling figure that mirrors the validation documented for the ART patent
(Lamb eigenvalue ~2.93 for Au; Au/Ag/Cu/Si separation at 30 nm).
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artuq.forward import breathing_eigenvalue, breathing_f0, identify_material  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
MATS = ["Au", "Ag", "Cu", "Si"]


def main() -> None:
    print("material | xi0 (Lamb) | f0 @ 30 nm (GHz)")
    for m in MATS:
        xi = breathing_eigenvalue(m)
        f0 = breathing_f0(m, 30e-9) / 1e9
        print(f"{m:>8} | {xi:10.3f} | {f0:8.1f}")

    # material ID demo: identify from a noisy f0
    rng = np.random.default_rng(0)
    f_meas = breathing_f0("Cu", 30e-9) * (1 + 0.01 * rng.standard_normal())
    best, margin = identify_material(f_meas, 30e-9)
    print(f"\nID demo: measured {f_meas/1e9:.1f} GHz @ 30 nm -> {best} "
          f"(margin {margin:.2f})")

    D = np.linspace(10e-9, 120e-9, 60)
    plt.figure(figsize=(5.2, 3.6))
    for m, ls in zip(MATS, ["-", "--", "-.", ":"]):
        plt.plot(D * 1e9, [breathing_f0(m, d) / 1e9 for d in D], "k", ls=ls, label=m)
    plt.xlabel("diameter (nm)")
    plt.ylabel("breathing-mode f0 (GHz)")
    plt.title("f0 = xi0 * vL / (pi * D): material fingerprints", fontsize=9)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "breathing_scaling.png", dpi=200)
    plt.close()
    print("figures/breathing_scaling.png written.")


if __name__ == "__main__":
    main()
