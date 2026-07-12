#!/usr/bin/env python3
"""Regenerate SPECSHEET.md and its figures from scratch."""
import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artuq.forward import DEFAULT_FREQS, observable  # noqa: E402
from artuq.specsheet import PARAMS, build_specsheet, render_markdown  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def main(quick: bool = False) -> None:
    r = build_specsheet(quick=quick)

    # Fig A: intact vs defective spectra
    f = DEFAULT_FREQS / 1e9
    plt.figure(figsize=(7, 3.4))
    plt.plot(f, observable(np.array([300.0, 0.0])), "k-", lw=1.1, label="intact stack")
    plt.plot(f, observable(np.array([300.0, 12.0])), "k--", lw=1.1,
             label="buried void (300 nm deep, 12 nm)")
    plt.xlabel("frequency (GHz)")
    plt.ylabel(r"reflectance $|r|^2$")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "spectra.png", dpi=200)
    plt.close()

    # Fig B: inversion scatter + conformal band
    est, tru = r["estimates"], r["truths"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for j, ax in enumerate(axes):
        ax.plot([tru[:, j].min(), tru[:, j].max()],
                [tru[:, j].min(), tru[:, j].max()], "k-", lw=0.8)
        ax.plot(tru[:, j], est[:, j], "ko", ms=3, alpha=0.6)
        q = r["conformal"][r["ensemble_sigma"]][PARAMS[j]]["q"]
        ax.set_title(f"{PARAMS[j]}  (90% conformal ±{q:.2f} nm)", fontsize=9)
        ax.set_xlabel("truth (nm)")
        ax.set_ylabel("estimate (nm)")
    plt.tight_layout()
    plt.savefig(FIG / "inversion_conformal.png", dpi=200)
    plt.close()

    # Fig C: CRLB vs noise
    plt.figure(figsize=(5, 3.4))
    sigmas = sorted(r["crlb"])
    for j, p in enumerate(PARAMS):
        plt.loglog(sigmas, [r["crlb"][s][p] for s in sigmas],
                   marker="os"[j], color="k", ls="-" if j == 0 else "--", label=p)
    plt.xlabel("noise sigma (per spectral point)")
    plt.ylabel("CRLB (nm)")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "crlb_vs_noise.png", dpi=200)
    plt.close()

    (ROOT / "SPECSHEET.md").write_text(render_markdown(r), encoding="utf-8")
    print("SPECSHEET.md + figures/ regenerated.")
    for sig, table in r["conformal"].items():
        for p, c in table.items():
            print(f"  sigma={sig}: {p}: q={c['q']:.2f} nm, "
                  f"coverage {c['coverage']:.0%} (target {c['target']:.0%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small ensemble for smoke test")
    main(ap.parse_args().quick)
