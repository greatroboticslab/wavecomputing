"""Figures of the weekly note of 29 November (rewritten 30 November).

    python -P make_figs.py --images <3DAI dataset/images> --features <laser_features.csv>

fig_method.png   one real laser spot with the rings drawn on it, and what is measured in each ring
The other figures are copied from results/e06 and results/e07.
"""
import argparse
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "experiments", "e03_wave_methods"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e05_synthetic_pilot"))
from common import CHANNELS, load_rgb, scan_table  # noqa: E402
import analyze_pilot as ap  # noqa: E402

INK, MUTED, GRID, REAL = "#1f1f1e", "#6b6a66", "#e7e6e1", "#2a78d6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 220})
COPY = [("e06", "fig1_real_against_twin.png"), ("e07", "fig1_real_and_simulated_spots.png"),
        ("e07", "fig2_rings_real_and_fitted.png"), ("e07", "fig3_tell_apart_and_readout.png")]


def main(args):
    out = os.path.join(HERE, "weekly_note_figs")
    os.makedirs(out, exist_ok=True)
    e06 = os.path.join(ROOT, "data", "e06")
    sp = pd.read_csv(os.path.join(e06, "spots_corrected_radii.csv"))
    z = np.load(os.path.join(e06, "rings_real_corrected_radii.npz"))
    ch = "ch2"
    g = sp[(sp["ch"] == ch) & sp["usable"].astype(bool)].sort_values("clip_radius_eq_w").reset_index(drop=True)
    s = g.iloc[int(round(0.08 * (len(g) - 1)))]                       # the spot shown first in E07's gallery
    scans = scan_table(args.features, args.images).set_index("scan_id")
    fn, col, _ = CHANNELS[ch]
    a8 = load_rgb(os.path.join(scans.loc[s["scan_id"], "dir"], fn))[..., col]
    w, cx, cy = float(s["w_px"]), float(s["cx"]), float(s["cy"])
    h = int(round(4.2 * w))
    x0, y0 = int(round(cx)) - h, int(round(cy)) - h
    crop = a8[y0:y0 + 2 * h + 1, x0:x0 + 2 * h + 1]
    i = list(z["scan_id"]).index(s["scan_id"])
    prof, k2 = z[f"profile|{ch}|own"][i], z[f"k2|{ch}|own"][i]
    mid = 0.5 * (z["edges_w"][1:] + z["edges_w"][:-1])
    clip = (240 / 255) ** 2.2
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.5), constrained_layout=True, gridspec_kw={"width_ratios": [1.05, 1, 1]})
    e = (h + 0.5) / w
    ax[0].imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=(-e, e, e, -e))
    for r in ap.EDGES_W[3::4]:
        ax[0].add_patch(plt.Circle(((cx - round(cx)) / w, (cy - round(cy)) / w), r, fill=False, color="#eb6834", lw=0.9))
    ax[0].annotate("core: brighter than the\ncamera can record", xy=(0.15, -0.1), xytext=(-3.9, -3.3), color="white", fontsize=8,
                   arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    ax[0].annotate("glow around it", xy=(1.5, 1.2), xytext=(0.9, 3.6), color="white", fontsize=8,
                   arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    ax[0].set_xlabel("beam radii")
    ax[0].set_ylabel("beam radii")
    ax[0].grid(False)
    ax[0].set_title("a  A real laser spot, with rings")
    ok = np.isfinite(prof) & (prof > 0)
    ax[1].plot(mid[ok], prof[ok] / clip, "o-", color=REAL, mec="white", mew=0.8, lw=1.4)
    ax[1].set_yscale("log")
    ax[1].set_xlim(0, 3.6)
    ax[1].set_xlabel("distance from the spot centre (beam radii)")
    ax[1].set_ylabel("laser light in the ring (1 = the camera's ceiling)")
    ax[1].set_yticks([0.05, 0.1, 0.2, 0.4])
    ax[1].set_yticklabels(["0.05", "0.1", "0.2", "0.4"])
    ax[1].minorticks_off()
    ax[1].set_title("b  Ring brightness")
    ok = np.isfinite(k2) & (k2 > 0)
    ax[2].plot(mid[ok], k2[ok], "o-", color=REAL, mec="white", mew=0.8, lw=1.4)
    ax[2].set_yscale("log")
    ax[2].set_xlim(0, 3.6)
    ax[2].set_xlabel("distance from the spot centre (beam radii)")
    ax[2].set_ylabel("speckle number K$^2$ in the ring")
    ax[2].set_yticks([0.02, 0.05, 0.1])
    ax[2].set_yticklabels(["0.02", "0.05", "0.1"])
    ax[2].minorticks_off()
    ax[2].set_title("c  Ring speckle")
    fig.savefig(os.path.join(out, "fig_method.png"), bbox_inches="tight")
    plt.close(fig)
    for exp, name in COPY:
        shutil.copyfile(os.path.join(ROOT, "results", exp, "figs", name), os.path.join(out, f"{exp}_{name}"))
    print("wrote", sorted(os.listdir(out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--features", required=True)
    main(p.parse_args())
