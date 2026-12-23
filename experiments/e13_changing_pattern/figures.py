"""E13: the figures (numbers only, from the result files; no photo is read).

    python -P figures.py --results ../../results/e13

fig1_goes_on.png   a  laser 2 on the two white blocks: how alike two photos are, by which photos they are
                   b  the hidden number of each photo (test 4), as a share of the last one
                   c  how the change grows with distance from the beam: measured, and what the two explanations allow
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e7e6e1"
BLUE, ORANGE, GREEN = "#2a78d6", "#d9622b", "#1baf7a"                 # checked with the palette validator on white
PX = 29.5
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 220})
BLOCKS = {"white plastic 01": "hollow", "white plastic 02": "solid"}


def pair_types(spots):
    """laser 2: the mean match per kind of pair, over the rings that all six pairs of two neighbouring exposures share"""
    kinds = {"photos 1, 2\nof one switch-on\n(0.3 s apart)": [], "photo 1 and\nthe next\nphoto 1": [], "photo 2 and\nthe next\nphoto 2": [],
             "photo 1 and\nthe next\nphoto 2": [], "photo 2 and\nthe next\nphoto 1": []}
    names = list(kinds)
    for s in spots:
        if s["laser"] != 2 or s["object"] not in BLOCKS:
            continue
        m = {}
        for q in s["pairs"]:
            m.setdefault((q["k"], q["l"]), {})[q["ring"]] = q["match"]
        for i, j in ((0, 2), (2, 4)):
            cross = [m.get(p, {}) for p in ((i, j), (i + 1, j + 1), (i, j + 1), (i + 1, j))]
            rings = set.intersection(*[set(c) for c in cross])
            w = [m[p][r] for p in ((i, i + 1), (j, j + 1)) for r in rings if r in m.get(p, {})]
            kinds[names[0]].append(np.mean(w))
            for n, c in zip(names[1:], cross):
                kinds[n].append(np.mean([c[r] for r in rings]))
    return kinds


def main(a):
    J = lambda f: json.load(open(os.path.join(a.results, f), encoding="utf-8"))
    one, lop = J("one_number.json"), J("laser_or_piece.json")
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0), constrained_layout=True, gridspec_kw={"width_ratios": [1.2, 1, 1.25]})

    k = pair_types(one["spots"])
    for i, (n, v) in enumerate(k.items()):
        c = BLUE if i == 4 else MUTED
        ax[0].plot(i + np.linspace(-0.2, 0.2, len(v)), sorted(v), "o", color=c, ms=5.5, mec="white", mew=0.8, zorder=3)
        ax[0].plot([i - 0.3, i + 0.3], [np.mean(v)] * 2, color=c, lw=2, zorder=2)
        ax[0].text(i + 0.33, np.mean(v), "%.2f" % np.mean(v), va="center", fontsize=8.5, color=INK, fontweight="bold" if i == 4 else "normal")
    ax[0].set_xticks(range(5), list(k), fontsize=7.5)
    ax[0].set_xlim(-0.5, 4.75)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("match of the two speckle patterns")
    ax[0].set_title("a  The pattern goes on where it stopped (laser 2)")
    ax[0].text(4.0, 0.68, "5 to 6 s apart", fontsize=7.8, color=MUTED, ha="center")
    ax[0].grid(axis="x", visible=False)

    t = np.array([0.0, 0.6, 2.0, 2.6, 4.0, 4.6])                      # schematic time axis: on for two photos, then off
    for x0 in (0, 2, 4):
        ax[1].axvspan(x0 - 0.45, x0 + 0.85, color="#f1f0eb", lw=0, zorder=0)
    for s in one["spots"]:
        if s["object"] not in BLOCKS or "fit" not in s:
            continue
        x = np.array(s["fit"]["positions"]) / s["fit"]["positions"][-1]
        if s["laser"] == 2:
            ax[1].plot(t, x, "-", color=BLUE, lw=1.4, marker="o", ms=5, mec="white", mew=0.8, zorder=3, label="laser 2, both blocks, two poses each" if s["id"] == "white-plastic-01_p1_g1" else None)
        if s["laser"] == 1 and s["id"] == "white-plastic-01_p1_g1":
            ax[1].plot(t, x, "--", color=ORANGE, lw=1.4, marker="s", ms=5, mec="white", mew=0.8, zorder=3, label="laser 1, hollow block, pose 1")
    ax[1].set_xticks([0.2, 2.2, 4.2], ["on\nexposure 2", "on\nexposure 3", "on\nexposure 4"], fontsize=8)
    ax[1].set_ylabel("hidden number of the photo (last one = 1)")
    ax[1].set_title("b  The course belongs to the laser")
    ax[1].grid(axis="x", visible=False)
    ax[1].set_ylim(-0.05, 1.42)
    ax[1].legend(loc="upper left", fontsize=8)

    mm = np.array([np.mean(z) for z in lop["rings"]]) / PX
    near = ["%.2f" % round(q["near"], 2) for q in lop["measured"]]
    band = {}
    for name in ("wavelength", "piece", "piece, heat spread", "piece, heat of 20 s"):
        rows = [np.array(m[name][n]["by_ring"]) / float(n) for w in lop["walk"] for m in w["media"] for n in near if m[name].get(n)]
        band["wavelength" if name == "wavelength" else "piece"] = band.get("wavelength" if name == "wavelength" else "piece", []) + rows
    for name, col, txt, y in (("wavelength", "#cfe0f6", "change of the wavelength,\nany thick block", 2.35), ("piece", "#dcdbd5", "change of the piece where\nthe light is absorbed", 0.62)):
        b = np.array(band[name])
        ax[2].fill_between(mm, b.min(0), b.max(0), color=col, lw=0, zorder=1)
    for q in lop["measured"]:
        s = next(z for z in one["spots"] if z["id"] == q["id"] and z["laser"] == 4)
        c = np.array(s["fit"]["c"]) * abs(s["fit"]["positions"][1]) ** s["fit"]["power"]
        r = np.array(s["fit"]["ring_radius"])
        ok = r > 65
        hollow = BLOCKS[s["object"]] == "hollow"
        ax[2].plot(r[ok] / PX, c[ok] / q["near"], "-" if hollow else "--", color=GREEN, lw=1.6, marker="o" if hollow else "s", ms=5, mec="white", mew=0.8, zorder=3)
    for y, txt, col, w in ((9.0, "hollow block", GREEN, "bold"), (4.0, "allowed by a change of\nthe wavelength (thick block)", INK, "normal"), (2.35, "solid block, two poses", GREEN, "bold"),
                           (1.06, "allowed by a change of the\npiece where the light falls", INK, "normal")):
        ax[2].text(8.32, y, txt, color=col, fontsize=8, va="center", fontweight=w)
    ax[2].set_xlim(2, 11.6)
    ax[2].xaxis.set_major_locator(FixedLocator(range(2, 9)))
    ax[2].set_yscale("log")
    ax[2].yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
    ax[2].yaxis.set_major_formatter(lambda v, _: "%g" % v)
    ax[2].yaxis.set_minor_locator(FixedLocator([]))
    ax[2].set_ylim(0.5, 11)
    ax[2].set_xlabel("distance from the beam (mm)", loc="left")
    ax[2].set_ylabel("change of the pattern, near the beam = 1")
    ax[2].set_title("c  It keeps growing with distance (green laser)")
    os.makedirs(os.path.join(a.results, "figs"), exist_ok=True)
    f = os.path.join(a.results, "figs", "fig1_goes_on.png")
    fig.savefig(f)
    print("written:", f, {n.replace("\n", " "): round(float(np.mean(v)), 2) for n, v in k.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="../../results/e13")
    main(p.parse_args())
