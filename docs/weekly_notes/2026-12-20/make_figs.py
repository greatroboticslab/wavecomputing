"""The one figure made for the weekly note of 20 December. The other figures are copied by make_note.py.

    python -P make_figs.py        (run in this folder; writes weekly_note_figs/fig_same_place.png)

fig_same_place.png   two simulated tissues at the same real place of the scanner's photos: the ring brightness of the
                     changed tissue over that of the healthy one, ring by ring, next to how much the rings of one
                     tissue change from place to place. Numbers: results/e11/camera_paired.json (notebook (an)).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
INK, MUTED, GRID, BAND = "#1f1f1e", "#6b6a66", "#e7e6e1", "#dcdbd5"
BROWN, GREEN = "#9c5a1e", "#1baf7a"                     # checked with the palette validator on the paper's white
MID = 0.5 * (np.round(np.arange(0.25, 3.51, 0.25), 2)[1:] + np.round(np.arange(0.25, 3.51, 0.25), 2)[:-1])   # ring centres, beam radii
MIN_PLACES = 20
PAIRS = {"browned": "fruit flesh, firm | fruit flesh, browned", "soft": "fruit flesh, firm | fruit flesh, soft (watery)",
         "yellowed": "leaf, green | leaf, yellowed (chlorotic)", "soaked": "leaf, green | leaf, water-soaked"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 220})


def series(d, key):
    """ring centres, the changed tissue's ring brightness over the healthy one's at the same place (median over
    places), and the spread of the healthy tissue's rings over places, for the rings with enough places"""
    r = d[key]["per_ring"]
    ok = np.array([n >= MIN_PLACES for n in r["places"]])
    gap = np.array([np.nan if v is None else v for v in r["median_gap_log10"]])          # healthy minus changed
    spread = np.array([np.nan if v is None else v for v in r["spread_of_the_first_over_places_log10"]])
    return MID[ok], 10 ** (-gap[ok]), spread[ok]


def main():
    P = json.load(open(os.path.join(ROOT, "results", "e11", "camera_paired.json"), encoding="utf-8"))
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.1), sharey=True, constrained_layout=True)
    for ax, ch, ttl in ((axs[0], "ch1", "a  First red laser"), (axs[1], "ch2", "b  Second red laser")):
        x, _, s = series(P[ch], PAIRS["browned"])
        ax.fill_between(x, 10 ** (-s), 10 ** s, color=BAND, lw=0, zorder=1)
        ax.plot([0, MID[-1] + 0.125], [1.0, 1.0], color=MUTED, lw=0.9, zorder=2)
        ax.axvspan(0, x[0] - 0.125, color="#f4f3ef", lw=0, zorder=0)
        ax.text(x[-1] - 0.05, 10 ** (0.62 * s[-1]), "one tissue,\nfrom place to place", ha="right", va="center", fontsize=7.5, color=MUTED)
        ax.text(0.5 * (x[0] - 0.125), 0.345, "rings lost in the\nsaturated centre", ha="center", va="bottom", fontsize=7.5, color=MUTED)
        ends = {}
        for name, col, ls, lw, ms in (("yellowed", MUTED, (0, (4, 2)), 1.1, 0), ("soaked", MUTED, (0, (1, 2)), 1.1, 0),
                                      ("soft", GREEN, "-", 2.0, 5.5), ("browned", BROWN, "-", 2.0, 5.5)):
            xx, ratio, _ = series(P[ch], PAIRS[name])
            ax.plot(xx, ratio, color=col, ls=ls, lw=lw, marker="o" if ms else None, ms=ms, mec="white", mew=1.0, zorder=3 + (ms > 0))
            ends[name] = ratio[-1]
        xr = MID[-1] + 0.12
        # the labels are kept clear of each other: the leaf pairs on the line of 1, the fruit pairs above and below
        ax.text(xr, min(ends["browned"], 0.76), "browned fruit\nover firm fruit", color=BROWN, fontsize=8, va="center", fontweight="bold")
        ax.text(xr, max(ends["soft"] * 1.16, 1.30), "soft fruit\nover firm fruit", color=GREEN, fontsize=8, va="center", fontweight="bold")
        ax.text(xr, 1.0, "leaf pairs", color=MUTED, fontsize=8, va="center")
        ax.set_yscale("log")
        ax.set_ylim(0.33, 3.0)
        ax.set_xlim(0, 4.55)
        ax.yaxis.set_major_locator(FixedLocator([0.4, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]))
        ax.set_xlabel("distance from the centre of the spot (beam radii)")
        ax.set_title(ttl)
    axs[0].set_ylabel("ring brightness of the changed tissue over that\nof the healthy tissue at the same place")
    handles = [plt.Line2D([0], [0], color=BROWN, lw=2, marker="o", ms=5.5, mec="white"), plt.Line2D([0], [0], color=GREEN, lw=2, marker="o", ms=5.5, mec="white"),
               plt.Line2D([0], [0], color=MUTED, lw=1.1, ls=(0, (4, 2))), plt.Line2D([0], [0], color=MUTED, lw=1.1, ls=(0, (1, 2))),
               Patch(color=BAND, lw=0)]
    fig.legend(handles, ["browned fruit over firm fruit", "soft fruit over firm fruit", "yellowed leaf over green leaf", "water-soaked leaf over green leaf",
                         "how much the rings of one tissue change from place to place (one standard deviation each way)"],
               loc="outside lower center", ncol=2, fontsize=8)
    out = os.path.join(HERE, "weekly_note_figs")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_same_place.png"))
    plt.close(fig)
    print("wrote", os.path.join(out, "fig_same_place.png"))


if __name__ == "__main__":
    main()
