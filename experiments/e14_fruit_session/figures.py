"""E14: the figure (numbers only, from the result files; no photo is read).

    python -P figures.py --results ../../results/e14

fig1_fruit_session.png   a  simulated flesh: ring brightness against firm flesh, by distance from the beam
                         b  simulated: how often a discriminant names the kind right, alone and against a sound place on the same fruit
                         c  real photos: how much the pattern of dead pieces changes in 0.3 s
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
BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#d9622b", "#1baf7a", "#4a3aa7"          # checked with the palette validator on white
PX = 29.5
KINDS = (("soft", BLUE), ("bruised", GREEN), ("slightly browned", ORANGE), ("browned", VIOLET))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 220})


def main(a):
    J = lambda f: json.load(open(os.path.join(a.results, f), encoding="utf-8"))
    cam, act = J("fruit_camera.json"), J("false_activity.json")
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1.2, 1]})

    e = np.array(cam["ring_edges_px"])
    mm = 0.5 * (e[1:] + e[:-1]) / PX
    firm = np.array(cam["curves"]["firm"]["light"])
    show = mm < 6.7                                                     # firm flesh is seen in full up to there
    lo, hi = (np.array(v) for v in cam["firm_10_to_90_at_20pct"])
    ax[0].fill_between(mm[show], lo[show], hi[show], color="#ecebe6", lw=0, zorder=1)
    ax[0].plot([0.3, mm[show][-1]], [1, 1], color=MUTED, lw=1.2, zorder=2)
    for kind, col in KINDS:
        y = np.array(cam["curves"][kind]["light"]) / firm
        ax[0].plot(mm[show], y[show], "-", color=col, lw=2, marker="o", ms=4, mec="white", mew=0.6, zorder=3)
        ax[0].text(6.55, max(y[show][-1], 0.05), kind, fontsize=8.4, fontweight="bold", va="center")
    ax[0].text(6.55, 1.0, "firm", fontsize=8.4, color=MUTED, va="center")
    ax[0].text(1.0, 1.40, "grey: 8 of 10 firm fruits", fontsize=8, color=MUTED, va="center")
    ax[0].set_xlim(0.3, 8.5)
    ax[0].set_ylim(0, 1.62)
    ax[0].xaxis.set_major_locator(FixedLocator(range(1, 7)))
    ax[0].set_xlabel("distance from the beam (mm)")
    ax[0].set_ylabel("ring brightness, firm flesh = 1")
    ax[0].set_title("a  Where the light of a spot changes (simulated)")

    acc, plan = cam["accuracy"], cam["plan"]
    for i, (kind, col) in enumerate(KINDS):
        y = 3 - i
        for dy, get, fill in ((0.13, lambda s: acc["shape and amount | %s | %d%%" % (kind, s)][0], "white"),
                              (-0.13, lambda s: plan["same fruit, places differ by 10%% | %s | %d%%" % (kind, s)][0], col)):
            v = [100 * get(s) for s in (10, 20, 30)]
            ax[1].plot([min(v), max(v)], [y + dy] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
            ax[1].plot(v[1], y + dy, "o", ms=8, mfc=fill, mec=col, mew=1.8, zorder=3)
            ax[1].text(v[1], y + dy + (0.22 if dy > 0 else -0.24), "%.0f" % v[1], ha="center", va="center", fontsize=8, color=INK)
    for v, txt in ((90, "visible from 90"), (70, "not visible below 70")):
        ax[1].plot([v, v], [-0.5, 3.72], color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
        ax[1].text(v, 3.86, txt, fontsize=7.8, color=MUTED, va="center", ha="center")
    ax[1].plot([], [], "o", ms=8, mfc="white", mec=MUTED, mew=1.8, label="a place on its own (the rule was set for this one)")
    ax[1].plot([], [], "o", ms=8, mfc=MUTED, mec=MUTED, mew=1.8, label="against a sound place on the same fruit")
    ax[1].plot([], [], "-", lw=2, color=MUTED, label="dot: fruits differ by 20%; line: by 10 to 30%")
    ax[1].legend(loc="lower left", fontsize=7.8, bbox_to_anchor=(0.0, -0.01), handletextpad=0.5, handlelength=1.4)
    ax[1].set_yticks([3, 2, 1, 0], [k.replace("slightly ", "slightly\n") for k, _ in KINDS])
    ax[1].tick_params(axis="y", length=0, labelcolor=INK)
    ax[1].set_xlim(64, 101.5)
    ax[1].set_ylim(-1.5, 4.0)
    ax[1].grid(axis="y", visible=False)
    ax[1].set_xlabel("told from firm flesh after 40 training fruits (%)")
    ax[1].set_title("b  Compare two places on one fruit (simulated)")

    x = [np.mean(z) for z in act["zones_mm"]]
    for obj, txt, col, mk, ls, at in (("white plastic 02", "solid white block", INK, "o", "-", (4.15, 0.975)), ("white plastic 01", "hollow white block", MUTED, "s", "-", (4.2, 0.80)),
                                      ("cardboard 01", "cardboard", MUTED, "^", "--", (2.68, 0.135)), ("bare stainless steel 01", "steel", INK, "D", "--", (1.72, 0.022))):
        v = act["table"][obj + " | laser 2"]["pattern"]
        k = [i for i, q in enumerate(v) if q is not None]
        ax[2].plot([x[i] for i in k], [v[i] for i in k], ls, color=col, lw=1.8, marker=mk, ms=6, mec="white", mew=0.8, zorder=3)
        ax[2].text(at[0], at[1], txt, fontsize=8.2, color=INK, va="center")
    ax[2].set_xlim(0.3, 7.6)
    ax[2].set_ylim(0, 1.04)
    ax[2].xaxis.set_major_locator(FixedLocator(range(1, 8)))
    ax[2].set_xlabel("distance from the beam (mm), red laser 2")
    ax[2].set_ylabel('"activity" = 1 - match of two photos')
    ax[2].set_title("c  Dead pieces look alive (real photos)")
    os.makedirs(os.path.join(a.results, "figs"), exist_ok=True)
    f = os.path.join(a.results, "figs", "fig1_fruit_session.png")
    fig.savefig(f)
    print("written:", f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="../../results/e14")
    main(p.parse_args())
