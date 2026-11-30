"""E06 figures.

    python -P figures_e06.py --results ../../results/e06 --data ../../data/e06 --e05 ../../data/e05

fig1  the readout on the real frames against shuffled labels and against the simulated twin (needs summary.json)
fig2  the ring features themselves, real against simulated, ring by ring (uses no labels)

Style as in E04 and E05: colours are the first slots of a palette checked for colour-blind separation (blue = the
real frames, orange = the simulation, grey = the shuffled-label reference); every series also has its own marker and
a legend entry.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_e06 as e6  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e7e6e1"
REAL, SIM, REF = "#2a78d6", "#eb6834", "#8a8984"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2.0,
                     "lines.markersize": 6, "savefig.dpi": 220})
NAME = {"ch1 PM": "red laser 1 (beam radius taken as 6 px)", "ch2 PM": "red laser 2 (beam radius taken as 11 px)",
        "all PM": "three lasers together"}


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_readout(res, out, fig_name="fig1_real_against_twin", title=None, names=None):
    names = names or NAME
    rows = res["primary"]
    fig, ax = plt.subplots(figsize=(7.4, 2.9), constrained_layout=True)
    y = np.arange(len(rows))[::-1].astype(float)
    for r, yy in zip(rows, y):
        if "twin" in r:
            t = r["twin"]
            ax.hlines(yy + 0.22, t["p05"], t["p95"], color=SIM, lw=5, alpha=0.35)
            ax.plot(t["median"], yy + 0.22, "s", color=SIM, mec="white", mew=0.8)
            ax.text(t["p95"] + 0.012, yy + 0.22, f"{t['median']:.2f}", color=MUTED, fontsize=8, va="center")
        ax.hlines(yy - 0.22, r["shuffled_mean"], r["shuffled_95th"], color=REF, lw=1.6)
        ax.plot(r["shuffled_mean"], yy - 0.22, "D", color=REF, mec="white", mew=0.8, ms=5)
        lo, hi = r["ci95_objects"]
        ax.hlines(yy, lo, hi, color=REAL, lw=1.4)
        ax.plot(r["object_balanced_accuracy"], yy, "o", color=REAL, mec="white", mew=0.8, ms=7)
        ax.text(hi + 0.012, yy, f"{r['object_balanced_accuracy']:.2f}", color=INK, fontsize=8, va="center")
    ax.plot([], [], "o", color=REAL, mec="white", mew=0.8, ms=7, label="real frames (bar: 95% interval over objects)")
    ax.plot([], [], "s", color=SIM, mec="white", mew=0.8, label="simulated twin of the real set (median; band: 5th to 95th percentile)")
    ax.plot([], [], "D", color=REF, mec="white", mew=0.8, ms=5, label="real frames, labels shuffled (mean; line: to the 95th percentile)")
    ax.axvline(res["chance"], color=MUTED, lw=1.0, ls=":")
    ax.text(res["chance"] + 0.008, y.max() + 0.52, "chance", color=MUTED, fontsize=8, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([names[r["features"]] for r in rows])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("balanced accuracy over the 31 objects, five materials, each object left out in turn")
    ax.set_title(title or "Material from the ring features: real scanner frames against the simulation's prediction")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.24), ncol=1)
    save(fig, out, fig_name)


def band(ax, x, V, color, marker, label, lo=25, hi=75):
    med = np.nanmedian(V, 0)
    ok = np.isfinite(V).mean(0) >= 0.2
    ax.fill_between(x[ok], np.nanpercentile(V, lo, 0)[ok], np.nanpercentile(V, hi, 0)[ok], color=color, alpha=0.18, lw=0)
    ax.plot(x[ok], med[ok], "-", color=color, lw=1.4)
    ax.plot(x[ok], med[ok], marker, color=color, mec="white", mew=0.8, label=label)
    return med, ok


def fig_rings(data, e05_dir, out, name="", pairs=None, fig_name="fig2_real_against_simulated_rings", what="simulated scanner-like frames"):
    rows, sim, _ = e6.load_sim(e05_dir)
    z = np.load(os.path.join(data, f"rings_real{name}.npz"))
    mid = 0.5 * (z["edges_w"][1:] + z["edges_w"][:-1])
    pairs = pairs or (("ch1", "Kinect-like 400x over, radius 5 px", "red laser 1: radius taken as 6 px, simulated 5 px"),
                      ("ch2", "Kinect-like 400x over, radius 10 px", "red laser 2: radius taken as 11 px, simulated 10 px"))
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 6.6), constrained_layout=True, sharex=True, sharey="row")
    for j, (ch, cond, title) in enumerate(pairs):
        ref = 8                                           # ring 9 (2.25 to 2.5 beam radii): present in nearly every spot
        for V, color, mk, lab in ((z[f"profile|{ch}|own"], REAL, "o", "real spots"), (sim[f"profile|{cond}"], SIM, "s", "simulated objects")):
            with np.errstate(divide="ignore", invalid="ignore"):
                P = np.where((V > 0) & (V[:, [ref]] > 0), V / V[:, [ref]], np.nan)
            band(ax[0, j], mid, P, color, mk, lab)
        ax[0, j].set_yscale("log")
        ax[0, j].set_title("ab"[j] + "  " + title)
        for V, color, mk, lab in ((z[f"k2|{ch}|own"], REAL, "o", "real spots"), (sim[f"k2|{cond}"], SIM, "s", "simulated objects")):
            band(ax[1, j], mid, np.clip(np.where(V > 0, V, np.nan), None, 5), color, mk, lab)
        ax[1, j].set_yscale("log")
        ax[1, j].set_title("cd"[j] + "  speckle contrast K$^2$ per ring")
        ax[1, j].set_xlabel("distance from the spot centre (beam radii)")
    ax[0, 0].set_ylabel("brightness relative to the ring at 2.4")
    ax[1, 0].set_ylabel("K$^2$ (one frame: speckle plus camera noise)")
    ax[0, 0].set_yticks([0.1, 0.3, 1, 3, 10, 30, 100])
    ax[0, 0].set_yticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
    ax[1, 0].set_yticks([0.001, 0.01, 0.1, 1])
    ax[1, 0].set_yticklabels(["0.001", "0.01", "0.1", "1"])
    ax[0, 1].legend(loc="upper right", title="median; band: middle half")
    fig.suptitle(f"Ring by ring, no labels used: real scanner frames against {what}",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, out, fig_name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--e05", required=True)
    p.add_argument("--only", default="", choices=["", "rings", "readout"])
    a = p.parse_args()
    out = os.path.join(a.results, "figs")
    os.makedirs(out, exist_ok=True)
    if a.only != "rings":
        fig_readout(json.load(open(os.path.join(a.results, "summary.json"), encoding="utf-8")), out)
    if a.only != "readout":
        fig_rings(a.data, a.e05, out)
    # post hoc (lab notebook (aa)): the corrected beam radii against the simulation as measured, if both exist
    if os.path.exists(os.path.join(a.data, "rings_real_corrected_radii.npz")) and a.only != "readout":
        try:
            fig_rings(a.data, a.e05, out, "_corrected_radii",
                      (("ch1", "as measured, radius 3.3 px, room light", "red laser 1: radius 3.3 px, simulated 3.3 px"),
                       ("ch2", "as measured, radius 5 px, room light", "red laser 2: radius 5 px, simulated 5 px")),
                      "fig4_corrected_radii_against_as_measured", "the simulation with the real beam size and room light")
        except KeyError:
            print("as-measured settings not generated yet: fig4 skipped")
    p2 = os.path.join(a.results, "summary_corrected_radii.json")
    if os.path.exists(p2) and a.only != "rings":
        fig_readout(json.load(open(p2, encoding="utf-8")), out, "fig3_corrected_radii_against_twin",
                    "Post hoc, at the corrected beam radii: real frames against the simulation as measured",
                    {"ch1 PM": "red laser 1 (beam radius 3.3 px)", "ch2 PM": "red laser 2 (beam radius 5 px)",
                     "all PM": "three lasers together"})
