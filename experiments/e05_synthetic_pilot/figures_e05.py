"""E05 figures from a result folder's summary.json.

    python -P figures_e05.py --results ../../results/e05
    python -P figures_e05.py --results ../../results/e05_corrected_centre --posthoc ../../results/e05/summary_posthoc.json

Formulas are lines and measurements are markers, as in E04. Colours are the first slots of a palette checked for
colour-blind separation; every series also has its own marker and a legend entry.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e7e6e1"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2.0,
                     "lines.markersize": 6, "savefig.dpi": 220})
CLASSES = ["metal", "strong", "strong glossy", "medium", "medium glossy", "weak"]


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_settings(r, out, posthoc=None):
    S = dict(r["settings"])
    n_planned = len(S)
    if posthoc:                                   # the settings added after the plan (lab notebook (x)), below a rule
        S.update({k: v for k, v in posthoc["settings"].items() if "corrected centre" not in k})
    names = list(S)
    fig, ax = plt.subplots(figsize=(7.4, 0.6 + 0.36 * len(names)), constrained_layout=True)
    y = np.arange(len(names))[::-1]
    if len(names) > n_planned:
        ax.axhline(len(names) - n_planned - 0.5, color=MUTED, lw=0.8)
        ax.text(1.0, len(names) - n_planned - 0.62, "added after the plan", color=MUTED, fontsize=8, ha="right", va="top")
    for (key, lab), col, mk, dy in zip((("PM", "profile and speckle"), ("M", "speckle only"), ("P", "profile only")),
                                       SLOTS, MARK, (0.22, 0.0, -0.22)):
        v = np.array([S[n][key]["balanced_accuracy"] for n in names])
        ci = np.array([S[n][key]["ci95"] for n in names])
        ax.hlines(y + dy, ci[:, 0], ci[:, 1], color=col, lw=1.2, alpha=0.9)
        ax.plot(v, y + dy, mk, color=col, mec="white", mew=0.8, label=lab)
    ax.axvline(r["chance"], color=MUTED, lw=1.0, ls=":")
    ax.text(r["chance"] + 0.01, y.max() + 0.55, "chance", color=MUTED, fontsize=8, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(["Kinect-like, radius 2.5 px" if n == "Kinect-like" else n for n in names])
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("balanced accuracy on objects of unseen scenes (bars: 95% interval)")
    ax.set_title("Material class from simulated laser spots, by camera setting")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, out, "fig1_camera_settings")


def fig_truth(r, out):
    a = r["analysis_vs_truth"]
    mid = np.array(r["ring_mid_w"])
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
    for c, col, mk in zip(CLASSES, SLOTS, MARK):
        t, m = np.array(a["k2_truth_by_class"][c], float), np.array(a["k2_measured_by_class"][c], float)
        ok = np.isfinite(m) & np.isfinite(t)
        ax[0].plot(mid[ok], 1 / t[ok], color=col)
        ax[0].plot(mid[ok], 1 / np.maximum(m[ok], 1e-3), mk, color=col, mec="white", mew=0.8, label=c)
    ax[0].set_yscale("log")
    ax[0].set_yticks([1, 2, 5, 10, 20])
    ax[0].set_yticklabels(["1", "2", "5", "10", "20"])
    ax[0].set_xlabel("distance from the spot centre (beam radii)")
    ax[0].set_ylabel("speckle degrees of freedom M")
    ax[0].set_title("a  The pilot analysis against the truth: lines F1, markers frames")
    ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    cm = np.array(r["confusion_standard"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    ax[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax[1].grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax[1].text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cmn[i, j] > 0.55 else INK, fontsize=8.5)
    ax[1].set_xticks(range(len(CLASSES)))
    ax[1].set_xticklabels(CLASSES, rotation=30, ha="right")
    ax[1].set_yticks(range(len(CLASSES)))
    ax[1].set_yticklabels(CLASSES)
    ax[1].set_xlabel("named by the readout")
    ax[1].set_ylabel("true class")
    ax[1].set_title("b  Standard setting: true against named class")
    save(fig, out, "fig2_analysis_and_confusion")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--posthoc", default="", help="summary_posthoc.json: its settings are added to the first figure")
    a = ap.parse_args()
    r = json.load(open(os.path.join(a.results, "summary.json"), encoding="utf-8"))
    out = os.path.join(a.results, "figs")
    os.makedirs(out, exist_ok=True)
    fig_settings(r, out, json.load(open(a.posthoc, encoding="utf-8")) if a.posthoc else None)
    fig_truth(r, out)
