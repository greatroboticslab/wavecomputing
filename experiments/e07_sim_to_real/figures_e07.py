"""E07 figures.

    python -P figures_e07.py --cache ../../data/e07 --e06 ../../data/e06 --images $IM --features $LF --results ../../results/e07

fig1  real spots next to simulated spots (as measured, and with the fitted camera), same scale, chosen by rank of the
      clipped radius
fig2  ring by ring: brightness and speckle number, real against the two simulated cameras (kept-out scenes)
fig3  can simulated and real spots be told apart; and the readout on the fitted frames with one thing changed

Colours: blue = the real frames, orange = the fitted camera, green = the camera as measured in E06, grey = reference
lines. Every series also has its own marker and a legend entry.
"""
import argparse
import json
import os
import sys
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim2real as s2r  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e7e6e1"
REAL, FIT, ASM, REF = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2.0,
                     "lines.markersize": 6, "savefig.dpi": 220})
MID = 0.5 * (s2r.ap.EDGES_W[1:] + s2r.ap.EDGES_W[:-1])


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_gallery(args, out):
    import pandas as pd
    sys.path.insert(0, os.path.join(HERE, "..", "e03_wave_methods"))
    from common import CHANNELS, load_rgb, scan_table
    rows, arr = s2r.load_cache(args.cache)
    ft = json.load(open(os.path.join(args.results, "fit.json"), encoding="utf-8"))
    _, held = s2r.split(rows)
    scans = scan_table(args.features, args.images).set_index("scan_id")
    sp = pd.read_csv(os.path.join(args.e06, "spots_corrected_radii.csv"))
    qs = [8, 22, 36, 50, 64, 78, 92]
    fig, ax = plt.subplots(6, len(qs), figsize=(1.45 * len(qs) + 1.6, 1.45 * 6 + 0.6), constrained_layout=True)
    r = 0
    for ch, L in s2r.LASERS.items():
        w, b = L["w"], L["bin"]
        h = arr[f"I{b}"].shape[1] // 2
        g = sp[(sp["ch"] == ch) & sp["usable"].astype(bool)].sort_values("clip_radius_eq_w").reset_index(drop=True)
        fn, col, _ = CHANNELS[ch]
        for j, q in enumerate(qs):                                   # real spots at the quantiles of the clipped radius
            s = g.iloc[int(round(q / 100 * (len(g) - 1)))]
            a8 = load_rgb(os.path.join(scans.loc[s["scan_id"], "dir"], fn))[..., col]
            xi, yi = int(round(s["cx"])), int(round(s["cy"]))
            ax[r, j].imshow(a8[max(0, yi - h):yi + h, max(0, xi - h):xi + h], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        for k, (name, par) in enumerate((("as measured", ft["as_measured"]), ("fitted", ft["fitted"]))):
            frames, clip = [], []
            for i in held:
                on, off, _ = s2r.shoot(arr[f"I{b}"][i].astype(float), arr[f"T{b}"][i].astype(float), rows[i], par, ch,
                                       zlib.crc32((rows[i]["id"] + "|" + ch).encode()))
                f = np.asarray(on[0.0][0], float)
                frames.append(f)
                clip.append(np.sqrt(((f >= s2r.ap.CLIP) & ~(np.asarray(off[0.0][0]) >= s2r.ap.CLIP)).sum() / np.pi) / w)
            order = np.argsort(clip)
            for j, q in enumerate(qs):
                ax[r + 1 + k, j].imshow(frames[order[int(round(q / 100 * (len(order) - 1)))]], cmap="gray", vmin=0, vmax=255,
                                        interpolation="nearest")
        for k, lab in enumerate(("real", "simulated,\nas measured", "simulated,\nfitted camera")):
            ax[r + k, 0].set_ylabel(f"{L['name']}\n{lab}", fontsize=8.5, rotation=0, ha="right", va="center", labelpad=6)
        r += 3
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for s_ in a.spines.values():
            s_.set_visible(False)
    for j, q in enumerate(qs):
        ax[0, j].set_title(f"{q}%", fontsize=8.5, fontweight="normal", loc="center")
    fig.suptitle("Laser spots, real and simulated, at the same scale (columns: rank by how far the core is clipped)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, out, "fig1_real_and_simulated_spots")


def fig_rings(args, out):
    tg = json.load(open(os.path.join(args.results, "targets.json"), encoding="utf-8"))
    ck = json.load(open(os.path.join(args.results, "check.json"), encoding="utf-8"))["cameras"]
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 6.6), constrained_layout=True, sharex=True, sharey="row")
    for j, (ch, L) in enumerate(s2r.LASERS.items()):
        for name, sm, color, mk in (("real spots", tg[ch], REAL, "o"), ("simulated, as measured", ck["as measured"][ch]["summary"], ASM, "^"),
                                    ("simulated, fitted camera", ck["fitted"][ch]["summary"], FIT, "s")):
            for row, key, has in ((0, "log_profile", "has_profile"), (1, "log_k2", "has_k2")):
                q = np.array(sm[key], float)
                ok = np.array(sm[has]) >= 0.3
                ax[row, j].fill_between(MID[ok], 10 ** q[0][ok], 10 ** q[2][ok], color=color, alpha=0.16, lw=0)
                ax[row, j].plot(MID[ok], 10 ** q[1][ok], "-", color=color, lw=1.4)
                ax[row, j].plot(MID[ok], 10 ** q[1][ok], mk, color=color, mec="white", mew=0.8, label=name)
        ax[0, j].set_yscale("log")
        ax[1, j].set_yscale("log")
        ax[0, j].set_title("ab"[j] + f"  {L['name']} laser: brightness of each ring")
        ax[1, j].set_title("cd"[j] + f"  {L['name']} laser: speckle number K$^2$ of each ring")
        ax[1, j].set_xlabel("distance from the spot centre (beam radii)")
    ax[0, 0].set_ylabel("brightness (1 = the level at which a pixel clips)")
    ax[1, 0].set_ylabel("K$^2$ (one frame)")
    ax[0, 0].set_yticks([0.001, 0.01, 0.1, 1])
    ax[0, 0].set_yticklabels(["0.001", "0.01", "0.1", "1"])
    ax[1, 0].set_yticks([0.001, 0.01, 0.1, 1])
    ax[1, 0].set_yticklabels(["0.001", "0.01", "0.1", "1"])
    ax[0, 1].legend(loc="lower left", title="median; band: middle half")
    fig.suptitle("Ring by ring, no labels used: real spots against the simulation before and after the camera is fitted",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, out, "fig2_rings_real_and_fitted")


def fig_check(args, out):
    ck = json.load(open(os.path.join(args.results, "check.json"), encoding="utf-8"))
    ro = json.load(open(os.path.join(args.results, "readout.json"), encoding="utf-8"))
    first = ["fitted camera", "fitted camera without the glow"]
    cases = first + [c for c in ro["cases"] if c not in first]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 0.9 + 0.42 * len(cases)), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1, 1.5]})
    cams = [("as measured", "as measured (E06)"), ("fitted without a glow", "fitted, no glow"), ("fitted", "fitted camera")]
    y = np.arange(len(cams) + 1)[::-1].astype(float)
    for (ch, L), color, mk, dy in zip(s2r.LASERS.items(), (REAL, FIT), ("o", "s"), (0.14, -0.14)):
        v = [ck["cameras"][c][ch]["auc_real_against_simulated"] for c, _ in cams] + [ck["real_half_against_real_half"][ch]["mean"]]
        ax[0].plot(v, y + dy, mk, color=color, mec="white", mew=0.8, ms=7, label=f"{L['name']} laser")
        for vv, yy in zip(v, y + dy):
            ax[0].text(vv + 0.012, yy, f"{vv:.2f}", fontsize=8, va="center", color=INK)
    ax[0].axvline(0.5, color=MUTED, lw=1.0, ls=":")
    ax[0].text(0.505, y.max() + 0.5, "cannot tell", color=MUTED, fontsize=8, va="center")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([n for _, n in cams] + ["real against real (floor)"])
    ax[0].set_xlim(0.3, 1.08)
    ax[0].set_ylim(-0.6, len(y) - 0.2)
    ax[0].grid(axis="y", visible=False)
    ax[0].set_xlabel("area under the curve: real spot or simulated spot?")
    ax[0].set_title("a  Can simulated spots be told from real ones?")
    ax[0].legend(loc="lower right")
    y2 = np.arange(len(cases))[::-1].astype(float)
    for (ch, L), color, mk, dy in zip(s2r.LASERS.items(), (REAL, FIT), ("o", "s"), (0.14, -0.14)):
        v = np.array([ro["cases"][c][ch]["PM"]["balanced_accuracy"] for c in cases])
        ci = np.array([ro["cases"][c][ch]["PM"]["ci95"] for c in cases])
        ax[1].hlines(y2 + dy, ci[:, 0], ci[:, 1], color=color, lw=1.2)
        ax[1].plot(v, y2 + dy, mk, color=color, mec="white", mew=0.8, ms=7, label=f"{L['name']} laser")
    ax[1].axvline(ro["chance"], color=MUTED, lw=1.0, ls=":")
    ax[1].text(ro["chance"] + 0.008, y2.max() + 0.5, "chance", color=MUTED, fontsize=8, va="center")
    ax[1].set_yticks(y2)
    ax[1].set_yticklabels(cases)
    ax[1].set_xlim(0, 1.0)
    ax[1].set_ylim(-0.6, len(cases) - 0.2)
    ax[1].grid(axis="y", visible=False)
    ax[1].set_xlabel("balanced accuracy, 240 simulated objects, six classes, unseen scenes (bars: 95% interval)")
    ax[1].set_title("b  The readout in the fitted simulation, one thing changed at a time")
    ax[1].legend(loc="upper right")
    save(fig, out, "fig3_tell_apart_and_readout")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--e06", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--only", default="")
    a = p.parse_args()
    out = os.path.join(a.results, "figs")
    os.makedirs(out, exist_ok=True)
    for name, fn in (("gallery", fig_gallery), ("rings", fig_rings), ("check", fig_check)):
        if not a.only or a.only == name:
            fn(a, out)
