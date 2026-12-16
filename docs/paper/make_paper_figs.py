"""The figures of the paper, drawn at their printed size (7 inches wide) with type of 9 to 10.5 points.

    python -P make_paper_figs.py                      (writes paper_figs/; needs the caches in data/e06, e07, e08, e10)
    python -P make_paper_figs.py --only fig5,fig6
    python -P make_paper_figs.py --insets <json> --hub <folder> --out <folder outside the repository>

fig1_pipeline                  the whole pipeline in one diagram, with real and simulated examples
fig2_ring_measurement          one real laser spot with its rings, and the two numbers measured in every ring
fig3_real_against_twin         the material readout on the real photographs against simulated sets of the same shape
fig4_real_and_simulated_spots  real spots, simulated light on the same photograph, the lasers-off photograph
fig5_average_spot_and_glow     the average real spot against the simulated materials; does the glow follow the surface?
fig6_tissue_spots              the light-diffusion model's spot on fruit and leaf tissue, for two beam sizes
fig7_same_place                two simulated tissues at the same real place

The numbers behind every figure are the result files and caches of the experiments (E06, E08, E10, E11); nothing is
measured here. --insets names a private file that lists example photographs of the lab's data hub (fruit, leaf and
vegetable under a laser pointer) to set into fig6 and fig7. Those photographs are private: a figure that contains
them must not be written into this repository, so --insets requires --out. Without --insets the figures have no
photographs.
"""
import argparse
import json
import os
import sys
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
for _p in ("e08_hybrid_frames", "e10_white_centre", "e11_tissue_sim"):
    sys.path.insert(0, os.path.join(ROOT, "experiments", _p))
import hybrid as hb  # noqa: E402
import tissue as ts  # noqa: E402
import tissue_camera as tc  # noqa: E402
import white_centre as wc  # noqa: E402

DATA = lambda *p: os.path.join(ROOT, "data", *p)
RES = lambda *p: os.path.join(ROOT, "results", *p)
W = 7.0                                                  # inches; the figures are set at the width of the text
INK, MUTED, GRID, PANEL = "#1f1f1e", "#6b6a66", "#e7e6e1", "#f4f3ef"
REAL, SIM, THIRD, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#dcdbd5"
BROWN = "#9c5a1e"
TISSUE_COL = {"fruit flesh, firm": REAL, "fruit flesh, soft (watery)": THIRD, "fruit flesh, browned": BROWN,
              "leaf, green": "#2f7d32", "leaf, yellowed (chlorotic)": "#c9a227", "leaf, water-soaked": MUTED,
              "leaf, dead and brown": "#b0563b"}
TISSUE_LABEL = {"fruit flesh, firm": "fruit, firm", "fruit flesh, soft (watery)": "fruit, soft", "fruit flesh, browned": "fruit, browned",
                "leaf, green": "leaf, green", "leaf, yellowed (chlorotic)": "leaf, yellowed", "leaf, water-soaked": "leaf, water-soaked",
                "leaf, dead and brown": "leaf, dead"}
SMALL, BASE, TITLE = 9.5, 10.0, 10.5
plt.rcParams.update({"font.size": BASE, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.labelsize": BASE,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": SMALL, "axes.titlesize": TITLE, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "savefig.dpi": 300, "lines.linewidth": 1.8})
LASER_NAME = {"ch1": "First red laser", "ch2": "Second red laser"}
_CACHE = {}


def pack():
    """the real spots' cuts (laser on, 940 nm, lasers off), their table, and what the hybrid frames need"""
    if not _CACHE:
        P = hb.load_pack(DATA("e08"))
        t = pd.read_csv(DATA("e08", "real_spots.csv"))
        H = np.load(DATA("e08", "hybrids.npz"))
        sim_rows, arr = hb.s2r.load_cache(DATA("e07"))
        ns = types.SimpleNamespace(data=DATA("e08"), e08=RES("e08"), out=RES("e10"))
        levels = wc.core_levels(P, t)
        gen = {}
        for ch in hb.LASERS:
            A3, _ = wc.generators(ns, ch)
            place = H[f"place|{ch}"]
            cols = wc.donor_colours(t, P["rows"], ch, place, {h: A3[h]["colour"] for h in (0, 1)}, levels)
            gen[ch] = dict(A3=A3, place=place, cols=cols)
        _CACHE.update(P=P, t=t, arr=arr, gen=gen)
    return _CACHE


def hybrid_at(ch, i):
    """the hybrid frame (white-centre rule) at real spot i, and the index of the simulated object laid on it"""
    c = pack()
    g, r = c["gen"][ch], c["P"]["rows"][i]
    o = int(np.nonzero(g["place"] == i)[0][0])
    I = c["arr"][f"I{hb.LASERS[ch]['bin']}"][o].astype(float)
    f, _ = hb.render(c["P"], i, I, dict(g["A3"][r["half"]], colour=g["cols"][o]), np.random.default_rng(1000 * (1 + int(ch[-1])) + o))
    return f, o


def ranked(ch, quantiles):
    """real spots of one laser by rank of the saturated radius (never by eye)"""
    c = pack()
    rows = c["P"]["rows"]
    spots = sorted(set(c["gen"][ch]["place"].tolist()), key=lambda i: rows[i]["clip_radius_eq_w"])
    return [spots[int(round(q * (len(spots) - 1)))] for q in quantiles]


def cut(im, r, hw):
    xi, yi = int(round(r["cx"])), int(round(r["cy"]))
    return im[yi - hw:yi + hw + 1, xi - hw:xi + hw + 1]


def centre(im, hw):
    n = im.shape[0] // 2
    return im[n - hw:n + hw, n - hw:n + hw]


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def load_insets(args):
    """example photographs of the data hub (private), cut around the laser spot; {} without --insets"""
    if not args.insets:
        return {}
    from PIL import Image
    out = {}
    for key, d in json.load(open(args.insets, encoding="utf-8")).items():
        im = Image.open(os.path.join(args.hub, d["file"])).convert("RGB")
        h = int(min(d["half"], d["cx"], d["cy"], im.size[0] - d["cx"], im.size[1] - d["cy"]))
        out[key] = dict(image=np.asarray(im.crop((int(d["cx"] - h), int(d["cy"] - h), int(d["cx"] + h), int(d["cy"] + h)))), label=d["label"])
    return out


def photo(fig, rect, inset, edge=MUTED):
    ax = fig.add_axes(rect)
    ax.imshow(inset["image"], interpolation="lanczos")
    bare(ax)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(edge)
        s.set_linewidth(0.9)
    return ax


# ---------------------------------------------------------------------------------------------------------------------
def fig1(args, out):
    """the pipeline in one diagram, with a real and a simulated example wherever a stage has a picture"""
    c = pack()
    P, rows = c["P"], c["P"]["rows"]
    ch = "ch2"
    i = ranked(ch, [0.45])[0]
    r = rows[i]
    f, o = hybrid_at(ch, i)
    speckle = c["arr"]["I4"][o].astype(float)
    tissue = tc.tissue_spot("fruit flesh, firm", ch)
    hw, H = 22, 5.0
    k = W / H
    LH = 0.0365                                          # one line of text as a share of the figure's height
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    def box(x, y, w, h, title, fc=PANEL, ec=MUTED, tcol=INK):
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=0.9, zorder=1))
        bg.text(x + 0.012, y + h - 0.018, title, fontsize=BASE, fontweight="bold", va="top", color=tcol, zorder=3)

    def lines(x, y, text, col=INK, size=SMALL, ha="left"):
        for n, s in enumerate(text):
            bg.text(x, y - LH * n, s, fontsize=size, va="top", ha=ha, color=col, zorder=3)

    def tile(x, y, s, im, cmap=None, vmax=None, label=None):
        a = fig.add_axes([x, y, s, s * k])
        a.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=vmax, interpolation="nearest")
        bare(a)
        if label:
            bg.text(x + 0.5 * s, y + s * k + 0.008, label, fontsize=SMALL - 0.5, ha="center", va="bottom", color=MUTED, zorder=3)
        return a

    def arrow(p, q, col=INK, rad=0.0):
        bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.4, color=col,
                                     connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0))

    y1, h1 = 0.655, 0.335
    box(0.005, y1, 0.20, h1, "1  The object")
    lines(0.017, y1 + h1 - 0.068, ["a few optical", "numbers for a", "lab material", "or for a plant", "tissue"])
    box(0.23, y1, 0.335, h1, "2  Light in the object")
    s = 0.125
    lines(0.245, y1 + h1 - 0.068, ["wave simulation", "(lab materials)"])
    lines(0.415, y1 + h1 - 0.068, ["light diffusion", "(plant tissue)"])
    tile(0.245, y1 + 0.014, s, centre(speckle, 30) ** 0.45, "gray")
    tile(0.415, y1 + 0.014, s, centre(tissue, 13) ** 0.35, "gray")
    box(0.59, y1, 0.405, h1, "3  The camera")
    lines(0.602, y1 + h1 - 0.068, ["simulated light on", "a real lasers-off", "photograph: real", "exposure, stray light,", "colours, white", "centre, JPEG"])
    tile(0.862, y1 + 0.014, s, cut(f, r, hw), label="simulated")
    arrow((0.205, y1 + 0.5 * h1), (0.23, y1 + 0.5 * h1))
    arrow((0.565, y1 + 0.5 * h1), (0.59, y1 + 0.5 * h1))

    y2, h2 = 0.335, 0.285
    box(0.005, y2, 0.42, h2, "Real photographs", fc="#eaf2fc", ec=REAL, tcol=REAL)
    lines(0.017, y2 + h2 - 0.068, ["of the scanner:", "laser on and", "lasers off"])
    s2 = 0.12
    tile(0.165, y2 + 0.014, s2, cut(P["on"][i], r, hw), label="laser on")
    tile(0.297, y2 + 0.014, s2, cut(P["off"][i], r, hw), label="lasers off")
    arrow((0.425, y2 + 0.70 * h2), (0.70, y1), col=REAL, rad=-0.22)
    lines(0.50, y2 + 0.52 * h2, ["scene, exposure,", "stray light, colours:", "measured, no labels"], col=REAL)

    y3, h3 = 0.012, 0.25
    box(0.20, y3, 0.39, h3, "4  Ring measurements")
    lines(0.212, y3 + h3 - 0.068, ["13 rings around the", "spot: brightness and", "speckle in every ring"])
    a = tile(0.458, y3 + 0.014, s2, cut(P["on"][i][..., 0], r, hw), "gray", 255)
    for rad in (1, 2, 3):
        a.add_patch(Circle((hw + (r["cx"] - round(r["cx"])), hw + (r["cy"] - round(r["cy"]))), rad * r["w"], fill=False, color=SIM, lw=1.0))
    box(0.615, y3, 0.38, h3, "5  Tests")
    lines(0.627, y3 + h3 - 0.068, ["name the material or tissue", "of objects never seen;", "tell simulated from real", "(0.5 = cannot tell)"])
    arrow((0.59, y3 + 0.5 * h3), (0.615, y3 + 0.5 * h3))
    arrow((0.26, y2), (0.30, y3 + h3), col=REAL, rad=0.0)
    lines(0.245, y2 - 0.022, ["real"], col=REAL, ha="right")
    arrow((0.93, y1), (0.52, y3 + h3), col=SIM, rad=-0.30)
    lines(0.885, 0.405, ["simulated"], col=SIM)
    fig.savefig(os.path.join(out, "fig1_pipeline.png"))
    plt.close(fig)


def fig2(args, out):
    """one real spot with its rings; ring brightness; ring speckle (the spot and the numbers of the weekly note)"""
    c = pack()
    P, rows = c["P"], c["P"]["rows"]
    ch = "ch2"
    sp = pd.read_csv(DATA("e06", "spots_corrected_radii.csv"))
    z = np.load(DATA("e06", "rings_real_corrected_radii.npz"))
    g = sp[(sp["ch"] == ch) & sp["usable"].astype(bool)].sort_values("clip_radius_eq_w").reset_index(drop=True)
    s = g.iloc[int(round(0.08 * (len(g) - 1)))]
    i = [n for n, r in enumerate(rows) if r["scan_id"] == s["scan_id"] and r["ch"] == ch][0]
    r = rows[i]
    w = float(r["w"])
    hw = int(round(4.2 * w))
    crop = cut(P["on"][i][..., 0], r, hw)
    n = list(z["scan_id"]).index(s["scan_id"])
    prof, k2 = z[f"profile|{ch}|own"][n], z[f"k2|{ch}|own"][n]
    mid = 0.5 * (z["edges_w"][1:] + z["edges_w"][:-1])
    clip = (240 / 255) ** 2.2
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.8), constrained_layout=True, gridspec_kw={"width_ratios": [0.95, 1, 1]})
    e = (hw + 0.5) / w
    ax[0].imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=(-e, e, e, -e))
    for rad in hb.ap.EDGES_W[3::4]:
        ax[0].add_patch(Circle(((r["cx"] - round(r["cx"])) / w, (r["cy"] - round(r["cy"])) / w), rad, fill=False, color=SIM, lw=1.1))
    ax[0].annotate("saturated\ncore", xy=(0.1, -0.15), xytext=(-3.9, -3.9), color="white", fontsize=SMALL, va="top",
                   arrowprops=dict(arrowstyle="-", color="white", lw=0.9, shrinkA=2, shrinkB=1))
    ax[0].annotate("glow", xy=(1.3, 1.2), xytext=(1.9, 3.9), color="white", fontsize=SMALL, va="bottom",
                   arrowprops=dict(arrowstyle="-", color="white", lw=0.9, shrinkA=2, shrinkB=1))
    ax[0].set_xlabel("beam radii")
    ax[0].set_ylabel("beam radii")
    ax[0].set_xticks([-4, -2, 0, 2, 4])
    ax[0].set_yticks([-4, -2, 0, 2, 4])
    ax[0].grid(False)
    ax[0].set_anchor("N")
    ax[0].set_title("a  A real spot")
    for a, y, ttl, lab, ticks in ((ax[1], prof / clip, "b  Ring brightness", "laser light in the ring", [0.05, 0.1, 0.2, 0.4]),
                                  (ax[2], k2, "c  Ring speckle", "speckle $K^2$ in the ring", [0.02, 0.05, 0.1])):
        ok = np.isfinite(y) & (y > 0)
        a.plot(mid[ok], y[ok], "o-", color=REAL, mec="white", mew=0.9, ms=6)
        a.set_yscale("log")
        a.set_xlim(0, 3.6)
        a.set_xticks([0, 1, 2, 3])
        a.set_xlabel("distance (beam radii)")
        a.set_ylabel(lab)
        a.set_yticks(ticks)
        a.set_yticklabels([f"{v:g}" for v in ticks])
        a.minorticks_off()
        a.set_title(ttl)
    fig.savefig(os.path.join(out, "fig2_ring_measurement.png"))
    plt.close(fig)


def fig3(args, out):
    """the readout on the real photographs, with shuffled labels, and on simulated sets of the same shape"""
    S = json.load(open(RES("e06", "summary.json"), encoding="utf-8"))["primary"]
    names = ["first red laser", "second red laser", "three lasers\ntogether"]
    fig, ax = plt.subplots(figsize=(W, 2.7), constrained_layout=True)
    for n, p in enumerate(S[:3]):
        y = 2 - n
        if p.get("twin"):
            tw = p["twin"]
            ax.plot([tw["p05"], tw["p95"]], [y + 0.22, y + 0.22], color=SIM, lw=9, alpha=0.32, solid_capstyle="butt")
            ax.plot([tw["median"]], [y + 0.22], "s", color=SIM, ms=7)
            ax.text(tw["median"], y + 0.40, f"{tw['median']:.2f}", color=SIM, fontsize=SMALL, ha="center", va="bottom")
        ax.plot([p["shuffled_mean"], p["shuffled_95th"]], [y - 0.24, y - 0.24], color=MUTED, lw=1.4)
        ax.plot([p["shuffled_mean"]], [y - 0.24], "o", color=MUTED, ms=5.5)
        v = p["object_balanced_accuracy"]
        ax.plot([v], [y], "o", color=REAL, ms=9, mec="white", mew=1.0, zorder=5)
        left = v < 0.20
        ax.text(v + (-0.02 if left else 0.02), y, f"{v:.2f}", color=REAL, fontsize=BASE, fontweight="bold", va="center", ha="right" if left else "left")
    ax.axvline(0.20, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.text(0.207, 2.78, "chance", fontsize=SMALL, color=INK, va="center")
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(names, fontsize=BASE)
    ax.set_ylim(-0.75, 3.0)
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("score (accuracy averaged over the five materials; objects never seen in training)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([0], [0], marker="o", color=REAL, ms=9, mec="white", lw=0),
               plt.Line2D([0], [0], marker="o", color=MUTED, ms=5.5, lw=1.4),
               plt.Line2D([0], [0], marker="s", color=SIM, ms=7, lw=7, alpha=0.6)]
    ax.legend(handles, ["real photographs", "labels shuffled (mean to 95th percentile)", "simulated sets of the same size\nand shape (5th to 95th percentile)"],
              loc="lower right", bbox_to_anchor=(1.0, -0.02), handlelength=1.6, labelspacing=0.5)
    fig.savefig(os.path.join(out, "fig3_real_against_twin.png"))
    plt.close(fig)


def fig4(args, out):
    """real spot, simulated light on the same photograph, lasers-off photograph; by rank of exposure"""
    c = pack()
    P, rows = c["P"], c["P"]["rows"]
    n_col, hw = 7, 24
    labels = ["real", "simulated", "lasers off"]
    fig = plt.figure(figsize=(W, 6.05))
    gs = fig.add_gridspec(8, n_col + 1, width_ratios=[1.05] + [1] * n_col, height_ratios=[0.26, 1, 1, 1, 0.26, 1, 1, 1],
                          wspace=0.05, hspace=0.05, left=0.005, right=0.995, top=0.995, bottom=0.005)
    for b, ch in enumerate(hb.LASERS):
        r0 = 4 * b
        ax = fig.add_subplot(gs[r0, :])
        ax.axis("off")
        ax.text(0.0, 0.5, f"{LASER_NAME[ch]}: weakly exposed (left) to strongly exposed (right)", fontsize=TITLE, fontweight="bold", va="center", transform=ax.transAxes)
        for n, lab in enumerate(labels):
            ax = fig.add_subplot(gs[r0 + 1 + n, 0])
            ax.axis("off")
            ax.text(0.96, 0.5, lab, ha="right", va="center", fontsize=BASE, transform=ax.transAxes)
        for col, i in enumerate(ranked(ch, np.linspace(0.05, 0.95, n_col))):
            r = rows[i]
            f, _ = hybrid_at(ch, i)
            for n, im in enumerate((P["on"][i], f, P["off"][i])):
                ax = fig.add_subplot(gs[r0 + 1 + n, col + 1])
                ax.imshow(cut(im, r, hw), interpolation="nearest")
                bare(ax)
    fig.savefig(os.path.join(out, "fig4_real_and_simulated_spots.png"))
    plt.close(fig)


def fig5(args, out):
    """the average real spot against the simulated materials; how much the light follows the surface's pattern"""
    import figures_e08 as fg
    M = json.load(open(RES("e08", "measurements.json"), encoding="utf-8"))
    PB = json.load(open(RES("e08", "pattern_by_distance.json"), encoding="utf-8"))
    fig, axs = plt.subplots(2, 2, figsize=(W, 6.0), constrained_layout=True)
    for j, ch in enumerate(hb.LASERS):
        ax = axs[0, j]
        s = M["stack"][ch]
        mid = np.array(s["all"]["ring_mid_w"])
        prof = np.array([np.nan if v is None else v for v in s["all"]["ring_mean"]])
        ref = float(np.interp(1.0, mid, prof))
        sp = fg.sim_profiles(DATA("e07"), ch)
        norm = [np.interp(mid, m, p / np.interp(1.0, m, p), right=np.nan) for m, p in sp.values()]
        lo, hi = np.nanmin(norm, 0), np.nanmax(norm, 0)
        ok = np.isfinite(lo) & (mid >= 0.5)
        ax.fill_between(mid[ok], np.clip(lo[ok], 1e-6, None), hi[ok], color=SIM, alpha=0.28, lw=0)
        ax.plot(mid[ok], hi[ok], color=SIM, lw=1.3)
        ax.plot(mid[ok], np.clip(lo[ok], 1e-6, None), color=SIM, lw=1.3)
        good = np.isfinite(prof) & (prof > 0) & (mid >= 0.5)
        ax.plot(mid[good], prof[good] / ref, "o-", color=REAL, ms=4, mec="white", mew=0.5)
        xmax = mid[good].max() + 0.3
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 20)
        ax.set_xlim(0, xmax)
        ax.yaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("distance from the centre (beam radii)")
        if j == 0:
            ax.set_ylabel("brightness of the average spot\n(1 = at one beam radius)")
        ax.set_title(f"{'ab'[j]}  {LASER_NAME[ch]}")
        x_lab = 0.66 * xmax
        ax.text(x_lab, float(np.interp(x_lab, mid[good], prof[good] / ref)) * 2.6, f"real spots\n(average of {s['all']['spots']})",
                color=REAL, fontsize=SMALL, ha="center", va="bottom")
        ax.text(0.98 * xmax, 1.25e-4, "simulated materials,\nbefore any camera", color=SIM, fontsize=SMALL, ha="right", va="bottom")
    bands = [f"{a}-{b}" for a, b in PB["bands_w"]]
    xt = [f"{a:g} to {b:g}" for a, b in PB["bands_w"]]
    for j, ch in enumerate(hb.LASERS):
        ax = axs[1, j]
        ax.set_axisbelow(True)
        d = PB["lasers"][ch]
        x = np.arange(len(bands))
        for key, col in (("hybrid_object", THIRD), ("hybrid_lens", SIM)):
            ax.plot(x, [d[key][b]["slope"] for b in bands], "o-", color=col, ms=6, mec="white", mew=0.9)
        v = np.array([d["real"][b]["slope"] for b in bands])
        ci = np.array([d["real"][b]["ci95"] for b in bands])
        ax.errorbar(x, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="o-", color=REAL, lw=1.8, ms=6.5, mec="white", mew=0.9, capsize=3, elinewidth=1.1, zorder=5)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(xt)
        ax.set_xlim(-0.35, len(bands) - 1 + 0.35)
        ax.set_ylim(-0.25, 0.85)
        ax.set_xlabel("distance from the centre (beam radii)")
        if j == 0:
            ax.set_ylabel("how much the laser light\nfollows the surface's pattern")
        ax.set_title(f"{'cd'[j]}  {LASER_NAME[ch]}")
        ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([0], [0], marker="o", color=REAL, ms=6.5, mec="white"), plt.Line2D([0], [0], marker="o", color=SIM, ms=6, mec="white"),
               plt.Line2D([0], [0], marker="o", color=THIRD, ms=6, mec="white")]
    fig.legend(handles, ["real spots (95% interval)", "simulated: glow made in the lens", "simulated: glow lies on the object"],
               loc="outside lower center", ncol=2, columnspacing=1.5, handlelength=1.6)
    fig.savefig(os.path.join(out, "fig5_average_spot_and_glow.png"))
    plt.close(fig)


def fig6(args, out):
    """the spot of the light-diffusion model on fruit and leaf tissue, for the scanner's beam and for a close-up"""
    ins = load_insets(args)
    H = 4.2
    fig, axs = plt.subplots(1, 2, figsize=(W, H), constrained_layout=True)
    for ax, beam, xmax, ttl, px in ((axs[0], 1.0, 12.0, "a  Beam radius 1 mm (scanner)", 0.3),
                                    (axs[1], 0.15, 2.0, "b  Beam radius 0.15 mm (close-up)", 0.02)):
        size = 2 * int(np.ceil(12 * xmax / beam)) + 24
        for name, t in ts.TISSUES.items():
            img, _ = ts.spot(t["mua"], t["musp"], t["n"], t["thickness"], beam, beam / 12, size, 0.10, fine=2)
            c = img.shape[0] // 2
            prof = 0.5 * (img[c, c:] + img[c - 1, c:])
            x = (np.arange(len(prof)) + 0.5) * beam / 12
            ax.plot(x, prof / np.interp(0.0, x, prof), color=TISSUE_COL[name], lw=2.0, ls="-" if name.startswith("fruit") else (0, (5, 2)))
        g = np.linspace(0, xmax, 400)
        ax.plot(g, np.exp(-2 * g ** 2 / beam ** 2), color="#b9b8b2", lw=1.2)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 2)
        ax.set_xlim(0, xmax)
        ax.yaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("distance from the spot centre (mm)")
        ax.set_title(ttl)
        ax.axvline(px, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.text(px + 0.012 * xmax, 1.3e-5, "one\npixel", fontsize=SMALL - 0.5, color=MUTED, va="bottom")
    axs[0].set_ylabel("brightness of the spot (1 = centre)")
    handles = [plt.Line2D([0], [0], color=TISSUE_COL[n], lw=2.0, ls="-" if n.startswith("fruit") else (0, (5, 2))) for n in ts.TISSUES]
    handles.append(plt.Line2D([0], [0], color="#b9b8b2", lw=1.2))
    fig.legend(handles, [TISSUE_LABEL[n] for n in ts.TISSUES] + ["the beam itself"], loc="outside lower center", ncol=4)
    if ins:
        fig.canvas.draw()
        for ax, key, x0 in ((axs[0], "leaf", 0.36), (axs[0], "fruit", 0.69), (axs[1], "bulky", 0.69)):
            if key not in ins:
                continue
            b = ax.get_position()
            side = 0.29 * b.width
            rect = [b.x0 + x0 * b.width, b.y1 - side * W / H - 0.012, side, side * W / H]
            photo(fig, rect, ins[key])
            fig.text(rect[0] + 0.5 * side, rect[1] - 0.012, ins[key]["label"], fontsize=SMALL - 0.5, ha="center", va="top", color=INK, linespacing=1.05)
    fig.savefig(os.path.join(out, "fig6_tissue_spots.png"))
    plt.close(fig)


def fig7(args, out):
    """two simulated tissues at the same real place: changed over healthy, ring by ring"""
    ins = load_insets(args)
    Pj = json.load(open(RES("e11", "camera_paired.json"), encoding="utf-8"))
    edges = np.round(np.arange(0.25, 3.51, 0.25), 2)
    mid_all = 0.5 * (edges[1:] + edges[:-1])
    pairs = {"browned": "fruit flesh, firm | fruit flesh, browned", "soft": "fruit flesh, firm | fruit flesh, soft (watery)",
             "yellowed": "leaf, green | leaf, yellowed (chlorotic)", "soaked": "leaf, green | leaf, water-soaked"}

    def series(d, key):
        r = d[key]["per_ring"]
        ok = np.array([n >= 20 for n in r["places"]])
        gap = np.array([np.nan if v is None else v for v in r["median_gap_log10"]])
        spread = np.array([np.nan if v is None else v for v in r["spread_of_the_first_over_places_log10"]])
        return mid_all[ok], 10 ** (-gap[ok]), spread[ok]

    H = 4.0
    fig, axs = plt.subplots(1, 2, figsize=(W, H), sharey=True, constrained_layout=True)
    for ax, ch in zip(axs, ("ch1", "ch2")):
        x, _, s = series(Pj[ch], pairs["browned"])
        ax.fill_between(x, 10 ** (-s), 10 ** s, color=BAND, lw=0, zorder=1)
        ax.plot([0, 3.6], [1.0, 1.0], color=MUTED, lw=0.9, zorder=2)
        ax.axvspan(0, x[0] - 0.125, color=PANEL, lw=0, zorder=0)
        ax.text(0.5 * (x[0] - 0.125), 0.345, "lost in the\nsaturated\ncentre", ha="center", va="bottom", fontsize=SMALL - 0.5, color=MUTED)
        for name, col, ls, lw, ms in (("yellowed", MUTED, (0, (4, 2)), 1.3, 0), ("soaked", MUTED, (0, (1, 2)), 1.3, 0),
                                      ("soft", THIRD, "-", 2.2, 6), ("browned", BROWN, "-", 2.2, 6)):
            xx, ratio, _ = series(Pj[ch], pairs[name])
            ax.plot(xx, ratio, color=col, ls=ls, lw=lw, marker="o" if ms else None, ms=ms, mec="white", mew=1.0, zorder=3 + (ms > 0))
        ax.set_yscale("log")
        ax.set_ylim(0.33, 3.0)
        ax.set_xlim(0, 3.6)
        ax.yaxis.set_major_locator(FixedLocator([0.4, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.xaxis.set_major_locator(FixedLocator([0, 1, 2, 3]))
        ax.set_xlabel("distance from the spot centre (beam radii)")
        ax.set_title(f"{'ab'[ch == 'ch2']}  {LASER_NAME[ch]}")
    axs[0].set_ylabel("ring brightness: changed tissue\nover healthy tissue, same place")
    handles = [plt.Line2D([0], [0], color=BROWN, lw=2.2, marker="o", ms=6, mec="white"), plt.Line2D([0], [0], color=THIRD, lw=2.2, marker="o", ms=6, mec="white"),
               Patch(color=BAND, lw=0),
               plt.Line2D([0], [0], color=MUTED, lw=1.3, ls=(0, (4, 2))), plt.Line2D([0], [0], color=MUTED, lw=1.3, ls=(0, (1, 2)))]
    fig.legend(handles, ["browned fruit / firm fruit", "soft fruit / firm fruit", "one tissue, place to place (1 s.d.)",
                         "yellowed leaf / green leaf", "water-soaked leaf / green leaf"], loc="outside lower center", ncol=2, columnspacing=1.5)
    if ins:
        fig.canvas.draw()
        b = axs[0].get_position()
        side = 0.25 * b.width
        for key, yy in (("fruit", 0.69), ("leaf", 0.205)):
            if key in ins:
                rect = [b.x0 + 0.045 * b.width, b.y0 + yy * b.height, side, side * W / H]
                photo(fig, rect, ins[key])
                fig.text(rect[0] + side + 0.008, rect[1] + 0.5 * side * W / H, {"fruit": "fruit\npairs", "leaf": "leaf\npairs"}[key],
                         fontsize=SMALL - 0.5, va="center", color=INK, linespacing=1.05)
    fig.savefig(os.path.join(out, "fig7_same_place.png"))
    plt.close(fig)


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default=",".join(FIGS), help="comma-separated figures to draw")
    p.add_argument("--out", default=os.path.join(HERE, "paper_figs"))
    p.add_argument("--insets", help="private JSON: example photographs of the data hub for fig6 and fig7")
    p.add_argument("--hub", help="folder of the data hub's photographs (private)")
    a_ = p.parse_args()
    if a_.insets:
        inside = os.path.abspath(a_.out).lower().startswith(os.path.abspath(ROOT).lower())
        assert not inside, "figures with the data hub's photographs must not be written into the repository: give --out outside it"
        assert a_.hub, "--insets needs --hub"
    os.makedirs(a_.out, exist_ok=True)
    for name in a_.only.split(","):
        FIGS[name.strip()](a_, a_.out)
        print("wrote", name.strip())
