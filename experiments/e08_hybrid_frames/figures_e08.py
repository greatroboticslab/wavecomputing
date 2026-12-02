"""Figures of E08.

    python -P figures_e08.py --data ../../data/e08 --cache ../../data/e07 --results ../../results/e08 --e07 ../../results/e07

fig1_real_and_hybrid_spots    in colour: a real spot, the hybrid at the same place of the same photograph (generator A3),
                              E07's laser light on the same photograph (A1), and the lasers-off photograph; chosen by
                              rank of the clipped radius, not by eye
fig2_measured_spot_shape      the average real spot against distance, next to the simulated materials before any camera;
                              and the average spot in two dimensions
fig3_real_against_generated   how well a classifier tells generated spots from real ones, generator by generator
fig4_readout_on_hybrids       the simulated classes read out from the hybrid frames: sets shaped like the real one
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
import hybrid as hb  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e7e6e1"
REAL, SIM, THIRD, REF = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "savefig.dpi": 220})
NAMES = {"A0": "E07: simulated scene\nand fitted camera", "A1": "A1: the same light\non the real photo",
         "A2": "A2: + surface pattern\nand colour", "A3": "A3: + stray light\nmeasured from real spots"}


def generators(args, ch):
    M = json.load(open(os.path.join(args.results, "make.json"), encoding="utf-8"))["lasers"][ch]["generators"]
    Kn = np.load(os.path.join(args.data, f"generators_{ch}.npz"))
    return {name: {h: dict(M[name][str(h)], h=Kn[f"{name}|{h}|h"]) for h in (0, 1)} for name in ("A1", "A2", "A3")}


def fig1(args, out):
    P = hb.load_pack(args.data)
    rows = P["rows"]
    sim_rows, arr = hb.s2r.load_cache(args.cache)
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    n_col, hw = 10, 24
    fig = plt.figure(figsize=(10.4, 9.0))
    gs = fig.add_gridspec(9, n_col + 1, width_ratios=[1.25] + [1] * n_col, height_ratios=[1, 1, 1, 1, 0.28, 1, 1, 1, 1],
                          wspace=0.04, hspace=0.04, left=0.01, right=0.995, top=0.955, bottom=0.01)
    labels = ["real spot", "hybrid (A3)", "E07's light on\nthe photo (A1)", "lasers off"]
    for b, ch in enumerate(hb.LASERS):
        gens = generators(args, ch)
        place = H[f"place|{ch}"]
        spots = sorted(set(place.tolist()), key=lambda i: rows[i]["clip_radius_eq_w"])
        pick = [spots[int(round(q * (len(spots) - 1)))] for q in np.linspace(0.04, 0.96, n_col)]
        r0 = 5 * b
        for k, lab in enumerate(labels):
            ax = fig.add_subplot(gs[r0 + k, 0])
            ax.axis("off")
            ax.text(0.98, 0.5, lab, ha="right", va="center", fontsize=8.5, transform=ax.transAxes)
        for c, i in enumerate(pick):
            r = rows[i]
            o = int(np.nonzero(place == i)[0][0])                      # the first simulated object dealt to this spot
            I = arr[f"I{hb.LASERS[ch]['bin']}"][o].astype(float)
            seed = 1000 * (1 + int(ch[-1])) + o
            f3, _ = hb.render(P, i, I, gens["A3"][r["half"]], np.random.default_rng(seed))
            f1, _ = hb.render(P, i, I, gens["A1"][r["half"]], np.random.default_rng(seed))
            xi, yi = int(round(r["cx"])), int(round(r["cy"]))
            for k, im in enumerate((P["on"][i], f3, f1, P["off"][i])):
                ax = fig.add_subplot(gs[r0 + k, c + 1])
                ax.imshow(im[yi - hw:yi + hw + 1, xi - hw:xi + hw + 1], interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
                if k == 0:
                    ax.set_title(f"{sim_rows[o]['class']}", fontsize=6.5, fontweight="normal", color=MUTED, loc="center", pad=2)
        fig.text(0.012, 0.975 - 0.5 * b * 0.985, f"{hb.LASERS[ch]['name'].capitalize()}: weakly exposed (left) to strongly exposed (right). "
                 "Above each column: the simulated class whose light the hybrid carries.", fontsize=9, fontweight="bold", va="center")
    fig.savefig(os.path.join(out, "fig1_real_and_hybrid_spots.png"))
    plt.close(fig)


def sim_profiles(cache, ch):
    """ring means of the simulated spots before any camera (speckle-free), per class, on K's radial grid"""
    sim_rows, arr = hb.s2r.load_cache(cache)
    w = hb.LASERS[ch]["w"]
    M = arr[f"M{hb.LASERS[ch]['bin']}"].astype(float)
    cls = np.array([r["class"] for r in sim_rows])
    out = {}
    for c in sorted(set(cls)):
        m = M[cls == c].mean(0)
        n = m.shape[0]
        pad = np.full((2 * hb.HC + 1, 2 * hb.HC + 1), np.nan)
        o = hb.HC - n // 2
        pad[o:o + n, o:o + n] = m
        out[c] = hb.ring_means(pad, w, rmax=0.5 * n / w)
    return out


def fig2(args, out):
    M = json.load(open(os.path.join(args.results, "measurements.json"), encoding="utf-8"))
    PB = json.load(open(os.path.join(args.results, "pattern_by_distance.json"), encoding="utf-8"))
    Kst = np.load(os.path.join(args.data, "stack.npz"))
    fig = plt.figure(figsize=(10.4, 6.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.3, 1])
    for j, ch in enumerate(hb.LASERS):
        w = hb.LASERS[ch]["w"]
        s = M["stack"][ch]
        ax = fig.add_subplot(gs[0, j])
        mid = np.array(s["all"]["ring_mid_w"])
        prof = np.array([np.nan if v is None else v for v in s["all"]["ring_mean"]])
        ref = float(np.interp(1.0, mid, prof))
        sp = sim_profiles(args.cache, ch)
        lo = np.nanmin([np.interp(mid, m, p / np.interp(1.0, m, p), right=np.nan) for m, p in sp.values()], 0)
        hi = np.nanmax([np.interp(mid, m, p / np.interp(1.0, m, p), right=np.nan) for m, p in sp.values()], 0)
        ok = np.isfinite(lo) & (mid >= 0.5)
        ax.fill_between(mid[ok], np.clip(lo[ok], 1e-6, None), hi[ok], color=SIM, alpha=0.28, lw=0)
        ax.plot(mid[ok], hi[ok], color=SIM, lw=1.2)
        ax.plot(mid[ok], np.clip(lo[ok], 1e-6, None), color=SIM, lw=1.2)
        good = np.isfinite(prof) & (prof > 0) & (mid >= 0.5)
        ax.plot(mid[good], prof[good] / ref, "o-", color=REAL, ms=3.2, lw=1.4, mec="white", mew=0.5)
        for h_ in ("half0", "half1"):
            ph = np.array([np.nan if v is None else v for v in s[h_]["ring_mean"]])
            g2 = np.isfinite(ph) & (ph > 0) & (mid >= 0.5)
            ax.plot(mid[g2], ph[g2] / float(np.interp(1.0, mid, ph)), color=REAL, lw=0.6, alpha=0.55)
        ax.axvspan(0.25, 3.5, color=REF, alpha=0.16, lw=0)
        ax.text(0.35, 9.0, "the analysis' rings", fontsize=7, color=MUTED, ha="left", va="center")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 20)
        ax.set_xlim(0, mid[good].max() + 0.3)
        ax.set_xlabel("distance from the spot centre (beam radii)")
        ax.set_ylabel("brightness (1 = at one beam radius)")
        ax.set_title(f"{'ab'[j]}  {hb.LASERS[ch]['name'].capitalize()}: the average real spot")
        x_lab = 0.72 * mid[good].max()
        ax.text(x_lab, float(np.interp(x_lab, mid[good], prof[good] / ref)) * 4.0, "real spots (stack of %d)" % s["all"]["spots"],
                color=REAL, fontsize=8, ha="center", va="bottom")
        ax.text(3.85 if j == 0 else 4.05, 4e-3, "simulated materials,\nbefore any camera", color=SIM, fontsize=8, ha="left", va="center")
        # the average spot in two dimensions
        ax2 = fig.add_subplot(gs[j, 2])
        K = Kst[f"{ch}|all"]
        n = K.shape[0]
        ext = (n // 2 + 0.5) / w
        im = ax2.imshow(np.log10(np.clip(np.nan_to_num(K, nan=1e-3), 3e-2, 30)), cmap="Blues", extent=(-ext, ext, ext, -ext), vmin=np.log10(3e-2), vmax=np.log10(30))
        for rr in (2, 4):
            ax2.add_patch(plt.Circle((0, 0), rr, fill=False, color=SIM, lw=0.8, ls=(0, (3, 2))))
        ax2.set_xlim(-6, 6)
        ax2.set_ylim(6, -6)
        ax2.grid(False)
        ax2.set_xlabel("beam radii")
        ax2.set_ylabel("beam radii")
        ax2.set_title(f"{'cd'[j]}  {hb.LASERS[ch]['name'].capitalize()}: the average spot")
        cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03, ticks=[-1, 0, 1])
        cb.ax.set_yticklabels(["0.1", "1", "10"])
        cb.set_label("brightness (1 = at 2 beam radii)", fontsize=7.5)
        cb.outline.set_visible(False)
    # does the light around the spot follow the surface's pattern? real spots against the two kinds of hybrid
    bands = [f"{a}-{b}" for a, b in PB["bands_w"]]
    xt = [f"{a:g} to {b:g}" for a, b in PB["bands_w"]]
    for j, ch in enumerate(hb.LASERS):
        ax = fig.add_subplot(gs[1, j])
        ax.set_axisbelow(True)
        d = PB["lasers"][ch]
        x = np.arange(len(bands))
        for key, col, lab, dy in (("hybrid_object", THIRD, "hybrids whose glow\nlies on the object", 0.045),
                                  ("hybrid_lens", SIM, "hybrids whose glow\nis made in the lens", 0.045)):
            v = [d[key][b]["slope"] for b in bands]
            ax.plot(x, v, "o-", color=col, lw=1.4, ms=5, mec="white", mew=0.8)
            ax.text(x[-1] + 0.1, v[-1], lab, color=col, fontsize=7.5, va="center", ha="left")
        v = np.array([d["real"][b]["slope"] for b in bands])
        ci = np.array([d["real"][b]["ci95"] for b in bands])
        ax.errorbar(x, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="o-", color=REAL, lw=1.6, ms=5.5, mec="white", mew=0.8, capsize=2.5, elinewidth=1.0, zorder=5)
        ax.text(x[-1] + 0.1, v[-1] - 0.11, "real spots", color=REAL, fontsize=7.5, va="center", ha="left")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(xt)
        ax.set_xlim(-0.3, len(bands) - 1 + 1.25)
        ax.set_ylim(-0.25, 0.85)
        ax.set_xlabel("distance from the spot centre (beam radii)")
        ax.set_ylabel("how much the laser light follows\nthe surface's pattern")
        ax.set_title(f"{'ef'[j]}  {hb.LASERS[ch]['name'].capitalize()}: is the glow on the object?")
        ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(out, "fig2_measured_spot_shape.png"))
    plt.close(fig)


def fig3(args, out):
    T = json.load(open(os.path.join(args.results, "tell_apart.json"), encoding="utf-8"))["lasers"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3), constrained_layout=True, sharey=True)
    for ax, ch in zip(axs, hb.LASERS):
        ax.set_axisbelow(True)
        g = T[ch]["generated"]
        fl = T[ch]["floor_real_half_against_real_half"]["rings"]
        ax.axhspan(fl["min"], fl["max"], color=REF, alpha=0.35, lw=0)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        xs = 1.3 * np.arange(4)
        for k, name in enumerate(("A0", "A1", "A2", "A3")):
            v = g[name]["rings"]
            ax.bar(xs[k], v - 0.5, bottom=0.5, width=0.62, color=SIM)         # bars measure the distance from "cannot tell"
            ax.text(xs[k], v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
            if "rings_and_ten_more" in g[name]:
                v2 = g[name]["rings_and_ten_more"]
                ax.plot(xs[k] + 0.4, v2, "D", color=THIRD, ms=6, mec="white", mew=0.8, zorder=5)
                ax.text(xs[k] + 0.52, v2, f"{v2:.2f}", ha="left", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(["E07:\nsimulated scene,\nfitted camera", "A1:\nsame light on\nthe real photo", "A2:\n+ surface\npattern, colour",
                            "A3:\n+ stray light from\nthe real spots"], fontsize=7)
        ax.set_ylim(0.15, 1.06)
        ax.set_xlim(-0.6, 6.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{hb.LASERS[ch]['name'].capitalize()}: real against generated spots")
        ax.text(6.45, fl["min"] + 0.012, "range of two halves\nof the real spots", fontsize=7.5, color=MUTED, ha="right", va="bottom")
        ax.text(6.45, 0.508, "cannot tell", fontsize=7.5, color=MUTED, ha="right", va="bottom")
    axs[0].set_ylabel("how well a classifier tells them apart\n(1 = always, 0.5 = not at all)")
    hb_ = axs[0].bar([np.nan], [np.nan], color=SIM)
    hd_, = axs[0].plot([np.nan], [np.nan], "D", color=THIRD, ms=6, mec="white", mew=0.8, ls="none")
    fig.legend([hb_, hd_], ["from the ring measurements (28 numbers per spot)", "with ten more numbers (shape, colour, surface pattern)"],
               loc="outside lower center", ncol=2, fontsize=8)
    fig.savefig(os.path.join(out, "fig3_real_against_generated.png"))
    plt.close(fig)


def fig4(args, out):
    R = json.load(open(os.path.join(args.results, "readout.json"), encoding="utf-8"))
    E7 = json.load(open(os.path.join(args.e07, "readout.json"), encoding="utf-8"))["cases"]["fitted camera"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.3), constrained_layout=True, sharex=True)
    for ax, ch in zip(axs, hb.LASERS):
        ax.set_axisbelow(True)
        rows = [("E07: simulated scene\nand fitted camera", E7[ch]["twin"]),
                ("A1: the same light\non the real photo", R["generators"]["A1"][ch]["twin"]),
                ("A3: hybrid with the\nmeasured stray light", R["generators"]["A3"][ch]["twin"])]
        real = R["real_values"][ch]
        for k, (lab, tw) in enumerate(rows):
            y = len(rows) - 1 - k
            ax.plot([tw["p05"], tw["p95"]], [y, y], color=SIM, lw=1.6, solid_capstyle="round")
            ax.plot([tw["p25"], tw["p75"]], [y, y], color=SIM, lw=5.5, solid_capstyle="butt")
            ax.plot(tw["median"], y, "o", color="white", ms=5.5, mec=SIM, mew=1.6, zorder=5)
            ax.text(tw["p95"] + 0.012, y, f"median {tw['median']:.2f}", va="center", fontsize=8)
        ax.axvline(0.2, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.axvline(real, color=REAL, lw=1.6)
        # the two labels go to opposite sides of their lines, so that they cannot collide when the lines are close
        ax.text(0.2 + (0.008 if real < 0.2 else -0.008), -0.78, "chance", fontsize=7.5, color=MUTED, ha="left" if real < 0.2 else "right", va="center")
        ax.text(real + 0.008, len(rows) - 0.42, f"our real photos: {real:.2f}", color=REAL, fontsize=8, ha="left", va="center")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
        ax.set_ylim(-1.0, len(rows) - 0.15)
        ax.set_xlim(0, 0.75)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("score of simulated sets shaped like ours (31 objects)")
        ax.set_title(f"{hb.LASERS[ch]['name'].capitalize()}: predicted for a set like ours")
    fig.savefig(os.path.join(out, "fig4_readout_on_hybrids.png"))
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--e07", required=True)
    p.add_argument("--only", default="")
    a = p.parse_args()
    out = os.path.join(a.results, "figs")
    os.makedirs(out, exist_ok=True)
    for name, fn in (("fig1", fig1), ("fig2", fig2), ("fig3", fig3), ("fig4", fig4)):
        if not a.only or name in a.only.split(","):
            fn(a, out)
            print("wrote", name)
