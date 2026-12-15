"""E11, steps 2 and 3: the tissue spots of tissue.py through the measured camera. Plan: lab notebook entry (al).

    python -P tissue_camera.py render --data ../../data/e08 --e08 ../../results/e08 --e10 ../../results/e10 --work ../../data/e11
    python -P tissue_camera.py test   --data ../../data/e08 --work ../../data/e11 --out ../../results/e11
    python -P tissue_camera.py paired --data ../../data/e08 --work ../../data/e11 --out ../../results/e11
    python -P tissue_camera.py figure --data ../../data/e08 --e08 ../../results/e08 --e10 ../../results/e10 --work ../../data/e11 --out ../../results/e11

render  every tissue on every real spot's place: the tissue's spot (diffusion theory, tissue.py) is laid on the real
        lasers-off photograph like the simulated objects of E08 and E10 (measured stray light, the exposure of the
        real spot there, the white-centre rule A5), and read by the ring analysis. A tissue is a population: each
        spot's absorption and scattering are drawn within about 20% of the tissue's values and its surface share
        between 0.05 and 0.20.
test    can the ring measurements tell two tissues apart in those frames?
paired  the same two tissues compared place by place (added after the test; not in the plan).
figure  the spots before the camera, their profiles, and what the camera makes of them.

The exposure of every frame is that of the real spot at its place: the frames of two tissues at one place have the
same clipped area. The test therefore asks about the shape of the spot, not about how much light a tissue returns.
"""
import argparse
import json
import os
import sys
import types
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("e08_hybrid_frames", "e10_white_centre"):
    sys.path.insert(0, os.path.join(HERE, "..", _p))
sys.path.insert(0, HERE)
import hybrid as hb  # noqa: E402
import tissue as ts  # noqa: E402
import white_centre as wc  # noqa: E402

BEAM_MM = 1.0                                           # assumed radius of the scanner's beams on the object
PAIRS = [("fruit flesh, firm", "fruit flesh, soft (watery)"), ("fruit flesh, firm", "fruit flesh, browned"),
         ("leaf, green", "leaf, yellowed (chlorotic)"), ("leaf, green", "leaf, water-soaked")]


def tissue_spot(name, ch, rng=None):
    """the spot of one sample of a tissue at the scanner's scale for laser ch, peak 1; with rng the sample's
    coefficients are drawn around the tissue's values"""
    t = ts.TISSUES[name]
    n = 26 if ch == "ch1" else 40
    mua, musp, surface = t["mua"], t["musp"], 0.10
    if rng is not None:
        mua, musp = mua * np.exp(rng.normal(0, 0.2)), musp * np.exp(rng.normal(0, 0.2))
        surface = rng.uniform(0.05, 0.20)
    img, _ = ts.spot(mua, musp, t["n"], t["thickness"], BEAM_MM, BEAM_MM / hb.LASERS[ch]["w"], n, surface)
    return img / img.max()


def setup(args, ch):
    P = hb.load_pack(args.data)
    rows = P["rows"]
    t = pd.read_csv(os.path.join(args.data, "real_spots.csv"))
    ns = types.SimpleNamespace(data=args.data, e08=args.e08, out=args.e10)
    A3, _ = wc.generators(ns, ch)
    spots = np.array([i for i, r in enumerate(rows) if r["ch"] == ch])
    cols = wc.donor_colours(t, rows, ch, spots, {h: A3[h]["colour"] for h in (0, 1)}, wc.core_levels(P, t))
    return P, rows, A3, spots, cols


def render(args):
    os.makedirs(args.work, exist_ok=True)
    feats = {}
    for ch in hb.LASERS:
        P, rows, A3, spots, cols = setup(args, ch)
        for k, name in enumerate(ts.TISSUES):
            K, Pf, C, A = [], [], [], []
            for j, i in enumerate(spots):
                rng = np.random.default_rng(50000 + 1000 * k + j)
                gen = dict(A3[rows[int(i)]["half"]], colour=cols[j])
                o = hb.hybrid(P, int(i), tissue_spot(name, ch, rng), gen, rng)
                K.append(o["k2"]); Pf.append(o["profile"]); C.append(o["clip_radius_eq_w"]); A.append(o["ambient_share"])
            feats[f"k2|{ch}|{name}"], feats[f"profile|{ch}|{name}"] = np.array(K), np.array(Pf)
            feats[f"clip|{ch}|{name}"], feats[f"ambient|{ch}|{name}"] = np.array(C), np.array(A)
            print(f"{hb.LASERS[ch]['name']} {name}: {len(spots)} frames", flush=True)
        feats[f"spots|{ch}"] = spots
    np.savez_compressed(os.path.join(args.work, "tissue_frames.npz"), **feats)


def test(args):
    P = hb.load_pack(args.data)
    obj = np.array([r["object"] for r in P["rows"]])
    F = np.load(os.path.join(args.work, "tissue_frames.npz"))
    res = {}
    for ch in hb.LASERS:
        g = obj[F[f"spots|{ch}"]]
        res[ch] = {}
        for a, b in PAIRS:
            X = [hb.s2r.table(F[f"k2|{ch}|{n}"], F[f"profile|{ch}|{n}"], F[f"clip|{ch}|{n}"], F[f"ambient|{ch}|{n}"]) for n in (a, b)]
            auc, runs = hb.tell_apart(X[0], g, X[1], g)
            # the same with the brightness of the rings alone, and how far apart the two tissues' rings are
            auc_p, _ = hb.tell_apart(X[0][:, :hb.NR], g, X[1][:, :hb.NR], g)
            with np.errstate(invalid="ignore"):
                gap = np.nanmedian(X[0][:, :hb.NR], 0) - np.nanmedian(X[1][:, :hb.NR], 0)
            res[ch][f"{a} | {b}"] = {"ring_table": auc, "runs": runs, "ring_brightness_alone": auc_p,
                                     "median_log10_ring_brightness_first_minus_second": [None if not np.isfinite(x) else float(x) for x in gap]}
            print(f"{hb.LASERS[ch]['name']}: {a} against {b}: {auc:.3f} (ring brightness alone {auc_p:.3f})", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "camera_test.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def paired(args):
    """Not in the plan (al); added after the test's numbers were seen, entry (an). Every tissue sits on the same real
    places, so two tissues can also be compared place by place: how much brighter are the rings of the first tissue
    at the same place, at how many places is it the brighter one, and how large is that gap next to the spread of
    one tissue's rings from place to place?"""
    F = np.load(os.path.join(args.work, "tissue_frames.npz"))

    def logp(ch, name):
        p = F[f"profile|{ch}|{name}"]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log10(np.where(p > 0, p, np.nan))

    num = lambda v: [None if not np.isfinite(x) else round(float(x), 4) for x in v]
    res = {}
    for ch in hb.LASERS:
        res[ch] = {}
        for a, b in PAIRS + [("fruit flesh, firm", "leaf, green")]:
            la, lb = logp(ch, a), logp(ch, b)
            d = la - lb
            n = np.isfinite(d).sum(0)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(d, 0)
                share = np.array([np.mean(d[np.isfinite(d[:, k]), k] > 0) if n[k] else np.nan for k in range(d.shape[1])])
                spread = np.nanstd(np.where(np.isfinite(d), la, np.nan), 0)
                place = np.nanmean(d, 1)                     # one number per place: the mean gap over its rings
            place = place[np.isfinite(place)]
            res[ch][f"{a} | {b}"] = {
                "places_with_a_ring_in_both": int(len(place)),
                "median_gap_log10": round(float(np.median(place)), 4),
                "share_of_places_where_the_first_is_brighter": round(float(np.mean(place > 0)), 4),
                "per_ring": {"places": [int(x) for x in n], "median_gap_log10": num(med),
                             "share_of_places_where_the_first_is_brighter": num(share),
                             "spread_of_the_first_over_places_log10": num(spread)}}
            ok = n >= 20
            print(f"{hb.LASERS[ch]['name']}: {a} minus {b}: median gap {np.median(place):+.3f} (log10), the first is brighter at "
                  f"{100 * np.mean(place > 0):.0f}% of {len(place)} places; per ring the gap is {np.nanmin(med[ok]):+.2f} to {np.nanmax(med[ok]):+.2f}, "
                  f"the spread of the first from place to place {np.nanmin(spread[ok]):.2f} to {np.nanmax(spread[ok]):.2f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "camera_paired.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def figure(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID_C = "#1f1f1e", "#6b6a66", "#e7e6e1"
    COL = {"fruit flesh, firm": "#2a78d6", "fruit flesh, soft (watery)": "#1baf7a", "fruit flesh, browned": "#8a5a2b",
           "leaf, green": "#2f7d32", "leaf, yellowed (chlorotic)": "#c9a227", "leaf, water-soaked": "#6b6a66", "leaf, dead and brown": "#b0563b"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "savefig.dpi": 220})
    figs = os.path.join(args.out, "figs")
    os.makedirs(figs, exist_ok=True)
    # 1. the spots before any camera: profiles for the two beams
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)
    for ax, beam, xmax, ttl, lab in ((axs[0], 1.0, 12.0, "a  Beam radius 1 mm (the scanner's)", 2.6),
                                     (axs[1], 0.15, 2.0, "b  Beam radius 0.15 mm (a close-up)", 0.56)):
        size = 2 * int(np.ceil(12 * xmax / beam)) + 24       # pixels of beam / 12: the field reaches a little beyond xmax
        for name, t in ts.TISSUES.items():
            img, _ = ts.spot(t["mua"], t["musp"], t["n"], t["thickness"], beam, beam / 12, size, 0.10, fine=2)
            c = img.shape[0] // 2
            prof = 0.5 * (img[c, c:] + img[c - 1, c:])
            x = (np.arange(len(prof)) + 0.5) * beam / 12
            y = prof / np.interp(0.0, x, prof)
            ax.plot(x, y, color=COL[name], lw=1.6, ls="-" if name.startswith("fruit") else (0, (5, 2)))
        g = np.linspace(0, xmax, 400)
        ax.plot(g, np.exp(-2 * g ** 2 / beam ** 2), color="#b9b8b2", lw=1.0)
        ax.text(lab, 1.4e-5, "the beam\nitself", fontsize=7.5, color=MUTED, va="bottom")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 2)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("distance from the centre of the spot (mm)")
        ax.set_title(ttl)
        ax.axvline(0.3 if beam == 1.0 else 0.02, color=MUTED, lw=0.7, ls=(0, (2, 2)))
        ax.text((0.3 if beam == 1.0 else 0.02) + 0.01 * xmax, 1.4e-5, "one\npixel", fontsize=7.5, color=MUTED, va="bottom")
    axs[0].set_ylabel("brightness of the spot (1 = centre)")
    handles = [plt.Line2D([0], [0], color=COL[n], lw=1.8, ls="-" if n.startswith("fruit") else (0, (5, 2))) for n in ts.TISSUES]
    fig.legend(handles, list(ts.TISSUES), loc="outside lower center", ncol=4, fontsize=8)
    fig.savefig(os.path.join(figs, "fig1_tissue_spots_before_the_camera.png"))
    plt.close(fig)
    # 2. what the scanner's camera makes of them: the same real places for every tissue
    ch = "ch1"
    P, rows, A3, spots, cols = setup(args, ch)
    order = np.argsort([rows[int(i)]["clip_radius_eq_w"] for i in spots])
    pick = [int(order[int(round(q * (len(order) - 1)))]) for q in (0.15, 0.4, 0.6, 0.8, 0.93)]
    names = ["fruit flesh, firm", "fruit flesh, soft (watery)", "fruit flesh, browned", "leaf, green", "leaf, yellowed (chlorotic)", "leaf, water-soaked"]
    hw = 20
    fig = plt.figure(figsize=(7.6, 9.6))
    gs = fig.add_gridspec(len(names) + 1, len(pick) + 1, width_ratios=[1.5] + [1] * len(pick), wspace=0.04, hspace=0.05, left=0.01, right=0.995, top=0.94, bottom=0.01)
    for r_, name in enumerate(["real spot at this place"] + names):
        ax = fig.add_subplot(gs[r_, 0])
        ax.axis("off")
        ax.text(0.97, 0.5, name.replace(" (", "\n("), ha="right", va="center", fontsize=8.5, transform=ax.transAxes)
        for c, j in enumerate(pick):
            i = int(spots[j])
            r = rows[i]
            if r_ == 0:
                im = P["on"][i]
            else:
                im, _ = hb.render(P, i, tissue_spot(name, ch), dict(A3[r["half"]], colour=cols[j]), np.random.default_rng(7))
            xi, yi = int(round(r["cx"])), int(round(r["cy"]))
            ax = fig.add_subplot(gs[r_, c + 1])
            ax.imshow(im[yi - hw:yi + hw + 1, xi - hw:xi + hw + 1], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.text(0.012, 0.978, "Simulated tissue spots as the scanner's camera would record them", fontsize=9.5, fontweight="bold", va="center")
    fig.text(0.012, 0.958, "First red laser. Each column is one real place, weakly to strongly exposed. Top row: the real spot there.",
             fontsize=8, color=MUTED, va="center")
    fig.savefig(os.path.join(figs, "fig2_tissue_spots_through_the_camera.png"))
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["render", "test", "paired", "figure"])
    p.add_argument("--data", required=True, help="E08's data folder")
    p.add_argument("--e08", help="E08's results folder")
    p.add_argument("--e10", help="E10's results folder")
    p.add_argument("--work", required=True)
    p.add_argument("--out")
    a_ = p.parse_args()
    {"render": render, "test": test, "paired": paired, "figure": figure}[a_.step](a_)
