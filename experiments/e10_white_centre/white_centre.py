"""E10: the white centre. Plan: lab notebook entry (aj).

    python -P white_centre.py response --data ../../data/e08 --out ../../results/e10 --work ../../data/e10
    python -P white_centre.py fit      --data ../../data/e08 --cache ../../data/e07 --e08 ../../results/e08 --out ../../results/e10 --work ../../data/e10
    python -P white_centre.py make     --data ../../data/e08 --cache ../../data/e07 --e08 ../../results/e08 --out ../../results/e10 --work ../../data/e10
    python -P white_centre.py test     --data ../../data/e08 --out ../../results/e10 --work ../../data/e10
    python -P white_centre.py figure   --data ../../data/e08 --cache ../../data/e07 --e08 ../../results/e08 --out ../../results/e10 --work ../../data/e10

Dr. Zhang (2 December): the simulated spots have no bright centre. In E08 the hybrids' green and blue planes followed
a two-slope rule tied to the red headroom of each pixel; weakly exposed hybrids on dark objects stayed pink.

response  the camera's response to the red laser, measured: the stack of E08 gives the laser light under every pixel
          of every real spot (also inside the saturated centre); the rise of the green, blue and red planes over the
          lasers-off frame is fitted against it with one rising curve each. No labels.
          (Kept as a measurement: inside the saturated centre the stack is not exact enough to use the curves as
          they are; see the notebook, entry (ak).)
fit       the response used: green and blue answer the laser light itself (not the red headroom of the pixel), with
          a rise that starts at one light level and reaches the full range at another; the two levels per plane are
          set so that the hybrids' white-centre sizes have the real distribution.
make      generator A4 = A3 of E08 with that response in place of the two slopes.
test      real against generated, and the white patch over the red-clipped patch as a distribution.
figure    real spot, hybrid A4, lasers-off frame; and the measured curves.
"""
import argparse
import json
import os
import sys
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e08_hybrid_frames"))
import hybrid as hb  # noqa: E402

GRID = np.linspace(-2.5, 2.5, 101)                     # log10 of the laser light in units of the clip level
LUT, CLIP8, LIN_CLIP, HC = hb.LUT, hb.CLIP8, hb.LIN_CLIP, hb.HC


def pixels(P, K, amp, idx, w):
    """for the real spots idx of one laser: the laser light the stack assigns to every pixel within 6 beam radii, and
    per colour plane the rise over the lasers-off frame, the headroom and whether the pixel is saturated (clip units)"""
    L, inc, head, sat = [], [[], [], []], [[], [], []], [[], [], []]
    yy, xx = np.indices((2 * HC + 1, 2 * HC + 1))
    near = np.hypot(yy - HC, xx - HC) <= 6 * w
    for a, i in zip(amp, idx):
        r = P["rows"][i]
        xi, yi = int(round(r["cx"])), int(round(r["cy"]))
        sl = (slice(yi - HC, yi + HC + 1), slice(xi - HC, xi + HC + 1))
        on, off = P["on"][i][sl], P["off"][i][sl]
        model = a * K
        ok = near & np.isfinite(model) & (model > 0) & (off.max(-1) < CLIP8)
        L.append(model[ok])
        for c in range(3):
            inc[c].append((LUT[on[..., c]] - LUT[off[..., c]])[ok] / LIN_CLIP)
            head[c].append(1.0 - LUT[off[..., c]][ok] / LIN_CLIP)
            sat[c].append(on[..., c][ok] >= CLIP8)
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)
    return cat(L), [cat(v) for v in inc], [cat(v) for v in head], [cat(v) for v in sat]


def fit_curve(L, inc, head, sat, rounds=15):
    """one rising curve of the plane's rise against log laser light. A saturated pixel only says "at least its
    headroom": it is set to the larger of its headroom and the current curve, and the fit is repeated."""
    from sklearn.isotonic import IsotonicRegression
    x = np.clip(np.log10(L), GRID[0], GRID[-1])
    y = np.where(sat, head, inc)
    f = None
    for _ in range(rounds):
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
        f = iso.predict(x)
        y = np.where(sat, np.maximum(head, f), inc)
    return np.maximum(iso.predict(GRID), 0.0)


def response(args):
    P = hb.load_pack(args.data)
    t = pd.DataFrame(P["rows"])
    Kst = np.load(os.path.join(args.data, "stack.npz"))
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    curves, res = {}, {}
    for ch in hb.LASERS:
        w = hb.LASERS[ch]["w"]
        idx = np.nonzero((t["ch"] == ch).to_numpy())[0]
        amp, K = Kst[f"{ch}|amplitude"], Kst[f"{ch}|all"]
        half = t["half"].to_numpy()[idx]
        res[ch] = {}
        for name, m in (("all", np.ones(len(idx), bool)), ("half0", half == 0), ("half1", half == 1)):
            L, inc, head, sat = pixels(P, K, amp[m], idx[m], w)
            f = [fit_curve(L, inc[c], head[c], sat[c]) for c in range(3)]
            for c, plane in enumerate("rgb"):
                curves[f"{ch}|{name}|{plane}"] = f[c]
            at = lambda v, x: float(np.interp(np.log10(x), GRID, v))
            first = lambda v, level: float(10 ** GRID[np.argmax(v >= level)]) if (v >= level).any() else None
            res[ch][name] = {
                "spots": int(m.sum()), "pixels": int(len(L)), "saturated_share": {p: float(sat[c].mean()) for c, p in enumerate("rgb")},
                "red_curve_over_laser_light": {str(x): at(f[0], x) / x for x in (0.05, 0.1, 0.2, 0.4, 0.6)},
                "green_rise_at": {str(x): at(f[1], x) for x in (0.1, 0.3, 1, 3, 10, 30)},
                "blue_rise_at": {str(x): at(f[2], x) for x in (0.1, 0.3, 1, 3, 10, 30)},
                "laser_light_where_rise_reaches_half_the_range": {"green": first(f[1], 0.5), "blue": first(f[2], 0.5), "red": first(f[0], 0.5)}}
        a = res[ch]["all"]
        print(f"{hb.LASERS[ch]['name']}: {a['pixels']} pixels of {a['spots']} spots; red curve over L: "
              f"{ {k: round(v, 2) for k, v in a['red_curve_over_laser_light'].items()} }; green rise {a['green_rise_at']}; blue rise {a['blue_rise_at']}; "
              f"half the range at {a['laser_light_where_rise_reaches_half_the_range']}", flush=True)
    np.savez_compressed(os.path.join(args.work, "response.npz"), logL=GRID, **curves)
    with open(os.path.join(args.out, "response.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def generators(args, ch, fitted=None):
    """A3 of E08 for each half of the real objects, and A4: the same with the response of this experiment, whose
    numbers come from the other half"""
    M = json.load(open(os.path.join(args.e08, "make.json"), encoding="utf-8"))["lasers"][ch]["generators"]["A3"]
    Kn = np.load(os.path.join(args.data, f"generators_{ch}.npz"))
    A3 = {h: dict(M[str(h)], h=Kn[f"A3|{h}|h"]) for h in (0, 1)}
    if fitted is None:
        fitted = json.load(open(os.path.join(args.out, "fit.json"), encoding="utf-8"))[ch]
    A4 = {h: dict(A3[h], colour=fitted[str(h)]["colour"]) for h in (0, 1)}
    return A3, A4


L0_GRID = (0.3, 0.5, 0.8, 1.2)
RATIO_GRID = (1.6, 2.5, 4.0, 6.5, 10.0, 16.0)


def fit(args):
    """the two numbers of each plane's response (where the rise starts, where it reaches the full range), set so that
    the hybrids' clipped area of that plane over the red-clipped area has the real distribution (smallest two-sample
    Kolmogorov-Smirnov distance) on the half of the real objects the numbers are taken from"""
    from joblib import Parallel, delayed
    from scipy.stats import ks_2samp
    P = hb.load_pack(args.data)
    rows = P["rows"]
    t = pd.read_csv(os.path.join(args.data, "real_spots.csv"))
    sim_rows, _ = hb.s2r.load_cache(args.cache)
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    M8 = json.load(open(os.path.join(args.e08, "make.json"), encoding="utf-8"))["lasers"]
    res, jobs = {}, 6
    for ch in hb.LASERS:
        place = H[f"place|{ch}"]
        M = M8[ch]["generators"]["A3"]
        Kn = np.load(os.path.join(args.data, f"generators_{ch}.npz"))
        res[ch] = {}
        for h in (0, 1):
            src = 1 - h
            A3 = dict(M[str(h)], h=Kn[f"A3|{h}|h"])
            use = [int(o) for o in range(len(sim_rows)) if rows[place[o]]["half"] == src and rows[place[o]]["clipped_px"] >= 4]
            real = t[(t["ch"] == ch) & (t["half"] == src)]
            target = {"g": real["green_clip_ratio"].dropna().to_numpy(), "b": real["blue_clip_ratio"].dropna().to_numpy()}
            col = {"sg": M[str(h)]["colour"]["sg"], "sb": M[str(h)]["colour"]["sb"], "L0g": 0.5, "L1g": 2.0, "L0b": 0.5, "L1b": 2.0}

            def ratios(c):
                gen = dict(A3, colour=c)
                parts = [use[j::jobs] for j in range(jobs)]
                n = Parallel(n_jobs=jobs)(delayed(hb._clip_counts_many)(args.data, args.cache, ch, [(o, int(place[o])) for o in part], gen)
                                          for part in parts if part)
                n = np.array([x for part in n for x in part], float)
                ok = n[:, 0] >= 4
                return n[ok, 1] / n[ok, 0], n[ok, 2] / n[ok, 0]

            tried = {"g": [], "b": []}
            for L0 in L0_GRID:                                   # both planes are tried on the same grid in one pass
                for q in RATIO_GRID:
                    c = dict(col, L0g=L0, L1g=L0 * q, L0b=L0, L1b=L0 * q)
                    rg, rb = ratios(c)
                    tried["g"].append((float(ks_2samp(target["g"], rg).statistic), L0, L0 * q, float(np.median(rg))))
                    tried["b"].append((float(ks_2samp(target["b"], rb).statistic), L0, L0 * q, float(np.median(rb))))
            bg, bb = min(tried["g"]), min(tried["b"])
            col.update(L0g=bg[1], L1g=bg[2], L0b=bb[1], L1b=bb[2])
            rg, rb = ratios(col)                                 # the two best together (JPEG couples the planes a little)
            res[ch][str(h)] = {"from_half": src, "colour": col, "hybrids": len(use),
                               "ks_green": float(ks_2samp(target["g"], rg).statistic), "ks_blue": float(ks_2samp(target["b"], rb).statistic),
                               "median_ratio": {"green": float(np.median(rg)), "blue": float(np.median(rb)),
                                                "real_green": float(np.median(target["g"])), "real_blue": float(np.median(target["b"]))},
                               "tried_green": tried["g"], "tried_blue": tried["b"]}
            print(f"{hb.LASERS[ch]['name']}, for half {h}: green rises from {bg[1]} to full range at {bg[2]:.2f} (KS {res[ch][str(h)]['ks_green']:.2f}), "
                  f"blue from {bb[1]} to {bb[2]:.2f} (KS {res[ch][str(h)]['ks_blue']:.2f}); medians {res[ch][str(h)]['median_ratio']}", flush=True)
    with open(os.path.join(args.out, "fit.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def make(args):
    P = hb.load_pack(args.data)
    sim_rows, _ = hb.s2r.load_cache(args.cache)
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    feats = {}
    ns = types.SimpleNamespace(data=args.data, cache=args.cache)
    for ch in hb.LASERS:
        place = H[f"place|{ch}"]
        _, A4 = generators(args, ch)
        out = hb.run(ns, ch, np.arange(len(sim_rows)), place, A4)
        K, Pf, C = hb.collect(out)
        feats[f"k2|{ch}"], feats[f"profile|{ch}"], feats[f"clip|{ch}"] = K, Pf, C
        feats[f"ambient|{ch}"] = np.array([o["ambient_share"] for o in out])
        feats[f"extra|{ch}"] = np.array([[o["ext"][k] for k in hb.EXTRA] for o in out])
        feats[f"clips|{ch}"] = np.array([o["clips"] for o in out])
        feats[f"exposure|{ch}"] = np.array([o["exposure"] for o in out])
        real_clip = np.array([P["rows"][place[o]]["clip_radius_eq_w"] for o in range(len(sim_rows))])
        print(f"{hb.LASERS[ch]['name']} A4: {len(out)} hybrids; clipped radius hybrid minus real {np.median(C - real_clip):+.3f}", flush=True)
    os.makedirs(args.work, exist_ok=True)
    np.savez_compressed(os.path.join(args.work, "hybrids_a4.npz"), **feats)


def core_levels(P, t):
    """per real spot: the level of the green and of the blue plane inside the red-clipped patch where that plane is
    not clipped itself (median, linear light, 1 = full scale); NaN where the patch has no such pixel"""
    out = np.full((len(t), 2), np.nan)
    for i, r in enumerate(P["rows"]):
        xi, yi, h = int(round(r["cx"])), int(round(r["cy"])), int(np.ceil(hb.e6.FIELD_W * r["w"]))
        sl = (slice(yi - h, yi + h + 1), slice(xi - h, xi + h + 1))
        on, off = P["on"][i][sl], P["off"][i][sl]
        red = (on[..., 0] >= CLIP8) & (off[..., 0] < CLIP8)
        for k, c in enumerate((1, 2)):
            m = red & (on[..., c] < CLIP8)
            if m.sum() >= 2:
                out[i, k] = float(np.median(LUT[on[..., c]][m]))
    return out


def donor_colours(t, rows, ch, place, slopes, levels):
    """the rule of place (generator A5): for every simulated object the shares of the red-clipped patch that are
    clipped in green and in blue as well, and the level of those planes in the rest of the patch, taken from a real
    spot of similar clipped radius in the other half of the real objects (one of the five nearest, drawn at random);
    the slopes in the glow are those of E08"""
    t = t.assign(pg=levels[:, 0], pb=levels[:, 1])
    d = t[(t["ch"] == ch) & (t["clipped_px"] >= 4) & t["green_clip_ratio"].notna() & t["blue_clip_ratio"].notna()]
    d = d[(d["green_clip_ratio"] <= 1) & (d["blue_clip_ratio"] <= 1)]         # a plane clipped beyond the red patch is no laser core
    fill = {"pg": float(d["pg"].median()), "pb": float(d["pb"].median())}
    cols = []
    for o, i in enumerate(place):
        r = rows[int(i)]
        cand = d[d["half"] == 1 - r["half"]]
        # similar in size and in the surface's brightness: the red-clipped patch of a bright surface is another thing
        near = np.argsort(np.abs(np.log(cand["clip_radius_eq_w"].to_numpy()) - np.log(max(r["clip_radius_eq_w"], 1e-3)))
                          + 2.0 * np.abs(cand["ambient_share"].to_numpy() - r["ambient_share"]))[:5]
        pick = cand.iloc[int(np.random.default_rng(7000 + o).choice(near))]
        s = slopes[r["half"]]
        cols.append({"sg": s["sg"], "sb": s["sb"], "cg": float(np.sqrt(pick["green_clip_ratio"])), "cb": float(np.sqrt(pick["blue_clip_ratio"])),
                     "rg": float(pick["green_clip_ratio"]), "rb": float(pick["blue_clip_ratio"]),
                     "pg": float(pick["pg"]) if np.isfinite(pick["pg"]) else fill["pg"], "pb": float(pick["pb"]) if np.isfinite(pick["pb"]) else fill["pb"]})
    return cols


def make5(args):
    """generator A5 = A3 of E08 with the rule of place for the white centre"""
    from joblib import Parallel, delayed
    P = hb.load_pack(args.data)
    rows = P["rows"]
    t = pd.read_csv(os.path.join(args.data, "real_spots.csv"))
    sim_rows, _ = hb.s2r.load_cache(args.cache)
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    feats, jobs = {}, 6
    for ch in hb.LASERS:
        place = H[f"place|{ch}"]
        A3, _ = generators(args, ch)
        cols = donor_colours(t, rows, ch, place, {h: A3[h]["colour"] for h in (0, 1)}, core_levels(P, t))
        tasks = [(int(o), int(place[o]), rows[int(place[o])]["half"], 1000 * (1 + int(ch[-1])) + int(o), cols[o]) for o in range(len(sim_rows))]
        parts = [tasks[k::jobs] for k in range(jobs)]
        got = Parallel(n_jobs=jobs)(delayed(hb._render_each)(args.data, args.cache, ch, part, A3) for part in parts)
        out = [None] * len(tasks)
        for k, part in enumerate(got):
            for j, o in enumerate(part):
                out[k + j * jobs] = o
        K, Pf, C = hb.collect(out)
        feats[f"k2|{ch}"], feats[f"profile|{ch}"], feats[f"clip|{ch}"] = K, Pf, C
        feats[f"ambient|{ch}"] = np.array([o["ambient_share"] for o in out])
        feats[f"extra|{ch}"] = np.array([[o["ext"][k] for k in hb.EXTRA] for o in out])
        feats[f"clips|{ch}"] = np.array([o["clips"] for o in out])
        real_clip = np.array([rows[int(place[o])]["clip_radius_eq_w"] for o in range(len(sim_rows))])
        print(f"{hb.LASERS[ch]['name']} A5: {len(out)} hybrids; clipped radius hybrid minus real {np.median(C - real_clip):+.3f}", flush=True)
    np.savez_compressed(os.path.join(args.work, "hybrids_a5.npz"), **feats)


def white_ratio(green_ratio, blue_ratio):
    """radius of the white patch (green and blue clipped too) over the radius of the red-clipped patch"""
    return np.sqrt(np.minimum(green_ratio, blue_ratio))


def test(args):
    from scipy.stats import ks_2samp
    P = hb.load_pack(args.data)
    rows = P["rows"]
    t = pd.read_csv(os.path.join(args.data, "real_spots.csv"))
    H3 = np.load(os.path.join(args.data, "hybrids.npz"))
    H4 = np.load(os.path.join(args.work, "hybrids_a4.npz"))
    H5 = np.load(os.path.join(args.work, "hybrids_a5.npz"))
    obj = np.array([r["object"] for r in rows])
    ig, ib = hb.EXTRA.index("green_clip_ratio"), hb.EXTRA.index("blue_clip_ratio")
    res = {}
    for ch in hb.LASERS:
        idx = np.nonzero((t["ch"] == ch).to_numpy())[0]
        place = H3[f"place|{ch}"]
        gr, gh = obj[idx], obj[place]
        Xr = hb.s2r.table(P["k2"][idx], P["profile"][idx], t["clip_radius_eq_w"].to_numpy()[idx], t["ambient_share"].to_numpy()[idx])
        Er = t[hb.EXTRA].to_numpy()[idx]
        amb_r, amb_h = t["ambient_share"].to_numpy()[idx], t["ambient_share"].to_numpy()[place]
        wr = white_ratio(Er[:, ig], Er[:, ib])
        dark_r, dark_h = amb_r < np.median(amb_r), amb_h < np.median(amb_r)
        out = {"real_white_over_red_radius": {"median": float(np.nanmedian(wr)), "darker_half": float(np.nanmedian(wr[dark_r])),
                                              "brighter_half": float(np.nanmedian(wr[~dark_r])), "no_white_centre": float(np.mean(wr[np.isfinite(wr)] == 0))}}
        for name, X in (("A3", {"k2": H3[f"k2|{ch}|A3"], "profile": H3[f"profile|{ch}|A3"], "clip": H3[f"clip|{ch}|A3"], "ambient": H3[f"ambient|{ch}|A3"], "extra": H3[f"extra|{ch}|A3"]}),
                        ("A4", {k: H4[f"{k}|{ch}"] for k in ("k2", "profile", "clip", "ambient", "extra")}),
                        ("A5", {k: H5[f"{k}|{ch}"] for k in ("k2", "profile", "clip", "ambient", "extra")})):
            Xh, Eh = hb.s2r.table(X["k2"], X["profile"], X["clip"], X["ambient"]), X["extra"]
            wh = white_ratio(Eh[:, ig], Eh[:, ib])
            r = {"rings": hb.tell_apart(Xr, gr, Xh, gh)[0], "rings_and_ten_more": hb.tell_apart(np.c_[Xr, Er], gr, np.c_[Xh, Eh], gh)[0],
                 "ten_more_alone": hb.tell_apart(Er, gr, Eh, gh)[0], "alone": {}}
            for k in ("green_clip_ratio", "blue_clip_ratio", "green_slope", "blue_slope"):
                j = hb.EXTRA.index(k)
                r["alone"][k] = hb.tell_apart(Er[:, [j]], gr, Eh[:, [j]], gh, seeds=(0,))[0]
            a, b = wr[np.isfinite(wr)], wh[np.isfinite(wh)]
            r["white_over_red_radius"] = {"median": float(np.median(b)), "darker_half": float(np.nanmedian(wh[dark_h])),
                                          "brighter_half": float(np.nanmedian(wh[~dark_h])), "no_white_centre": float(np.mean(b == 0)),
                                          "ks_distance_to_real": float(ks_2samp(a, b).statistic),
                                          "ks_darker_half": float(ks_2samp(wr[dark_r & np.isfinite(wr)], wh[dark_h & np.isfinite(wh)]).statistic),
                                          "ks_brighter_half": float(ks_2samp(wr[~dark_r & np.isfinite(wr)], wh[~dark_h & np.isfinite(wh)]).statistic)}
            out[name] = r
            print(f"{hb.LASERS[ch]['name']} {name}: rings {r['rings']:.3f}, with ten more {r['rings_and_ten_more']:.3f}, colour alone "
                  f"{ {k: round(v, 2) for k, v in r['alone'].items()} }; white/red radius median {r['white_over_red_radius']['median']:.2f} "
                  f"(darker {r['white_over_red_radius']['darker_half']:.2f}, brighter {r['white_over_red_radius']['brighter_half']:.2f}), "
                  f"KS to real {r['white_over_red_radius']['ks_distance_to_real']:.2f}", flush=True)
        print(f"{hb.LASERS[ch]['name']} real: white/red radius {out['real_white_over_red_radius']}", flush=True)
        res[ch] = out
    with open(os.path.join(args.out, "test.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def figure(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID_C, REAL, SIM, THIRD = "#1f1f1e", "#6b6a66", "#e7e6e1", "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "savefig.dpi": 220})
    P = hb.load_pack(args.data)
    rows = P["rows"]
    sim_rows, arr = hb.s2r.load_cache(args.cache)
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    figs = os.path.join(args.out, "figs")
    os.makedirs(figs, exist_ok=True)
    n_col, hw = 10, 24
    fig = plt.figure(figsize=(10.4, 7.2))
    gs = fig.add_gridspec(7, n_col + 1, width_ratios=[1.1] + [1] * n_col, height_ratios=[1, 1, 1, 0.3, 1, 1, 1], wspace=0.04, hspace=0.04,
                          left=0.01, right=0.995, top=0.95, bottom=0.01)
    labels = ["real spot", "simulated light on\nthe same photo", "lasers off"]
    t = pd.read_csv(os.path.join(args.data, "real_spots.csv"))
    for b, ch in enumerate(hb.LASERS):
        A3, _ = generators(args, ch)
        place = H[f"place|{ch}"]
        cols = donor_colours(t, rows, ch, place, {h: A3[h]["colour"] for h in (0, 1)}, core_levels(P, t))
        spots = sorted(set(place.tolist()), key=lambda i: rows[i]["clip_radius_eq_w"])
        pick = [spots[int(round(q * (len(spots) - 1)))] for q in np.linspace(0.04, 0.96, n_col)]
        r0 = 4 * b
        for k, lab in enumerate(labels):
            ax = fig.add_subplot(gs[r0 + k, 0])
            ax.axis("off")
            ax.text(0.98, 0.5, lab, ha="right", va="center", fontsize=8.5, transform=ax.transAxes)
        for c, i in enumerate(pick):
            r = rows[i]
            o = int(np.nonzero(place == i)[0][0])
            I = arr[f"I{hb.LASERS[ch]['bin']}"][o].astype(float)
            f4, _ = hb.render(P, i, I, dict(A3[r["half"]], colour=cols[o]), np.random.default_rng(1000 * (1 + int(ch[-1])) + o))
            xi, yi = int(round(r["cx"])), int(round(r["cy"]))
            for k, im in enumerate((P["on"][i], f4, P["off"][i])):
                ax = fig.add_subplot(gs[r0 + k, c + 1])
                ax.imshow(im[yi - hw:yi + hw + 1, xi - hw:xi + hw + 1], interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
        fig.text(0.012, 0.975 - 0.5 * b * 0.985, f"{hb.LASERS[ch]['name'].capitalize()}: weakly exposed (left) to strongly exposed (right), chosen by rank",
                 fontsize=9, fontweight="bold", va="center")
    fig.savefig(os.path.join(figs, "fig1_real_and_simulated_spots.png"))
    plt.close(fig)
    # the measured response of the camera
    R = np.load(os.path.join(args.work, "response.npz"))
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), constrained_layout=True, sharey=True)
    for ax, ch in zip(axs, hb.LASERS):
        x = 10 ** R["logL"]
        for plane, col, lab in (("r", SIM, "red"), ("b", REAL, "blue"), ("g", THIRD, "green")):
            ax.plot(x, R[f"{ch}|all|{plane}"], color=col, lw=1.8)
            for h in ("half0", "half1"):
                ax.plot(x, R[f"{ch}|{h}|{plane}"], color=col, lw=0.7, alpha=0.6)
            j = int(np.argmin(np.abs(R[f"{ch}|all|{plane}"] - 0.6)))
            ax.text(x[j] * 1.25, 0.6, lab, color=col, fontsize=8.5, va="center")
        ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.text(0.004, 1.02, "the camera's ceiling", fontsize=7.5, color=MUTED, va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(3e-3, 300)
        ax.set_ylim(0, 1.12)
        ax.set_xlabel("laser light at the pixel (1 = just enough to saturate red on a black surface)")
        ax.set_title(f"{hb.LASERS[ch]['name'].capitalize()}: how the camera's three colours answer the red laser")
    axs[0].set_ylabel("rise of the colour plane\n(share of the camera's range)")
    fig.savefig(os.path.join(figs, "fig2_camera_response.png"))
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["response", "fit", "make", "make5", "test", "figure"])
    p.add_argument("--data", required=True, help="E08's data folder")
    p.add_argument("--cache", help="E07's cache of the simulated objects")
    p.add_argument("--e08", help="E08's results folder")
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True, help="this experiment's data folder")
    a_ = p.parse_args()
    os.environ["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "e08_hybrid_frames"), HERE, os.environ.get("PYTHONPATH", "")])
    {"response": response, "fit": fit, "make": make, "make5": make5, "test": test, "figure": figure}[a_.step](a_)
