"""E08, added after the planned results (lab notebook (ag)): two label-free checks on where the glow comes from.

    python -P pattern_by_distance.py --data ../../data/e08 --cache ../../data/e07 --results ../../results/e08

1. Does the laser light follow the surface's pattern farther out as well? The slope of measurement 4 of (af) in three
   bands of distance (1.5 to 3.5 beam radii as planned, 3.5 to 6, 6 to 9), for the real spots (with an interval from
   resampling the spots) and for the hybrids of A3 in both variants, which say what the estimator returns when the
   stray light is made in the lens and when it lies on the object.
2. Is the glow weaker, for the same core, on a dark scene? The brightness at 2.5 to 3.5 beam radii over that at 1.5
   to 2, against the room-light brightness of the place, real spots and hybrids.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hybrid as hb  # noqa: E402

BANDS = ((1.5, 3.5), (3.5, 6.0), (6.0, 9.0))
LUT, CLIP8, LIN_CLIP = hb.LUT, hb.CLIP8, hb.LIN_CLIP


def band_sums(on8, off8, ir8, cx, cy, w, hybrid, lo, hi):
    R = LUT[on8[..., 0]] - LUT[off8[..., 0]]
    yy, xx = np.indices(R.shape)
    r = np.hypot(xx - cx, yy - cy)
    band = (on8[..., 0] < CLIP8) & (off8[..., 0] < CLIP8) & (r >= lo * w) & (r <= hi * w)
    null = (LUT[ir8[..., 0]] - LUT[off8[..., 0]])[band]
    sig2 = float(np.var(null)) / 2.0 if null.size >= 8 else np.nan
    regs = [LUT[ir8[..., 0]], LUT[off8[..., 0]]] if hybrid else [LUT[ir8[..., 0]]]
    return hb.pattern_sums(R, regs, r, w, band, sig2, lo, hi)


def pooled(s, groups=None, n_boot=2000, seed=0):
    s = np.asarray(s, float)
    use = (s[:, 3] >= 40) & (s[:, 2] >= 2.0 * (s[:, 2] - s[:, 1])) & (s[:, 1] > 0)
    if use.sum() < 3:
        return {"spots_with_a_pattern": int(use.sum()), "slope": None}
    out = {"spots_with_a_pattern": int(use.sum()), "slope": float(s[use, 0].sum() / s[use, 1].sum())}
    if groups is not None:                                       # resample the real objects, not the single spots
        g = np.asarray(groups)[use]
        names = np.unique(g)
        rng = np.random.default_rng(seed)
        idx = {n: np.nonzero(g == n)[0] for n in names}
        b = []
        for _ in range(n_boot):
            pick = np.concatenate([idx[n] for n in rng.choice(names, len(names))])
            b.append(s[use][pick, 0].sum() / s[use][pick, 1].sum())
        out["ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        out["objects"] = int(len(names))
    return out


def wing_ratio(on8, off8, cx, cy, w):
    R = LUT[on8[..., 0]] - LUT[off8[..., 0]]
    yy, xx = np.indices(R.shape)
    r = np.hypot(xx - cx, yy - cy)
    free = (on8[..., 0] < CLIP8) & (off8[..., 0] < CLIP8)
    a, b = free & (r >= 1.5 * w) & (r <= 2.0 * w), free & (r >= 2.5 * w) & (r <= 3.5 * w)
    if a.sum() < 20 or b.sum() < 20 or R[a].mean() < 0.02 * LIN_CLIP or R[b].mean() <= 0:
        return np.nan
    return float(R[b].mean() / R[a].mean())


def spearman(x, y, n_perm=5000, seed=0):
    from scipy.stats import rankdata
    ok = np.isfinite(x) & np.isfinite(y)
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    return {"rho": rho, "n": int(ok.sum()), "p_two_sided": float((1 + (np.abs(null) >= abs(rho)).sum()) / (1 + n_perm))}


def main(args):
    P = hb.load_pack(args.data)
    rows = P["rows"]
    sim_rows, arr = hb.s2r.load_cache(args.cache)
    mk = json.load(open(os.path.join(args.results, "make.json"), encoding="utf-8"))["lasers"]
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    res = {"bands_w": [list(b) for b in BANDS], "lasers": {}}
    for ch in hb.LASERS:
        w = hb.LASERS[ch]["w"]
        idx = [i for i, r in enumerate(rows) if r["ch"] == ch]
        obj = [rows[i]["object"] for i in idx]
        Kn = np.load(os.path.join(args.data, f"generators_{ch}.npz"))
        place = H[f"place|{ch}"]
        out = {"real": {}, "hybrid_lens": {}, "hybrid_object": {}}
        frames = {}
        for wings in ("lens", "object"):                         # the hybrids of A3 in both variants, each with its fitted share
            fr = []
            for o in range(len(sim_rows)):
                i = int(place[o])
                h = rows[i]["half"]
                base = mk[ch]["generators"]["A3"][str(h)]
                gen = dict(base, wings=wings, g=mk[ch]["A3_fit"][str(h)]["variants"][wings]["g"], h=Kn[f"A3|{h}|h"])
                f, _ = hb.render(P, i, arr[f"I{hb.LASERS[ch]['bin']}"][o].astype(float), gen, np.random.default_rng(o))
                fr.append((i, f))
            frames[wings] = fr
        for lo, hi in BANDS:
            key = f"{lo}-{hi}"
            out["real"][key] = pooled([band_sums(P["on"][i], P["off"][i], P["ir"][i], rows[i]["cx"], rows[i]["cy"], w, False, lo, hi) for i in idx], obj)
            for wings in ("lens", "object"):
                out[f"hybrid_{wings}"][key] = pooled([band_sums(f, P["off"][i], P["ir"][i], rows[i]["cx"], rows[i]["cy"], w, True, lo, hi)
                                                      for i, f in frames[wings]])
            print(f"{hb.LASERS[ch]['name']}, {lo} to {hi} beam radii: real {out['real'][key]} | hybrids, stray light in the lens "
                  f"{out['hybrid_lens'][key]['slope']} | on the object {out['hybrid_object'][key]['slope']}", flush=True)
        amb = np.array([rows[i]["ambient_share"] for i in idx])
        wr = np.array([wing_ratio(P["on"][i], P["off"][i], rows[i]["cx"], rows[i]["cy"], w) for i in idx])
        clipr = np.array([rows[i]["clip_radius_eq_w"] for i in idx])
        out["glow_over_inner_against_room_light"] = {"real": spearman(wr, amb), "real_against_clipped_radius": spearman(wr, clipr)}
        wh = np.array([wing_ratio(f, P["off"][i], rows[i]["cx"], rows[i]["cy"], w) for i, f in frames["lens"]])
        ah = np.array([rows[i]["ambient_share"] for i, _ in frames["lens"]])
        out["glow_over_inner_against_room_light"]["hybrid_A3"] = spearman(wh, ah)
        ok = np.isfinite(wr)
        dark, bright = ok & (amb < np.nanmedian(amb[ok])), ok & (amb >= np.nanmedian(amb[ok]))
        out["glow_over_inner_median"] = {"real_darker_half": float(np.median(wr[dark])), "real_brighter_half": float(np.median(wr[bright])),
                                         "hybrid": float(np.nanmedian(wh)), "real_spots": int(ok.sum())}
        print(f"{hb.LASERS[ch]['name']}: glow over inner ring against room light: {out['glow_over_inner_against_room_light']}; medians {out['glow_over_inner_median']}", flush=True)
        res["lasers"][ch] = out
    with open(os.path.join(args.results, "pattern_by_distance.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--results", required=True)
    main(p.parse_args())
