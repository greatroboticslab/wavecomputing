"""E09: a first look at the fruit photos of the lab's data hub (4DAI). Plan: lab notebook entry (ah).

    python -I fruit_halos.py measure --data <4dai folder> --out ../../results/e09 --qc ../../data/e09
    python -I fruit_halos.py summary --data <4dai folder> --out ../../results/e09

The photos are phone pictures of fruit with a hand-held red laser pointer on it, in room light, labelled with the
fruit's type and ripeness. On fruit the red light visibly spreads under the skin. This script asks what can be read
from such a photo without any further information:

measure  per photo: find the laser spot, mark the fruit it sits on, take the laser light as the red the fruit does not
         show in green (red minus the fruit's own red-to-green ratio times green), and describe how it falls off with
         distance: the radius of the saturated centre, a decay length, and which of three shapes fits best (an
         exponential, the far-field form of diffusion theory, a power law). Uses no labels.
summary  repeatability of the decay length over the photos of one fruit, and its values by fruit type and ripeness.

The photos come from a private repository of the lab. They are read from --data and never copied into this
repository; the pictures written to --qc (photos with the detected spot drawn in) stay outside it as well.
Run with python -I on downloaded photos; the user's own packages are added back by hand below.
"""
import argparse
import glob
import json
import os
import site
import sys

site.addsitedir(site.getusersitepackages())
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy import ndimage  # noqa: E402

LUT = np.where(np.arange(256) / 255.0 <= 0.04045, np.arange(256) / 255.0 / 12.92, ((np.arange(256) / 255.0 + 0.055) / 1.055) ** 2.4)
SAT8 = 250                       # 8-bit level from which a channel counts as saturated
RMAX = 150                       # pixels: how far from the spot the profile is followed


def find_spot(im8):
    """the laser spot: the white patch (all three channels near their ceiling) with the reddest surroundings; if no
    white patch qualifies, the peak of the smoothed red excess. Returns (x, y, radius of the white patch, how)."""
    R, G, B = (LUT[im8[..., c]] for c in range(3))
    red = R - np.maximum(G, B)
    yy, xx = np.indices(R.shape)
    lab, n = ndimage.label(im8.min(-1) >= 230)
    best = None
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == k
        area = int(m.sum())
        if area < 4 or area > 0.03 * R.size:
            continue
        cy, cx = ndimage.center_of_mass(m)
        cy, cx = cy + sl[0].start, cx + sl[1].start
        rad = np.sqrt(area / np.pi)
        r = np.hypot(xx - cx, yy - cy)
        ann = (r >= 1.3 * rad + 1) & (r <= 3 * rad + 4)
        score = float(red[ann].mean()) if ann.any() else 0.0
        if best is None or score > best[0]:
            best = (score, cx, cy, rad)
    if best is not None and best[0] >= 0.08:
        return best[1], best[2], best[3], "white centre"
    s = ndimage.gaussian_filter(red, 2.0)
    if s.max() < 0.15:
        return None
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)
    return float(x), float(y), 0.0, "red peak"


def fruit_mask(im8, cx, cy, r_sat):
    """the fruit the spot sits on, grown from a ring just outside the saturated centre. The laser hardly changes green
    and blue outside the centre, so the fruit is followed by its blue-to-green ratio and its green brightness."""
    G, B = (ndimage.gaussian_filter(LUT[im8[..., c]], 1.0) for c in (1, 2))
    f, lg = B / (G + 1e-3), np.log(G + 1e-3)
    yy, xx = np.indices(G.shape)
    r = np.hypot(xx - cx, yy - cy)
    ring = (r >= r_sat + 3) & (r <= r_sat + 10) & (im8.min(-1) < 230)
    if ring.sum() < 20:
        return None
    f0, l0 = np.median(f[ring]), np.median(lg[ring])
    tol = max(0.12, 3 * 1.4826 * np.median(np.abs(f[ring] - f0)))
    like = (np.abs(f - f0) <= tol) & (np.abs(lg - l0) <= 1.1)
    like = ndimage.binary_opening(like, iterations=1)
    seed = ring & like
    if seed.sum() < 10:
        return None
    grown = ndimage.binary_propagation(seed, mask=like | (r <= r_sat + 3))
    return ndimage.binary_fill_holes(grown | (r <= r_sat + 3))


def fit_line(x, y):
    A = np.c_[x, np.ones(len(x))]
    c, res = np.linalg.lstsq(A, y, rcond=None)[:2]
    rms = float(np.sqrt(np.mean((A @ c - y) ** 2)))
    return float(c[0]), float(c[1]), rms


def measure_photo(path):
    im8 = np.asarray(Image.open(path).convert("RGB"))
    out = {"file": os.path.basename(path), "sample": os.path.basename(os.path.dirname(path)), "h": im8.shape[0], "w": im8.shape[1], "found": False}
    spot = find_spot(im8)
    if spot is None:
        return out, None
    cx, cy, r_white, how = spot
    R, G, B = (LUT[im8[..., c]] for c in range(3))
    yy, xx = np.indices(R.shape)
    r = np.hypot(xx - cx, yy - cy)
    satR = im8[..., 0] >= SAT8
    lab, _ = ndimage.label(satR)
    k = lab[int(round(cy)), int(round(cx))]
    r_sat = float(np.sqrt((lab == k).sum() / np.pi)) if k else 0.0
    out.update(found=True, how=how, cx=float(cx), cy=float(cy), r_white=float(r_white), r_sat=r_sat)
    M = fruit_mask(im8, cx, cy, max(r_sat, r_white))
    if M is None or M.sum() < 200:
        return out, {"im8": im8, "mask": None}
    r_fruit = float(np.sqrt(M.sum() / np.pi))
    # the fruit's own red-to-green ratio, from its part farthest from the spot
    use = M & ~satR & (G > 0.01)
    far = use & (r >= np.percentile(r[use], 70))
    rho = float(np.median(R[far] / G[far]))
    laser = R - rho * G                                   # red light the fruit's own colour does not explain
    edges = np.arange(0, RMAX + 1)
    prof, share = np.full(RMAX, np.nan), np.zeros(RMAX)
    ib = np.floor(r).astype(int)
    for j in range(RMAX):
        ring = ib == j
        m = ring & use
        share[j] = m.sum() / max(ring.sum(), 1)
        if m.sum() >= 8 and share[j] >= 0.25:
            prof[j] = np.median(laser[m])
    rc = edges[:-1] + 0.5
    r1 = max(r_sat, r_white) + 2.0
    ok = np.isfinite(prof) & (rc >= r1)
    out.update(r_fruit=r_fruit, rho=rho, rings=int(ok.sum()))
    res = {"im8": im8, "mask": M, "rc": rc, "prof": prof}
    if ok.sum() < 8:
        return out, res
    start = float(np.nanmax(prof[ok][:3]))                # the laser light just outside the saturated centre
    floor = max(0.02, 0.05 * start)
    below = np.nonzero(ok & (prof < floor))[0]
    r2 = rc[below[0]] if len(below) else rc[ok][-1]
    fit = ok & (rc <= r2) & (prof > 0)
    out.update(start=start, r_end=float(r2), fit_rings=int(fit.sum()))
    if fit.sum() >= 6 and start >= 0.05:
        x, y = rc[fit], np.log(prof[fit])
        s, _, rms_e = fit_line(x, y)                      # exponential: ln I = a - r / lambda
        s2, _, rms_d = fit_line(x, y + 2 * np.log(x))     # diffusion far field: ln(I r^2) = a - mu_eff r
        s3, _, rms_p = fit_line(np.log(x), y)             # power law: ln I = a - p ln r
        out.update(decay_px=float(-1.0 / s) if s < 0 else np.nan, mu_eff_px=float(-s2), power=float(-s3),
                   rms_exp=rms_e, rms_diffusion=rms_d, rms_power=rms_p,
                   # radius at which the laser light has fallen to 0.1 of the camera's range
                   r_tenth=float(rc[fit][np.argmin(np.abs(prof[fit] - 0.1))]) if (prof[fit] < 0.1).any() and (prof[fit] > 0.1).any() else np.nan)
    return out, res


def qc_tile(out, res, size=204):
    im = Image.fromarray(res["im8"]).convert("RGB")
    d = ImageDraw.Draw(im)
    if res.get("mask") is not None:
        edge = res["mask"] & ~ndimage.binary_erosion(res["mask"])
        px = im.load()
        for y, x in zip(*np.nonzero(edge)):
            px[int(x), int(y)] = (0, 255, 255)
    if out.get("found"):
        x, y = out["cx"], out["cy"]
        for rad, col in ((out.get("r_sat", 0), (255, 255, 0)), (out.get("r_end", 0) or 0, (0, 255, 0))):
            if rad and np.isfinite(rad):
                d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=col)
    im.thumbnail((size, size * 2))
    return im


def measure(args):
    files = sorted(glob.glob(os.path.join(args.data, args.category, "*", "*.jpg")))
    rows, tiles = [], []
    for p in files:
        out, res = measure_photo(p)
        rows.append(out)
        if res is not None and args.qc:
            tiles.append(qc_tile(out, res))
    df = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, f"per_photo_{args.category.lower()}.csv"), index=False)
    if args.qc and tiles:
        os.makedirs(args.qc, exist_ok=True)
        cols = 10
        for s in range(0, len(tiles), 40):
            part = tiles[s:s + 40]
            sheet = Image.new("RGB", (cols * 206, ((len(part) + cols - 1) // cols) * 276), "white")
            for k, t in enumerate(part):
                sheet.paste(t, ((k % cols) * 206 + 1, (k // cols) * 276 + 1))
            sheet.save(os.path.join(args.qc, f"qc_{args.category.lower()}_{s // 40}.jpg"), quality=85)
    n = len(df)
    print(f"{args.category}: {n} photos, spot found in {int(df['found'].sum())} ({df['how'].value_counts().to_dict() if 'how' in df else {}}), "
          f"fruit marked in {int(df['r_fruit'].notna().sum()) if 'r_fruit' in df else 0}, decay length for "
          f"{int(df['decay_px'].notna().sum()) if 'decay_px' in df else 0}")


def icc1(values, groups):
    """one-way intraclass correlation: the share of the variance that lies between groups"""
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    d = d[d.groupby("g")["v"].transform("size") >= 2]
    k = d.groupby("g")["v"].size()
    if len(k) < 3:
        return None
    grand = d["v"].mean()
    msb = (k * (d.groupby("g")["v"].mean() - grand) ** 2).sum() / (len(k) - 1)
    msw = ((d["v"] - d.groupby("g")["v"].transform("mean")) ** 2).sum() / (len(d) - len(k))
    k0 = (len(d) - (k ** 2).sum() / len(d)) / (len(k) - 1)
    return {"icc": float((msb - msw) / (msb + (k0 - 1) * msw)), "groups": int(len(k)), "photos": int(len(d))}


def summary(args):
    df = pd.read_csv(os.path.join(args.out, f"per_photo_{args.category.lower()}.csv"))
    meta = pd.read_parquet(os.path.join(args.data, f"{args.category}.parquet"))
    lab = {}
    for r in meta.itertuples():
        dct = {k.strip().rstrip(":").strip().lower(): str(v).strip() for k, v in json.loads(r.data).items()}
        lab[r._1] = dct
    df["type"] = [lab.get(s, {}).get("fruit type", lab.get(s, {}).get("vegetable name", "")).lower().rstrip("s") for s in df["sample"]]
    df["ripeness"] = [lab.get(s, {}).get("ripeness level", "").lower().replace("overipe", "overripe") for s in df["sample"]]
    res = {"photos": int(len(df)), "samples": int(df["sample"].nunique()), "samples_with_labels": int(df["sample"].isin(list(lab)).sum() and df[df["sample"].isin(list(lab))]["sample"].nunique()),
           "spot_found": int(df["found"].sum()), "how": df["how"].value_counts().to_dict(), "fruit_marked": int(df["r_fruit"].notna().sum()),
           "decay_measured": int(df["decay_px"].notna().sum())}
    ok = df[df["decay_px"].notna() & (df["decay_px"] > 0)].copy()
    ok["ln_decay"], ok["ln_rel"] = np.log(ok["decay_px"]), np.log(ok["decay_px"] / ok["r_fruit"])
    ok["ln_sat"] = np.log(ok["r_sat"].clip(lower=0.5))
    res["repeatability_within_a_fruit"] = {"decay length (pixels)": icc1(ok["ln_decay"], ok["sample"]),
                                           "decay length over the fruit's radius": icc1(ok["ln_rel"], ok["sample"]),
                                           "radius of the saturated centre": icc1(ok["ln_sat"], ok["sample"])}
    res["decay_px_quartiles"] = [float(x) for x in ok["decay_px"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])]
    res["decay_over_fruit_radius_quartiles"] = [float(x) for x in (ok["decay_px"] / ok["r_fruit"]).quantile([0.1, 0.25, 0.5, 0.75, 0.9])]
    res["correlation_ln_decay_with_ln_saturated_radius"] = float(np.corrcoef(ok["ln_decay"], ok["ln_sat"])[0, 1])
    best = ok[["rms_exp", "rms_diffusion", "rms_power"]].idxmin(axis=1).value_counts().to_dict()
    res["best_shape"] = {k.replace("rms_", ""): int(v) for k, v in best.items()}
    res["rms_median"] = {k.replace("rms_", ""): float(ok[k].median()) for k in ("rms_exp", "rms_diffusion", "rms_power")}
    per = ok.groupby("sample").agg(type=("type", "first"), ripeness=("ripeness", "first"), photos=("decay_px", "size"),
                                   decay_px=("decay_px", "median"), decay_rel=("ln_rel", lambda v: float(np.exp(np.median(v)))),
                                   r_sat=("r_sat", "median"), r_fruit=("r_fruit", "median")).reset_index()
    per.to_csv(os.path.join(args.out, f"per_sample_{args.category.lower()}.csv"), index=False)
    res["by_type"] = {t: {"samples": int(len(g)), "photos": int(g["photos"].sum()), "decay_px_median": float(g["decay_px"].median()),
                          "decay_over_fruit_radius_median": float(g["decay_rel"].median()), "ripeness": g["ripeness"].value_counts().to_dict()}
                      for t, g in per.groupby("type")}
    with open(os.path.join(args.out, f"summary_{args.category.lower()}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "by_type"}, indent=1))
    print(per.sort_values("decay_rel").to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["measure", "summary"])
    p.add_argument("--data", required=True, help="folder with <category>/<sample>/<photo>.jpg and <category>.parquet")
    p.add_argument("--category", default="Fruits")
    p.add_argument("--out", required=True)
    p.add_argument("--qc", default="", help="folder for pictures with the detected spot drawn in (kept out of the repository)")
    a = p.parse_args()
    {"measure": measure, "summary": summary}[a.step](a)
