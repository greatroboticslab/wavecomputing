r"""E12: checks and a first look at the real pilot capture of 22 December 2026.

    python -P first_look.py <folder wave_pilot> --out ../../results/e12

The photos are private lab data and stay outside this repository; this script reads them and writes numbers only.
It does not use the tables that came with the capture: every number is computed here from the PNG files, the
records (capture.json) and the camera's measured light scale (camera_scale/tone_curve_full.json).

Checks of the capture
  files      40 photos and a record per capture, 1280 x 800, how the three colour planes differ
  dark       the lasers-off photos: how far above black they are (room dark?)
  clipping   pixels at the top of the range under each laser at the shortest exposure
  pairs      the two photos of a setting show the same spot at the same place (no stale frame from the laser before)
  scale      the same pixels measured at two neighbouring exposures give the same light after the tone curve and
             the measured exposure ratios
First look
  spot       centre, total light inside 250 px, share of it beyond 25, 40, 60 and 100 px, and how much light could
             hide below the camera's threshold
  profile    brightness ring by ring (mean, and median around the ring, which leaves the lens's star out)
  speckle    contrast K in single photos, one exposure at a time, at the same grey levels for every piece, and how
             much of the pattern the two photos of a setting share
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "e05_synthetic_pilot"))
import analyze_pilot as ap  # noqa: E402

CLIP = 240
R_TOTAL = 250
EDGES = np.array([0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 230, 260], float)
SHARES = (25, 40, 60, 100)


# ---------------------------------------------------------------------------------------------------------------------
# reading


def captures(root):
    out = []
    pats = [os.path.join(root, "*", "*", "capture.json"), os.path.join(root, "group2_aperture_f27", "*", "*", "capture.json")]
    for p in sorted(set(sum((glob.glob(q) for q in pats), []))):
        rel = os.path.relpath(os.path.dirname(p), root).replace("\\", "/")
        if rel.startswith(("_rejected", "check", "aim", "ruler")):
            continue
        with open(p, encoding="utf-8") as fh:
            m = json.load(fh)
        m["folder"], m["rel"] = os.path.dirname(p), rel
        m["id"] = "%s_p%d_g%d" % (m["object"].replace(" ", "-"), m["pose"], m["session_group"])
        out.append(m)
    return sorted(out, key=lambda m: m["started"])


def grey(cap, who, i, f):
    """one photo as grey levels. The blue plane is read: in the normal format the three planes are equal, in the
    compressed format red and blue sit 2 levels above green, and the camera's light scale was measured on blue."""
    tag = cap["exposures"][i]["tag"]
    name = "%s_e%s_f%d.png" % (who if isinstance(who, str) else "ch%d" % who, tag, f)
    return np.asarray(Image.open(os.path.join(cap["folder"], name)).convert("RGB"))[..., 2]


def luts(root):
    with open(os.path.join(root, "camera_scale", "tone_curve_full.json"), encoding="utf-8") as fh:
        cv = json.load(fh)["curves"]
    out = {}
    for fmt, c in cv.items():
        t = np.interp(np.arange(256), c["level"], c["light"])
        t[: int(c["black_level"]) + 1] = 0.0
        out[fmt] = {"table": t, "black": int(c["black_level"]), "floor": float(c["light_at_threshold"])}
    return out


def grow(m, n=2):
    p = np.pad(m, n, mode="constant")
    out = np.zeros(m.shape, bool)
    for dy in range(2 * n + 1):
        for dx in range(2 * n + 1):
            out |= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
    return out


def merged(cap, laser, f, lut):
    """linear light of one photo series (photo f of every exposure), in units of exposure "-13" of the normal format.
    Every pixel takes the longest exposure in which neither it nor a neighbour within 2 px is clipped."""
    ex = cap["exposures"]
    light = used = clipped = None
    for i, e in enumerate(ex):
        g = grey(cap, laser, i, f)
        v = lut[e["fourcc"]]["table"][g] / e["relative_light_measured"]
        if i == 0:
            light, used, clipped = v, np.zeros(g.shape, np.int8), g >= CLIP
        else:
            ok = ~grow(g >= CLIP)
            light, used = np.where(ok, v, light), np.where(ok, i, used).astype(np.int8)
    return light, used, clipped


# ---------------------------------------------------------------------------------------------------------------------
# checks


def peak(img, n=8):
    h, w = img.shape[0] // n * n, img.shape[1] // n * n
    s = img[:h, :w].astype(float).reshape(h // n, n, w // n, n).mean((1, 3))
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return float(x * n + n / 2), float(y * n + n / 2)


def check_files(cap):
    names = [n for n in os.listdir(cap["folder"]) if n.endswith(".png")]
    sizes, offs = set(), set()
    for n in names:
        im = Image.open(os.path.join(cap["folder"], n))
        sizes.add(im.size)
        a = np.asarray(im.convert("RGB")).astype(int)
        offs.add((int((a[..., 0] - a[..., 1]).min()), int((a[..., 0] - a[..., 1]).max()), int((a[..., 2] - a[..., 1]).min()),
                  int((a[..., 2] - a[..., 1]).max()), n.split("_")[1]))
    fmt = {e["tag"]: e["fourcc"] for e in cap["exposures"]}
    planes = {}
    for r0, r1, b0, b1, tag in offs:
        d = planes.setdefault(fmt[tag[1:]], [r0, r1, b0, b1])
        d[0], d[1], d[2], d[3] = min(d[0], r0), max(d[1], r1), min(d[2], b0), max(d[3], b1)
    return {"photos": len(names), "sizes": sorted("%dx%d" % s for s in sizes),
            "red_minus_green_and_blue_minus_green_min_max": planes}


def check_dark(cap, lut):
    out = []
    for i, e in enumerate(cap["exposures"]):
        b = lut[e["fourcc"]]["black"]
        g = np.stack([grey(cap, "off", i, f) for f in (1, 2)]).astype(int) - b
        out.append({"exposure": e["tag"], "max_above_black": int(g.max()), "share_above_black": float((g > 0).mean())})
    return out


def check_pairs(cap, lut):
    """per laser: where the spot is in the two photos of a setting, and how alike the two photos are. The place is
    the balance point of the pixels above half of the photo's brightest level, in photos without a clipped pixel and
    with a spot (40 levels above black or more). A stale photo (the laser before, still in the camera's buffer) would
    show as a jump of 50 px or more, the distance between two lasers' spots. match: correlation of the two photos
    over the pixels whose mean is above grey level 20."""
    out = {}
    yy, xx = None, None
    for ch in cap["channels"]:
        pos, jump, match = [], [], []
        for i, e in enumerate(cap["exposures"]):
            a, b = grey(cap, ch, i, 1).astype(float), grey(cap, ch, i, 2).astype(float)
            if yy is None:
                yy, xx = np.indices(a.shape)
            pq = []
            for g in (a, b):
                if lut[e["fourcc"]]["black"] + 40 <= g.max() < CLIP:
                    m = g >= 0.5 * g.max()
                    pq.append((float(xx[m].mean()), float(yy[m].mean())))
            pos += pq
            if len(pq) == 2:
                jump.append(float(np.hypot(pq[0][0] - pq[1][0], pq[0][1] - pq[1][1])))
            m = 0.5 * (a + b) > 20
            match.append(float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() >= 200 else None)
        p = np.array(pos) if pos else np.full((1, 2), np.nan)
        out[str(ch)] = {"x": float(np.median(p[:, 0])), "y": float(np.median(p[:, 1])), "photos_used": len(pos),
                        "largest_jump_in_a_pair_px": max(jump) if jump else None,
                        "largest_distance_from_the_median_place_px": float(np.hypot(*(p - np.median(p, 0)).T).max()) if pos else None,
                        "match": match}
    return out


def ring_index(shape, cx, cy, edges=EDGES):
    yy, xx = np.indices(shape)
    r = np.hypot(xx - cx, yy - cy)
    return r, np.searchsorted(edges, r.ravel(), side="right").reshape(shape) - 1


def check_scale(cap, ch, lut):
    """the measured exposure ratios, checked on the photos themselves, for each pair of neighbouring exposures.
    Each number is light at the longer exposure / light at the shorter one, each divided by its measured exposure,
    so it should be 1.
      region   every pixel of the area where the smoothed picture of the longer exposure (Gaussian, 10 px) lies
               between light 2 and 4 of 16; with it the share of those pixels that are clipped in the longer exposure
               and the share that are at black in the shorter one (both make the number too large)
      picked   pixels picked in photo 1 of the longer exposure (light 7 to 12) and measured in photo 2 of both
      reverse  pixels picked in photo 1 of the shorter exposure (light 1 to 1.8) and measured in photo 2 of both
    If the speckle pattern changes between the two exposures, "picked" comes out above 1 and "reverse" below 1."""
    ex = cap["exposures"]
    out = []
    for i in range(len(ex) - 1):
        ta, tb = lut[ex[i]["fourcc"]]["table"], lut[ex[i + 1]["fourcc"]]["table"]
        ra, rb = ex[i]["relative_light_measured"], ex[i + 1]["relative_light_measured"]
        gi1, gi2, gj1, gj2 = grey(cap, ch, i, 1), grey(cap, ch, i, 2), grey(cap, ch, i + 1, 1), grey(cap, ch, i + 1, 2)
        li1, li2, lj1, lj2 = ta[gi1], ta[gi2], tb[gj1], tb[gj2]
        row = {"pair": "%s to %s" % (ex[i]["tag"], ex[i + 1]["tag"])}
        m = (lj1 >= 7.0) & (lj1 <= 12.0) & (gj2 < CLIP)
        if m.sum() >= 100:
            row.update(pixels=int(m.sum()), ratio=float((lj2[m].sum() / rb) / (li2[m].sum() / ra)))
        m = (li1 >= 1.0) & (li1 <= 1.8) & (gj1 < CLIP) & (gj2 < CLIP)
        if m.sum() >= 100:
            row.update(reverse_pixels=int(m.sum()), reverse=float((lj2[m].sum() / rb) / (li2[m].sum() / ra)))
        sm = blur(0.5 * (lj1 + lj2), 10.0)
        reg = (sm >= 2.0) & (sm <= 4.0)
        if reg.sum() >= 1000:
            black = lut[ex[i]["fourcc"]]["black"]
            row.update(region_pixels=int(reg.sum()), region=float(((lj1 + lj2)[reg].sum() / rb) / ((li1 + li2)[reg].sum() / ra)),
                       region_clipped=float(((gj1 >= CLIP) | (gj2 >= CLIP))[reg].mean()),
                       region_at_black=float(((gi1 <= black) | (gi2 <= black))[reg].mean()))
        if len(row) > 1:
            out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# first look


def centre(light):
    x, y = peak(light, 16)
    yy, xx = np.indices(light.shape)
    for rad in (60, 45, 35, 35, 35):
        m = light * (np.hypot(yy - y, xx - x) < rad)
        y, x = float((m * yy).sum() / m.sum()), float((m * xx).sum() / m.sum())
    return x, y


def look(cap, ch, lut):
    ex = cap["exposures"]
    sigma = 12.0 if cap["session_group"] == 1 else 20.0        # about 2.7 grain widths in either group
    (l1, u1, c1), (l2, u2, c2) = merged(cap, ch, 1, lut), merged(cap, ch, 2, lut)
    light, used, clipped = 0.5 * (l1 + l2), np.minimum(u1, u2), c1 | c2
    cx, cy = centre(light)
    r, ib = ring_index(light.shape, cx, cy)
    inside = r < R_TOTAL
    total = float(light[inside].sum())
    last = len(ex) - 1
    floor = lut[ex[last]["fourcc"]]["floor"] / ex[last]["relative_light_measured"]    # a pixel at black holds less than this
    dark = (used == last) & (light == 0)
    n = len(EDGES) - 1
    ok = (ib >= 0) & (ib < n)
    cnt = np.bincount(ib[ok], minlength=n)
    mean = np.bincount(ib[ok], light[ok], minlength=n) / np.maximum(cnt, 1)
    med = np.array([np.median(light[ib == k]) if cnt[k] else np.nan for k in range(n)])
    sdark = np.bincount(ib[ok], dark[ok].astype(float), minlength=n) / np.maximum(cnt, 1)
    uex = np.array([np.median(used[ib == k]) if cnt[k] else -1 for k in range(n)])
    res = {"cx": cx, "cy": cy, "total": total, "hidden_at_most": float(floor * dark[inside].sum()),
           "clipped_shortest": int(clipped.sum()), "peak_light": float(light.max()), "floor_per_pixel": floor,
           "share_beyond": {str(s): float(light[inside & (r >= s)].sum() / total) for s in SHARES},
           "median_share_beyond": {}, "rings": {"mean": mean.tolist(), "median": med.tolist(), "pixels": cnt.tolist(),
                                                "share_dark": sdark.tolist(), "exposure": uex.tolist()}}
    # the same shares from the median around each 1 px ring, times its area: a ray of the lens's star does not count
    rb = np.floor(r).astype(int)
    medr = np.array([np.median(light[rb == k]) for k in range(R_TOTAL)])
    area = np.bincount(rb[inside], minlength=R_TOTAL)[:R_TOTAL]
    tot_m = float((medr * area).sum())
    res["median_total"] = tot_m
    for s in SHARES:
        res["median_share_beyond"][str(s)] = float((medr[s:] * area[s:]).sum() / tot_m) if tot_m > 0 else float("nan")
    # beam radius (meaningful on the steel) and speckle
    res["beam_radius_px"] = ap.beam_radius(np.where(~clipped, light, light.max()), cx, cy)
    res["speckle"] = speckle(cap, ch, lut, r, sigma)
    return res


def blur(img, s):
    fy, fx = np.fft.fftfreq(img.shape[0])[:, None], np.fft.rfftfreq(img.shape[1])[None, :]
    return np.fft.irfft2(np.fft.rfft2(img) * np.exp(-2 * np.pi ** 2 * s ** 2 * (fx ** 2 + fy ** 2)), img.shape)


def speckle(cap, ch, lut, r, sigma, lo=1.5, hi=3.5):
    """speckle contrast in single photos, one exposure at a time (normal format only). Only the part of the picture
    is used where the mean of the neighbourhood (Gaussian, sigma px) lies between light lo and hi of that exposure
    (grey levels about 57 to 120): the same grey levels for every piece and exposure, away from the dark floor and
    from clipping, and bright enough that camera noise is small against speckle. K^2 = mean of (light / neighbourhood
    mean - 1)^2 for each photo; "pair" multiplies the residuals of the two photos, which keeps only the pattern that
    both share (the photos are about 0.3 s apart); match = pair / geometric mean of the two."""
    out = []
    for i, e in enumerate(cap["exposures"]):
        if e["fourcc"] != "YUY2":
            continue
        tab = lut[e["fourcc"]]["table"]
        g1, g2 = grey(cap, ch, i, 1), grey(cap, ch, i, 2)
        a, b = tab[g1], tab[g2]
        m = blur(0.5 * (a + b), sigma)
        reg = (m >= lo) & (m <= hi) & (r >= 12) & (r < R_TOTAL)
        n = int(reg.sum())
        if n < 500:
            continue
        ra, rb = a[reg] / m[reg] - 1.0, b[reg] / m[reg] - 1.0
        k1, k2, kp = float((ra ** 2).mean()), float((rb ** 2).mean()), float((ra * rb).mean())
        out.append({"exposure": e["tag"], "pixels": n, "mean_radius_px": float(r[reg].mean()), "k2_photo1": k1, "k2_photo2": k2,
                    "k2_pair": kp, "match": kp / float(np.sqrt(k1 * k2)),
                    "share_clipped": float(((g1 >= CLIP) | (g2 >= CLIP))[reg].mean()),
                    "share_at_black": float(((g1 == 0) | (g2 == 0))[reg].mean())})
    return out


def clean(x):
    """numbers that are not finite become null, so the file is plain JSON"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def main(a):
    lut = luts(a.root)
    caps = captures(a.root)
    out = {"captures": [], "scale_check": []}
    for c in caps:
        rec = {"id": c["id"], "object": c["object"], "material": c["material"], "pose": c["pose"], "group": c["session_group"],
               "started": c["started"], "files": check_files(c), "dark": check_dark(c, lut), "pairs": check_pairs(c, lut), "lasers": {}}
        for ch in c["channels"]:
            L = look(c, ch, lut)
            rec["lasers"][str(ch)] = L
            for row in check_scale(c, ch, lut):
                out["scale_check"].append(dict(row, id=c["id"], laser=ch))
            sp = "  ".join("%s: K %.2f/%.2f pair %.2f n %d" % (q["exposure"], np.sqrt(q["k2_photo1"]), np.sqrt(q["k2_photo2"]),
                                                             np.sqrt(max(q["k2_pair"], 0)), q["pixels"]) for q in L["speckle"])
            print("%-32s L%d  centre %6.1f,%6.1f  total %9.0f  beyond 40 px %5.1f %% (median %5.1f %%)  hidden <= %5.1f %%  clipped %3d | %s"
                  % (c["id"], ch, L["cx"], L["cy"], L["total"], 100 * L["share_beyond"]["40"], 100 * L["median_share_beyond"]["40"],
                     100 * L["hidden_at_most"] / L["total"], L["clipped_shortest"], sp))
        out["captures"].append(rec)
    out["ring_edges_px"] = EDGES.tolist()
    out["beam_radius_px_on_steel"] = {"%s laser %s" % (r["id"], ch): L["beam_radius_px"] for r in out["captures"] if r["material"] == "metal"
                                      for ch, L in r["lasers"].items()}
    print("beam radius on the steel (px):", {k: round(v, 1) for k, v in out["beam_radius_px_on_steel"].items()})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "first_look.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(clean(out), fh, indent=1)
    print("written:", os.path.join(a.out, "first_look.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="the unpacked folder wave_pilot (outside this repository)")
    p.add_argument("--out", default="../../results/e12")
    main(p.parse_args())
