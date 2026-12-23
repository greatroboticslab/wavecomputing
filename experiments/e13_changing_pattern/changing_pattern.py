r"""E13: why does the speckle pattern change inside a glow? Plan: lab notebook entry (aq).

    python -P changing_pattern.py selftest --out ../../results/e13          synthetic photos with a known answer
    python -P changing_pattern.py switch <folder wave_pilot> --out ...      test 1: same delay against crossed delay
    python -P changing_pattern.py stay <folder wave_pilot> --out ...        test 2: a laser that stays on
    python -P changing_pattern.py rings <folder wave_pilot> --out ...       for test 3: the match by distance from the centre
    python -P changing_pattern.py cache <folder wave_pilot> --cache <dir>   the patterns, cut out around each spot (private, outside the repo)
    python -P changing_pattern.py null --cache <dir> --out ...              photos of different pieces: what the measure gives for no match

The photos are private lab data and stay outside this repository; numbers only are written.

In the capture of 22 December every laser was switched on anew for every exposure: laser on, 0.4 s, photo 1, about
0.3 s, photo 2, laser off; the next exposure of the same laser came 5 to 6 s later. So two photos of one spot can have
    the same switch-on, delays 0.4 and 0.7 s                          "within"
    different switch-ons 5 to 6 s apart, the same delay               "same delay"
    different switch-ons 5 to 6 s apart, delays 0.4 and 0.7 s         "crossed"
A laser that warms up after every switch-on in the same way makes "same delay" the most alike. A piece that moves or
settles, or a laser that comes on at a random wavelength, makes the two kinds with different switch-ons equally alike
and less alike than "within".

How alike: the correlation coefficient of (light / neighbourhood mean - 1) of two photos over the same pixels. The
neighbourhood mean is the spot's radial profile times a Gaussian blur of (light / profile), so that the slope of the
spot itself does not count as a pattern. Camera noise and the dark floor lower every correlation; dividing by
sqrt(within at the shorter exposure x within at the longer one) takes that out.
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "e12_real_pilot"))
import first_look as fl  # noqa: E402

R_MIN, R_MAX = 12.0, 250.0
WINDOW = (2.0, 5.0)              # mean light (of 16) of the neighbourhood in the longer exposure
MIN_PIXELS = 400
SECTORS = 12
GLOWING = ("white plastic 02", "white plastic 01", "pink foam block 01", "white foam piece 01")
# the camera's measured tone curve in the normal format (camera_scale/tone_curve_full.json), for the self-test
CURVE = {"light": [0.157, 0.255, 0.318, 0.384, 0.511, 0.568, 0.636, 0.707, 1.0, 1.414, 2.0, 2.828, 4.0, 5.657, 8.0, 11.314, 16.0],
         "level": [0.0, 4.1, 6.8, 9.0, 16.5, 18.6, 22.1, 24.4, 38.5, 54.4, 75.5, 101.8, 131.2, 164.0, 196.2, 229.6, 255.0]}


# ---------------------------------------------------------------------------------------------------------------------
# the measure


def sigma_of(group):
    return 12.0 if group == 1 else 20.0           # as in E12: about 2.7 grain widths in either group


def profile(light, r):
    """the spot's mean brightness against distance, smooth, as an image"""
    k = np.floor(r / 3.0).astype(int)
    n = np.bincount(k.ravel())
    p = np.bincount(k.ravel(), light.ravel()) / np.maximum(n, 1)
    x = (np.arange(len(p)) + 0.5) * 3.0
    pos = p > 0
    if pos.sum() < 3:
        return np.ones_like(light)
    return np.exp(np.interp(r, x[pos], np.log(p[pos])))


def residual(light, prof, sigma):
    q = light / prof
    b = np.maximum(fl.blur(q, sigma), 1e-6)
    return q / b - 1.0, b * prof


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).mean() * (b * b).mean())
    return float((a * b).mean() / d) if d > 0 else float("nan")


def six(a1, a2, b1, b2, reg):
    """within the shorter exposure, within the longer one, same delay (1-1, 2-2), crossed (1-2, 2-1)"""
    p = [x[reg] for x in (a1, a2, b1, b2)]
    return np.array([corr(p[0], p[1]), corr(p[2], p[3]), corr(p[0], p[2]), corr(p[1], p[3]), corr(p[0], p[3]), corr(p[1], p[2])])


def summary(c):
    wa, wb, s11, s22, x12, x21 = c
    ref = np.sqrt(wa * wb) if wa > 0 and wb > 0 else np.nan
    s, x = 0.5 * (s11 + s22), 0.5 * (x12 + x21)
    return {"within_short": wa, "within_long": wb, "same_delay": s, "crossed": x, "difference": s - x,
            "same_delay_over_within": s / ref, "crossed_over_within": x / ref}


def with_error(a1, a2, b1, b2, reg, phi):
    """the numbers of summary() and their standard errors, from leaving out one twelfth of the turn at a time"""
    full = summary(six(a1, a2, b1, b2, reg))
    sec = np.floor((phi + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    reps = [summary(six(a1, a2, b1, b2, reg & (sec != k))) for k in range(SECTORS)]
    err = {k: float(np.sqrt((SECTORS - 1) / SECTORS * np.sum((np.array([q[k] for q in reps]) - np.mean([q[k] for q in reps])) ** 2))) for k in full}
    return full, err


# ---------------------------------------------------------------------------------------------------------------------
# test 1: same delay against crossed delay


def geometry(shape, cx, cy):
    yy, xx = np.indices(shape)
    return np.hypot(xx - cx, yy - cy), np.arctan2(yy - cy, xx - cx)


def spot(cap, ch, lut):
    (l1, _, _), (l2, _, _) = fl.merged(cap, ch, 1, lut), fl.merged(cap, ch, 2, lut)
    light = 0.5 * (l1 + l2)
    cx, cy = fl.centre(light)
    r, phi = geometry(light.shape, cx, cy)
    return light, r, phi


def switch(a):
    lut = fl.luts(a.root)
    rows = []
    for cap in fl.captures(a.root):
        ex, sig = cap["exposures"], sigma_of(cap["session_group"])
        normal = [i for i, e in enumerate(ex) if e["fourcc"] == "YUY2"]
        for ch in cap["channels"]:
            light, r, phi = spot(cap, ch, lut)
            prof = profile(light, r)
            res = {}
            for i in normal:
                tab = lut["YUY2"]["table"]
                res[i] = [residual(tab[fl.grey(cap, ch, i, f)], prof, sig) for f in (1, 2)]
            for i, j in zip(normal[:-1], normal[1:]):
                mb = 0.5 * (res[j][0][1] + res[j][1][1])
                reg = (mb >= WINDOW[0]) & (mb <= WINDOW[1]) & (r >= R_MIN) & (r < R_MAX)
                n = int(reg.sum())
                if n < MIN_PIXELS:
                    continue
                full, err = with_error(res[i][0][0], res[i][1][0], res[j][0][0], res[j][1][0], reg, phi)
                rows.append(dict(id=cap["id"], object=cap["object"], group=cap["session_group"], pose=cap["pose"], laser=ch,
                                 step="%s to %s" % (ex[i]["tag"], ex[j]["tag"]), pixels=n, mean_radius_px=float(r[reg].mean()),
                                 error=err, **full))
                q = rows[-1]
                print("%-32s L%d %-16s r %5.1f n %6d  within %.2f %.2f  same %.2f  crossed %.2f  diff %+.2f (%.2f)  same/within %.2f  crossed/within %.2f"
                      % (q["id"], ch, q["step"], q["mean_radius_px"], n, q["within_short"], q["within_long"], q["same_delay"], q["crossed"],
                         q["difference"], err["difference"], q["same_delay_over_within"], q["crossed_over_within"]), flush=True)
    write(a.out, "switch.json", {"window_light": WINDOW, "rows": rows, "verdict": judge(rows)})


def judge(rows):
    """the rules of the plan, applied"""
    def spots(objs):
        out = {}
        for q in rows:
            if q["object"] in objs:
                out.setdefault((q["id"], q["laser"]), []).append(q)
        return out

    def table(objs):
        sp = spots(objs)
        d = np.array([np.average([q["difference"] for q in v], weights=[q["pixels"] for q in v]) for v in sp.values()])
        s = np.array([np.average([q["same_delay_over_within"] for q in v], weights=[q["pixels"] for q in v]) for v in sp.values()])
        x = np.array([np.average([q["crossed_over_within"] for q in v], weights=[q["pixels"] for q in v]) for v in sp.values()])
        if not len(d):
            return {"spots": 0}
        rng = np.random.default_rng(0)
        flips = np.array(np.meshgrid(*[[1, -1]] * len(d))).reshape(len(d), -1).T if len(d) <= 12 else rng.choice([1, -1], (200000, len(d)))
        p = float(((flips * d).mean(1) >= d.mean() - 1e-12).mean())
        return {"spots": len(d), "difference_median": float(np.median(d)), "difference_above_zero": int((d > 0).sum()), "p_sign_flip": p,
                "same_delay_over_within_median": float(np.median(s)), "crossed_over_within_median": float(np.median(x)),
                "difference_per_spot": d.tolist()}
    out = {"solid white block": table(GLOWING[:1])}
    for name in sorted({q["object"] for q in rows}):
        out[name] = table((name,))
    m = out["solid white block"]
    if m["spots"]:
        laser = m["difference_above_zero"] == m["spots"] and m["same_delay_over_within_median"] > 1.0
        moves = m["same_delay_over_within_median"] < 0.9 and abs(m["difference_median"]) < 0.05 and 0 < m["difference_above_zero"] < m["spots"]
        out["rule"] = "laser" if laser else "piece or random laser" if moves else "not settled"
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# test 2: a laser that stays on (the rig's format test on the white table, and its exposure check on table and steel)


def stay(a):
    lut = fl.luts(a.root)
    from PIL import Image
    out = []

    def load(p):
        return np.asarray(Image.open(p).convert("RGB"))[..., 2]

    def series(name, laser, frames, sig, window):
        """frames: list of (setting number, relative light, format, [paths]). The region is fixed for the whole series: where the
        neighbourhood mean of the brightest setting lies in `window`"""
        L = [(k, rel, [lut[f]["table"][load(p)] for p in ps]) for k, rel, f, ps in frames]
        ref = np.mean(L[-1][2], 0)
        cx, cy = fl.centre(np.mean(L[0][2], 0))
        r, phi = geometry(ref.shape, cx, cy)
        prof = profile(np.mean([np.mean(x, 0) / rel for _, rel, x in L], 0), r)
        R = [[residual(x, prof, sig) for x in xs] for _, _, xs in L]
        mb = np.mean([q[1] for q in R[-1]], 0)
        reg = (mb >= window[0]) & (mb <= window[1]) & (r >= 6) & (r < R_MAX)
        n = int(reg.sum())
        rec = {"series": name, "laser": laser, "pixels": n, "mean_radius_px": float(r[reg].mean()) if n else None, "settings": len(L)}
        if n >= MIN_PIXELS:
            V = [[q[0][reg] for q in xs] for xs in R]
            within = [np.mean([corr(V[k][i], V[k][j]) for i in range(len(V[k])) for j in range(i + 1, len(V[k]))]) if len(V[k]) > 1 else None for k in range(len(V))]
            m = np.full((len(V), len(V)), np.nan)
            for p in range(len(V)):
                for q in range(p + 1, len(V)):
                    m[p, q] = np.mean([corr(x, y) for x in V[p] for y in V[q]])
            rec.update(within=within, match=[[None if not np.isfinite(v) else float(v) for v in row] for row in m],
                       neighbours=[float(m[k, k + 1]) for k in range(len(V) - 1)])
            if within[0] is not None:
                rec["neighbours_over_within"] = [float(m[k, k + 1] / np.sqrt(within[k] * within[k + 1])) for k in range(len(V) - 1)]
            print("%-22s laser %d  n %5d  r %4.1f px  neighbours %s   within %s" % (name, laser, n, rec["mean_radius_px"],
                  " ".join("%.2f" % v for v in rec.get("neighbours_over_within", rec["neighbours"])),
                  " ".join("-" if v is None else "%.2f" % v for v in within)), flush=True)
        else:
            print("%-22s laser %d  only %d pixels in the window: not used" % (name, laser, n))
        out.append(rec)

    with open(os.path.join(a.root, "camera_scale", "exposure_scale.json"), encoding="utf-8") as fh:
        rel = {int(k): float(v) for k, v in json.load(fh)["relative_light"].items()}
    F = os.path.join(a.root, "check", "formats")
    for ch in (1, 2, 4):
        fr = []
        for k, e in enumerate((-13, -12, -11, -10, -9, -8, -7)):
            ps = sorted(glob.glob(os.path.join(F, "laser%d_MJPG_e%+d_g16_f*.png" % (ch, e))))
            if ps:
                fr.append((k, rel[e - 100], "MJPG", ps))
        series("format test, table", ch, fr, 8.0, (2.0, 6.0))
    for surf, name in (("white_table", "exposure check, table"), ("bare_metal", "exposure check, steel")):
        for ch in (1, 2, 4):
            fr = [(k, rel[e], "YUY2", [os.path.join(a.root, "check", surf, "check_ch%d_e%+d.png" % (ch, e))]) for k, e in enumerate((-13, -12, -5, -9, -7))]
            series(name, ch, fr, 8.0, (2.0, 6.0))
    write(a.out, "stay.json", {"series": out})


# ---------------------------------------------------------------------------------------------------------------------
# for test 3: the match of the two photos of a setting, ring by ring

RINGS = np.array([12, 16, 20, 25, 30, 36, 42, 50, 60, 70, 80, 95, 110, 130, 150, 175, 200, 230, 250], float)


def rings(a):
    """per spot and ring: the match of the two photos of a setting (within), pooled over the exposures in which the
    ring's mean light lies between 0.6 and 5 of 16, and the ring's mean brightness from the merged light"""
    lut = fl.luts(a.root)
    rows = []
    for cap in fl.captures(a.root):
        ex, sig = cap["exposures"], sigma_of(cap["session_group"])
        for ch in cap["channels"]:
            light, r, phi = spot(cap, ch, lut)
            prof = profile(light, r)
            total = float(light[r < R_MAX].sum())
            V = {}
            for i, e in enumerate(ex):
                if e["fourcc"] == "YUY2":
                    V[i] = [residual(lut["YUY2"]["table"][fl.grey(cap, ch, i, f)], prof, sig) for f in (1, 2)]
            sec = np.floor((phi + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
            rec = {"id": cap["id"], "object": cap["object"], "group": cap["session_group"], "pose": cap["pose"], "laser": ch, "total": total, "rings": []}
            for lo, hi in zip(RINGS[:-1], RINGS[1:]):
                ring = (r >= lo) & (r < hi)
                bright = float(light[ring].mean())
                num, den, reps, used = 0.0, 0.0, np.zeros((SECTORS, 2)), []
                for i, (p, q) in V.items():
                    lev = bright * ex[i]["relative_light_measured"]
                    if not 0.6 <= lev <= 5.0:
                        continue
                    x, y = p[0], q[0]
                    num += float((x[ring] * y[ring]).sum())
                    den += float(np.sqrt((x[ring] ** 2).sum() * (y[ring] ** 2).sum()))
                    for k in range(SECTORS):
                        m = ring & (sec != k)
                        reps[k] += (x[m] * y[m]).sum(), np.sqrt((x[m] ** 2).sum() * (y[m] ** 2).sum())
                    used.append(ex[i]["tag"])
                d = {"from": lo, "to": hi, "radius": float(r[ring].mean()), "light_per_total": bright / total, "pixels": int(ring.sum()), "exposures": used}
                if used:
                    jk = reps[:, 0] / reps[:, 1]
                    d.update(match=num / den, error=float(np.sqrt((SECTORS - 1) / SECTORS * ((jk - jk.mean()) ** 2).sum())))
                rec["rings"].append(d)
            rows.append(rec)
            print("%-32s L%d " % (cap["id"], ch) + " ".join("--" if "match" not in d else "%.2f" % d["match"] for d in rec["rings"]), flush=True)
    write(a.out, "rings.json", {"ring_edges_px": RINGS.tolist(), "spots": rows})


# ---------------------------------------------------------------------------------------------------------------------
# the patterns of every photo, cut out around the spot's centre and kept outside the repository; and the empirical zero

HALF = 250


def cut(cap, ch, root):
    """residuals and neighbourhood means of all photos of one spot, on a common grid centred on the spot (whole pixels)"""
    lut = fl.luts(root)
    light, r, phi = spot(cap, ch, lut)
    prof = profile(light, r)
    y0, x0 = np.unravel_index(np.argmin(r), r.shape)
    ys, xs = slice(max(y0 - HALF, 0), y0 + HALF + 1), slice(max(x0 - HALF, 0), x0 + HALF + 1)
    off = (HALF - (y0 - ys.start), HALF - (x0 - xs.start))
    res, mean = {}, {}
    for i, e in enumerate(cap["exposures"]):
        for f in (1, 2):
            q, m = residual(lut[e["fourcc"]]["table"][fl.grey(cap, ch, i, f)], prof, sigma_of(cap["session_group"]))
            for store, img in ((res, q), (mean, m)):
                big = np.full((2 * HALF + 1, 2 * HALF + 1), np.nan, np.float32)
                c = img[ys, xs]
                big[off[0]:off[0] + c.shape[0], off[1]:off[1] + c.shape[1]] = c
                store["%d%d" % (i + 1, f)] = big
    return res, mean


def cache_one(job):
    cap, ch, root, folder = job
    res, mean = cut(cap, ch, root)
    np.savez(os.path.join(folder, "%s_L%d.npz" % (cap["id"], ch)), **{"r" + k: v.astype(np.float16) for k, v in res.items()},
             **{"m" + k: v.astype(np.float16) for k, v in mean.items()})
    return cap["id"], ch


def cache(a):
    os.makedirs(a.cache, exist_ok=True)
    caps = fl.captures(a.root)
    with Pool(a.jobs) as p:
        done = p.map(cache_one, [(c, ch, a.root, a.cache) for c in caps for ch in c["channels"]])
    with open(os.path.join(a.cache, "index.json"), "w", encoding="utf-8") as fh:
        json.dump([{"id": c["id"], "object": c["object"], "group": c["session_group"], "pose": c["pose"], "laser": ch, "started": c["started"],
                    "light": [e["relative_light_measured"] for e in c["exposures"]]} for c in caps for ch in c["channels"]], fh)
    print(len(done), "spots cut out into", a.cache)


def load(folder, q):
    with np.load(os.path.join(folder, "%s_L%d.npz" % (q["id"], q["laser"]))) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def grid():
    ax = np.arange(2 * HALF + 1) - HALF
    return np.hypot(*np.meshgrid(ax, ax))


def null_one(job):
    """photo 1 of one piece against photo 1 of another, same laser and group, centres on top of each other, pixels where both have a
    neighbourhood mean between light 0.6 and 5; every pair of normal-format exposures"""
    folder, p, q = job
    P, Q, r = load(folder, p), load(folder, q), grid()
    out = []
    for i in "234":
        for j in "234":
            mp, mq = P["m%s1" % i], Q["m%s1" % j]
            reg = (mp >= 0.6) & (mp <= 5) & (mq >= 0.6) & (mq <= 5) & (r >= R_MIN) & (r < R_MAX)
            if reg.sum() >= 1000:
                out.append({"a": p["id"], "b": q["id"], "laser": p["laser"], "pixels": int(reg.sum()), "radius": float(r[reg].mean()),
                            "match": corr(P["r%s1" % i][reg], Q["r%s1" % j][reg])})
    return out


def null(a):
    with open(os.path.join(a.cache, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    jobs = [(a.cache, p, q) for n, p in enumerate(idx) for q in idx[n + 1:]
            if p["laser"] == q["laser"] and p["group"] == q["group"] and p["object"] != q["object"]]
    with Pool(a.jobs) as pool:
        rows = sum(pool.map(null_one, jobs, chunksize=4), [])
    names = {q["id"]: q["object"] for q in idx}
    compact = ("bare stainless steel 01", "dark plastic 01")
    out = {"rows": len(rows)}
    for label, keep in (("both pieces glow", lambda q: names[q["a"]] in GLOWING and names[q["b"]] in GLOWING),
                        ("one or none glows", lambda q: not (names[q["a"]] in GLOWING and names[q["b"]] in GLOWING)),
                        ("steel or dark plastic, both", lambda q: names[q["a"]] in compact and names[q["b"]] in compact)):
        v = np.array([q["match"] for q in rows if keep(q)])
        if len(v):
            out[label] = {"pairs": len(v), "median": float(np.median(v)), "from": float(np.quantile(v, 0.05)), "to": float(np.quantile(v, 0.95))}
            print("%-30s %5d pairs   match median %+.3f, 5%% to 95%%: %+.3f to %+.3f" % (label, len(v), np.median(v), np.quantile(v, 0.05), np.quantile(v, 0.95)))
    v = [q for q in rows]
    for lo, hi in ((12, 25), (25, 40), (40, 70), (70, 250)):
        w = np.array([q["match"] for q in v if lo <= q["radius"] < hi])
        if len(w):
            out["mean radius %d to %d px" % (lo, hi)] = {"pairs": len(w), "median": float(np.median(w)), "from": float(np.quantile(w, 0.05)), "to": float(np.quantile(w, 0.95))}
            print("mean radius %3d to %3d px        %5d pairs   match median %+.3f, 5%% to 95%%: %+.3f to %+.3f" % (lo, hi, len(w), np.median(w), np.quantile(w, 0.05), np.quantile(w, 0.95)))
    write(a.out, "null.json", out)


# ---------------------------------------------------------------------------------------------------------------------
# self-test: photos made with a known answer


def field(shape, grain, rng):
    """a random field with the speckle of a round lens opening; grain = first dark ring of its spot, in pixels"""
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]
    ap = np.hypot(fy, fx) <= 1.22 / (2 * grain)
    f = np.fft.ifft2(np.fft.fft2(rng.normal(size=shape) + 1j * rng.normal(size=shape)) * ap)
    return f / np.sqrt((np.abs(f) ** 2).mean())


def photo(I, rng, noise=1.0):
    """light (16 = top) to an 8-bit photo through the measured tone curve"""
    lev = np.interp(I, CURVE["light"], CURVE["level"], left=0.0, right=255.0)
    return np.clip(np.round(lev + noise * rng.normal(size=I.shape) * (lev > 0)), 0, 255).astype(np.uint8)


def selftest(a):
    """three worlds, each with the same spot; true matches of the light itself: within, same delay, crossed"""
    rng = np.random.default_rng(13)
    shape = (560, 560)
    r, phi = geometry(shape, 279.5, 279.5)
    prof0 = 60 * np.exp(-2 * r ** 2 / 30.0 ** 2) + 8.0 * np.exp(-r / 22.0) + 0.9 * np.exp(-r / 80.0)     # light at the longer exposure
    tab = np.interp(np.arange(256), CURVE["level"], CURVE["light"])
    tab[0] = 0.0
    ratio = 5.9
    worlds = {"still": (1.0, 1.0, 1.0), "laser warms up": (0.35, 0.90, 0.35), "piece moves": (0.60, 0.30, 0.30), "random wavelength": (0.60, 0.05, 0.05)}
    out = {}
    for name, (w, s, x) in worlds.items():
        # four photos A1, A2 (shorter), B1, B2 (longer); field correlations = square roots of the matches
        C = np.array([[1, w, s, x], [w, 1, x, s], [s, x, 1, w], [x, s, w, 1]], float)
        ev, U = np.linalg.eigh(np.sqrt(C))
        ev = np.maximum(ev, 0)
        root = U * np.sqrt(ev)
        real = root @ root.T
        real = (real / np.sqrt(np.outer(np.diag(real), np.diag(real)))) ** 2                              # what the mixing gives
        acc = []
        for rep in range(a.reps):
            I = np.zeros((4,) + shape)
            for pol in range(2):                                                                          # two polarisations: K = 0.7
                f = np.stack([field(shape, 4.2, rng) for _ in range(4)])
                f = np.tensordot(root, f, 1)
                I += 0.5 * np.abs(f) ** 2
            ph = [tab[photo(I[k] * prof0 / (ratio if k < 2 else 1.0), rng)] for k in range(4)]
            light = 0.25 * (ph[0] * ratio + ph[1] * ratio + ph[2] + ph[3])
            pr = profile(light, r)
            R = [residual(p, pr, 12.0) for p in ph]
            mb = 0.5 * (R[2][1] + R[3][1])
            reg = (mb >= WINDOW[0]) & (mb <= WINDOW[1]) & (r >= R_MIN) & (r < R_MAX)
            full, err = with_error(R[0][0], R[1][0], R[2][0], R[3][0], reg, phi)
            acc.append(dict(full, pixels=int(reg.sum()), err=err["difference"]))
        mean = {k: float(np.mean([q[k] for q in acc])) for k in acc[0]}
        sd = float(np.std([q["difference"] for q in acc], ddof=1))
        out[name] = {"true": {"within": float(real[0, 1]), "same_delay": float(real[0, 2]), "crossed": float(real[0, 3])}, "measured": mean,
                     "spread_of_the_difference": sd}
        print("%-18s true within %.2f same %.2f crossed %.2f | measured %.2f %.2f, same %.2f, crossed %.2f | same/within %.2f (true %.2f) crossed/within %.2f (true %.2f) | "
              "difference %+.3f, spread %.3f, its error estimate %.3f, pixels %d"
              % (name, real[0, 1], real[0, 2], real[0, 3], mean["within_short"], mean["within_long"], mean["same_delay"], mean["crossed"],
                 mean["same_delay_over_within"], real[0, 2] / real[0, 1], mean["crossed_over_within"], real[0, 3] / real[0, 1], mean["difference"], sd, mean["err"],
                 mean["pixels"]), flush=True)
    write(a.out, "selftest.json", out)


def write(folder, name, d):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(fl.clean(d), fh, indent=1)
    print("written:", os.path.join(folder, name))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["selftest", "switch", "stay", "rings", "cache", "null"])
    p.add_argument("root", nargs="?", help="the unpacked folder wave_pilot (outside this repository)")
    p.add_argument("--out", default="../../results/e13")
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--cache", help="folder for the cut-out patterns (private: outside this repository)")
    p.add_argument("--jobs", type=int, default=5)
    a_ = p.parse_args()
    {"selftest": selftest, "switch": switch, "stay": stay, "rings": rings, "cache": cache, "null": null}[a_.step](a_)
