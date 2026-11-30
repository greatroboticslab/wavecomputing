r"""Analysis of a wave-method pilot capture (the folders written by capture/wave_pilot_capture.py), real or synthetic.

    python -P analyze_pilot.py D:\wave_pilot --out results --reference "bare metal 01"

For every capture folder (one object, one pose) and every laser:
  1. camera response: the tone curve (a power law, "gamma") is estimated from the exposure bracket itself, by comparing
     the same pixels in two exposures whose ratio is known;
  2. the exposures are merged: every pixel takes the longest exposure in which it is not clipped; the lasers-off frame of
     the same exposure is subtracted; two merged frames come out (frame 1 and frame 2 of every setting);
  3. surface print is divided out with the lit frame (lasers off, room light on), if the capture has one;
  4. the spot's centre and the smooth trend of its brightness are fitted, and in rings around the centre the speckle
     contrast K^2 is the mean product of the two frames' residuals (camera noise is independent between frames, speckle
     is not);
  5. per ring: K^2, the mean brightness (the spot's profile), the number of pixels.
With a bare-metal reference object (surface light only), M(r) = K^2_metal / K^2(r) is the number of speckle degrees of
freedom, and the beam radius is the 1/e^2 radius of the metal spot; radii are then given in beam radii.

The functions take plain arrays, so the synthetic study (make_synthetic.py) runs exactly this code.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

CLIP = 240                                   # 8-bit level from which a pixel counts as clipped
EDGES_W = np.round(np.arange(0.25, 3.51, 0.25), 2)   # ring edges in beam radii
BGR = {"ch1": 2, "ch2": 2, "ch4": 1}         # colour plane (OpenCV order) that carries each laser


# ---------------------------------------------------------------------------------------------------------------------
# camera response and exposure merge


def estimate_gamma(on, exposures):
    """on[e] = list of 8-bit frames taken at exposure e (log2 seconds). Returns gamma of V = L^(1/gamma), or None."""
    es = sorted(exposures)
    est = []
    for e1, e2 in zip(es[:-1], es[1:]):
        a = np.mean(on[e1], 0)
        b = np.mean(on[e2], 0)
        m = (a > 30) & (a < 200) & (b > 40) & (b < CLIP - 10)
        if m.sum() >= 50:
            est.append((e2 - e1) * np.log(2.0) / np.median(np.log(b[m] / a[m])))
    return float(np.median(est)) if est else None


def merge(on, off, exposures, gamma, frame):
    """laser-only image in linear units of the shortest exposure, from frame index `frame` of every exposure"""
    es = sorted(exposures)
    out = np.zeros(on[es[0]][frame].shape)
    done = np.zeros(out.shape, bool)
    for e in es[::-1]:
        v = on[e][frame].astype(float)
        o = off[e][min(frame, len(off[e]) - 1)].astype(float) if off and e in off else 0.0
        ok = (v < CLIP) & ~done
        lin = ((v / 255.0) ** gamma - (np.asarray(o) / 255.0) ** gamma) / 2.0 ** (e - es[0])
        out[ok] = lin[ok]
        done |= ok
    return out, done


def flat_field(lit, off, exposures, gamma):
    """surface print as a map with mean 1, from the lit frames (lasers off, room light on); None if there are none"""
    if not lit:
        return None
    es = sorted(e for e in exposures if e in lit)
    best, score = None, None
    for e in es:                                        # the exposure whose lit frame sits best in the camera's range
        med = np.median(np.mean(lit[e], 0))
        s = abs(med - 120)
        if np.mean(np.mean(lit[e], 0) >= CLIP) < 0.01 and (score is None or s < score):
            best, score = e, s
    if best is None:
        return None
    L = np.mean([(f.astype(float) / 255.0) ** gamma for f in lit[best]], 0)
    if off and best in off:
        L = L - np.mean([(f.astype(float) / 255.0) ** gamma for f in off[best]], 0)
    L = np.maximum(L, 1e-6)
    return L / L.mean()


# ---------------------------------------------------------------------------------------------------------------------
# spot geometry and ring statistics


def _blur(x, s):
    k = np.exp(-0.5 * (np.arange(-int(3 * s) - 1, int(3 * s) + 2) / s) ** 2)
    k /= k.sum()
    x = np.apply_along_axis(lambda r: np.convolve(np.pad(r, len(k) // 2, mode="edge"), k, mode="valid"), 0, x)
    return np.apply_along_axis(lambda r: np.convolve(np.pad(r, len(k) // 2, mode="edge"), k, mode="valid"), 1, x)


def centre(img, w=None, valid=None, bright=None):
    """centre of the spot: the brightest point of a heavily smoothed image, then the centroid of the light within 1.5
    beam radii (a bright speckle grain must not pull it).

    Pixels marked invalid are clipped in every exposure. Those the laser clipped (`bright`; by default all invalid
    pixels) are the brightest part of the spot: they count as a plateau at the brightest valid level, and the window
    of the centroid is widened until the plateau fills at most a third of it. Other invalid pixels count as dark.
    (Until lab notebook (x) all invalid pixels counted as dark: a core clipped beyond about half a beam radius then
    pulled the centre onto its own rim.)"""
    v = np.ones(img.shape, bool) if valid is None else valid
    b = ~v if bright is None else (bright & ~v)
    clipped = bool(b.any())
    scale = w if w else 0.12 * min(img.shape)
    pos = np.where(v, np.clip(img, 0, None), 0.0)
    if clipped:
        pos = np.where(b, pos.max() if v.any() else 1.0, pos)
    s = _blur(pos, max(1.0, 0.4 * scale))
    y, x = (float(a) for a in np.unravel_index(np.argmax(s), s.shape))
    yy, xx = np.indices(img.shape)
    R, steps = 1.5 * scale, 0
    while steps < (8 if clipped else 4):
        m = np.hypot(yy - y, xx - x) <= R
        if clipped and R < max(img.shape) and (b & m).sum() > 0.35 * m.sum():
            R *= 1.4
            continue
        wgt = pos * m
        if wgt.sum() <= 0:
            break
        x, y = float((wgt * xx).sum() / wgt.sum()), float((wgt * yy).sum() / wgt.sum())
        steps += 1
    return x, y


def _local_fit(y, w, sig, order):
    h = int(np.ceil(4 * sig))
    g = np.arange(-h, h + 1)
    ker = np.exp(-0.5 * (g / sig) ** 2)

    def mom(v, k):
        return np.convolve(np.pad(v, h, mode="edge"), (ker * g ** k)[::-1], mode="valid")
    n = order + 1
    S = [mom(w, k) for k in range(2 * order + 1)]
    T = [mom(w * y, k) for k in range(n)]
    M = np.stack([np.stack([S[i + j] for j in range(n)], -1) for i in range(n)], -2)
    M = M + 1e-9 * np.eye(n) * (1.0 + np.abs(M).max())
    return np.linalg.solve(M, np.stack(T, -1)[..., None])[..., 0, 0]


def spot_trend(img, cx, cy, w_px=20.0, valid=None):
    """a0(r) [1 + c2(r) cos 2phi + s2(r) sin 2phi]: log a0 is a local parabola fit to the log of the ring means (window
    0.15 beam radii); the 2-phi terms follow the oval glow of polarized light in a scattering material"""
    sig, sig_h = max(0.8, 0.15 * w_px), max(1.5, 0.25 * w_px)
    v = np.ones(img.shape, bool) if valid is None else valid
    yy, xx = np.indices(img.shape)
    ddx, ddy = xx - cx, yy - cy
    r = np.hypot(ddx, ddy)
    ph = np.arctan2(ddy, ddx)
    c2, s2 = np.cos(2 * ph), np.sin(2 * ph)
    rb = np.floor(r).astype(int).ravel()
    n = rb.max() + 1
    vv = v.ravel().astype(float)
    cnt = np.bincount(rb, vv, minlength=n)
    x = img.ravel() * vv
    a0 = np.bincount(rb, x, minlength=n) / np.maximum(cnt, 1)
    a2 = 2 * np.bincount(rb, x * c2.ravel(), minlength=n) / np.maximum(cnt, 1)
    b2 = 2 * np.bincount(rb, x * s2.ravel(), minlength=n) / np.maximum(cnt, 1)
    pos = np.maximum(a0, 1e-7 * max(a0.max(), 1e-30))
    a0s = np.exp(_local_fit(np.log(pos), cnt, sig, 2))
    taper = np.clip((np.arange(n) - 3) / 4.0, 0, 1)
    q2, p2 = _local_fit(a2 / pos, cnt, sig_h, 0) * taper, _local_fit(b2 / pos, cnt, sig_h, 0) * taper
    rc = np.arange(n) + 0.5
    return np.interp(r, rc, a0s) * (1 + np.interp(r, rc, q2) * c2 + np.interp(r, rc, p2) * s2), r


def beam_radius(img, cx, cy):
    """1/e^2 radius of a spot, from a straight-line fit of log brightness against r^2 down to 5% of the peak"""
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - cx, yy - cy)
    rb = np.floor(r).astype(int).ravel()
    prof = np.bincount(rb, img.ravel()) / np.maximum(np.bincount(rb), 1)
    rc = np.arange(len(prof)) + 0.5
    ok = prof > 0.05 * prof[:3].max()
    n = int(np.argmax(~ok)) if (~ok).any() else len(prof)
    if n < 3:
        return float("nan")
    slope = np.polyfit(rc[:n] ** 2, np.log(prof[:n]), 1)[0]
    return float(np.sqrt(-2.0 / slope)) if slope < 0 else float("nan")


def ring_stats(d1, d2, cx, cy, w_px, edges_w=EDGES_W, valid=None):
    """per ring: K^2 (cross-frame product of residuals), mean brightness, pixels. d2 may be None (one frame)."""
    two = d2 is not None
    v = np.ones(d1.shape, bool) if valid is None else valid
    mean = 0.5 * (d1 + d2) if two else d1
    trend, r = spot_trend(mean, cx, cy, w_px, v)
    t = np.maximum(trend, 1e-12)
    a = d1 / t - 1.0
    b = (d2 / t - 1.0) if two else a
    ib = np.searchsorted(edges_w * w_px, r.ravel()) - 1
    n = len(edges_w) - 1
    ok = (ib >= 0) & (ib < n) & v.ravel()
    cnt = np.bincount(ib[ok], minlength=n)
    k2 = np.bincount(ib[ok], (a * b).ravel()[ok], minlength=n) / np.maximum(cnt, 1)
    prof = np.bincount(ib[ok], mean.ravel()[ok], minlength=n) / np.maximum(cnt, 1)
    return k2, prof, cnt


def analyze(on, off, lit, exposures, gamma=None, w_px=None, edges_w=EDGES_W, min_pixels=30, min_signal=1e-3, centre_xy=None):
    """one laser of one capture. on/off/lit: {exposure: [frames]} of 8-bit arrays. Rings with fewer than min_pixels
    usable pixels, or dimmer than min_signal of the brightest ring, are returned as NaN. Without w_px the beam radius
    is measured on this spot (right only for the bare-metal reference). centre_xy = (x, y) puts the rings around a
    given point instead of searching for the spot's centre."""
    es = sorted(on)
    g = gamma if gamma is not None else (estimate_gamma(on, es) or 2.2)
    n_frames = min(len(on[e]) for e in es)
    d1, v1 = merge(on, off, es, g, 0)
    d2, v2 = merge(on, off, es, g, 1) if n_frames >= 2 else (None, v1)
    valid = v1 & v2
    T = flat_field(lit, off, es, g)
    texture = float(np.std(T)) if T is not None else float("nan")
    if T is not None:
        d1 = d1 / T
        d2 = d2 / T if d2 is not None else None
    mean = 0.5 * (d1 + d2) if d2 is not None else d1
    # a pixel that is clipped with the lasers off (a lamp, a glint of room light) is not part of the spot
    lamp = (np.min(off[es[0]], 0) >= CLIP) if off and es[0] in off else np.zeros(valid.shape, bool)
    cx, cy = centre_xy if centre_xy is not None else centre(mean, w_px, valid, ~valid & ~lamp)
    w = w_px if w_px is not None else beam_radius(mean, cx, cy)
    if not np.isfinite(w):
        w = 0.12 * min(mean.shape)
    k2, prof, cnt = ring_stats(d1, d2, cx, cy, w, edges_w, valid)
    bad = (cnt < min_pixels) | (prof < min_signal * np.nanmax(np.where(cnt >= min_pixels, prof, np.nan)))
    k2 = np.where(bad, np.nan, k2)
    prof = np.where(cnt < min_pixels, np.nan, prof)
    yy, xx = np.indices(mean.shape)
    r = np.hypot(xx - cx, yy - cy)
    return {"gamma": g, "cx": cx, "cy": cy, "w_px": w, "k2": k2, "profile": prof, "pixels": cnt,
            "total": float(mean[(r <= 3.5 * w) & valid].sum()), "texture": texture, "frames": n_frames,
            "clipped_in_shortest": int((np.asarray(on[es[0]][0]) >= CLIP).sum()),
            "unresolved": float(1.0 - valid.mean())}


# ---------------------------------------------------------------------------------------------------------------------
# files


def read_capture(folder):
    """{laser: (on, off, lit)} with on/off/lit = {exposure: [BGR frames]}, and the capture's record"""
    from PIL import Image
    meta = json.load(open(os.path.join(folder, "capture.json"), encoding="utf-8"))
    frames = {}
    for p in sorted(glob.glob(os.path.join(folder, "*_e*_f*.png"))):
        who, e, f = os.path.basename(p)[:-4].split("_")
        img = np.asarray(Image.open(p).convert("RGB"))[..., ::-1]       # to BGR, as the capture script wrote it
        frames.setdefault(who, {}).setdefault(float(e[1:]) if e[1:] != "body" else 0.0, []).append(img)
    out = {}
    for who in frames:
        if who.startswith("ch") and who in BGR:
            c = BGR[who]
            pick = lambda d: {e: [f[..., c] for f in fs] for e, fs in d.items()}
            out[who] = (pick(frames[who]), pick(frames.get("off", {})), pick(frames.get("lit", {})))
    return out, meta


def main(args):
    rows = []
    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.root, "*", "*", "capture.json")))
    caps = [(f, *read_capture(f)) for f in folders]
    # beam radius per laser from the reference object (bare metal), if named
    w_ref, k2_ref = {}, {}
    for f, lasers, meta in caps:
        if args.reference and meta.get("object", "").strip().lower() == args.reference.strip().lower():
            for ch, (on, off, lit) in lasers.items():
                a = analyze(on, off, lit, sorted(on))
                w_ref.setdefault(ch, []).append(a["w_px"])
                inner = (EDGES_W[1:] <= 1.5) & (a["pixels"] >= 50)
                k2_ref.setdefault(ch, []).append(float(np.median(a["k2"][inner])))
    w_ref = {ch: float(np.median(v)) for ch, v in w_ref.items()}
    k2_ref = {ch: float(np.median(v)) for ch, v in k2_ref.items()}
    for f, lasers, meta in caps:
        for ch, (on, off, lit) in lasers.items():
            a = analyze(on, off, lit, sorted(on), w_px=w_ref.get(ch))
            for i in range(len(EDGES_W) - 1):
                rows.append({"folder": os.path.relpath(f, args.root), "object": meta.get("object"), "material": meta.get("material"),
                             "pose": meta.get("pose"), "laser": ch, "gamma": round(a["gamma"], 3), "beam_radius_px": round(a["w_px"], 2),
                             "ring_inner_w": EDGES_W[i], "ring_outer_w": EDGES_W[i + 1], "pixels": int(a["pixels"][i]),
                             "brightness": a["profile"][i], "k2": a["k2"][i],
                             "M": (k2_ref[ch] / a["k2"][i]) if ch in k2_ref and a["k2"][i] > 0 else "",
                             "clipped_in_shortest": a["clipped_in_shortest"], "texture": a["texture"]})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "pilot_rings.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(caps)} captures, {len(rows)} ring rows -> {os.path.join(args.out, 'pilot_rings.csv')}")
    print("beam radius (px) from the reference:", w_ref or "no reference object named")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder that holds <material>/<object>__pose<k>__<time>/")
    ap.add_argument("--out", default="pilot_results")
    ap.add_argument("--reference", default="", help="object name of the bare-metal reference")
    main(ap.parse_args())
