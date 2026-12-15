"""E08: simulated laser light on the real lasers-off photographs. Plan: lab notebook entry (af).

    python -P hybrid.py pack    --features $LF --images $IM --e06 ../../data/e06 --data ../../data/e08
    python -P hybrid.py measure --data ../../data/e08 --out ../../results/e08
    python -P hybrid.py make    --data ../../data/e08 --cache ../../data/e07 --e07 ../../results/e07 --out ../../results/e08
    python -P hybrid.py tell    --data ../../data/e08 --cache ../../data/e07 --e07 ../../results/e07 --out ../../results/e08
    python -P hybrid.py readout --data ../../data/e08 --cache ../../data/e07 --out ../../results/e08

Dr. Zhang (30 November): generate scattering "almost identical to the real photos". E07 fitted a simulated camera to
the real frames and could still be told from them: a simulated spot sits on an even ground, real spots sit on real
scenes. Here the photographs supply the scene. Every scan has a frame of the 940 nm laser, which the colour camera
barely sees: a second lasers-off photograph with its own noise and its own JPEG compression. The simulated laser light
of one of E07's objects is added to that frame at the place of a real spot, with the exposure of that real spot, and
the result is analysed against the scan's real lasers-off frame exactly like a real spot.

pack     the neighbourhood of every usable real red spot, cut out of the four frames of its scan (the laser's own
         frame, the 940 nm frame, the lasers-off frame) on the files' JPEG block grid; no labels.
measure  what the real photographs say, without labels: the rings with zero laser power, the photon number of the
         frames, the colour response, whether the light around a spot follows the surface's pattern, and the common
         spot shape K from a stack of all real spots.
make     the hybrid frames of generators A1 to A3 and their ring features.
tell     real against generated: can a classifier tell them apart?
readout  E05's readout on the hybrids (the simulated classes on real photographs) and the twin of the real set.
"""
import argparse
import io
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("e03_wave_methods", "e05_synthetic_pilot", "e06_pilot_analysis_3dai", "e07_sim_to_real"):
    sys.path.insert(0, os.path.join(HERE, "..", _p))            # our own code; python -P leaves the current folder out
import analyze_pilot as ap  # noqa: E402
import run_e05 as e05  # noqa: E402
import run_e06 as e6  # noqa: E402
import sim2real as s2r  # noqa: E402
from common import scan_table, srgb_to_linear  # noqa: E402

warnings.filterwarnings("ignore")
LASERS = {"ch1": dict(bin=12, w=40 / 12, name="red 1"), "ch2": dict(bin=8, w=5.0, name="red 2")}
LUT = srgb_to_linear(np.arange(256.0))                 # 8-bit sRGB -> linear light, 1 = full scale
CLIP8 = 241                                            # the 8-bit level from which the analysis calls a pixel clipped
LIN_CLIP = float(srgb_to_linear(240.5))                # the same level in linear light (0.875 of full scale)
SIDE = 128                                             # the cut around a spot: 8 by 8 JPEG units of 16 pixels
HC = 32                                                # half-size of the canvas the laser light is rendered on
NR = len(ap.EDGES_W) - 1
EXTRA = ["core_ellipticity", "core_outline", "amp_2fold", "amp_4fold", "pattern_slope", "far_glow", "green_clip_ratio",
         "blue_clip_ratio", "green_slope", "blue_slope"]


def to8(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.clip(np.round(255.0 * np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)), 0, 255).astype(np.uint8)


def rejpeg(rgb8, qt):
    """one JPEG compression with the files' own quantization tables and 4:2:0, and back"""
    buf = io.BytesIO()
    Image.fromarray(rgb8).save(buf, "JPEG", qtables=qt, subsampling=2)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


# ---------------------------------------------------------------------------------------------------------------------
# pack: the neighbourhood of every real spot, from the four frames of its scan


def noise_blocks(ir, off, centres):
    """8 by 8 blocks farther than 60 pixels from the spots: brightness and the variance of (940 nm frame minus
    lasers-off frame), red plane, linear light. Blocks with structure are left out (an edge that moved by a fraction
    of a pixel is no noise)."""
    a, d = LUT[ir[..., 0]], LUT[off[..., 0]]
    Hb, Wb = a.shape[0] // 8, a.shape[1] // 8
    m = (0.5 * (a + d))[:Hb * 8, :Wb * 8].reshape(Hb, 8, Wb, 8)
    D = (a - d)[:Hb * 8, :Wb * 8].reshape(Hb, 8, Wb, 8)
    level, var, struct = m.mean((1, 3)), D.var((1, 3)), m.std((1, 3))
    yy, xx = np.mgrid[0:Hb, 0:Wb] * 8 + 4
    far = np.ones(level.shape, bool)
    for cx, cy in centres:
        far &= np.hypot(xx - cx, yy - cy) > 60
    keep = far & (struct < 0.02 * np.maximum(level, 1e-3)) & (level < 0.8 * LIN_CLIP)
    return np.column_stack([level[keep], var[keep]])


def pack(args):
    scans = scan_table(args.features, args.images)
    sp = pd.read_csv(os.path.join(args.e06, "spots_corrected_radii.csv"))
    sp = sp[sp["usable"].astype(bool)].set_index(["scan_id", "ch"])
    z = np.load(os.path.join(args.e06, "rings_real_corrected_radii.npz"))
    order = {s: i for i, s in enumerate(z["scan_id"])}
    rows, cuts, K2, PR, blocks, qt, no_ir = [], {"on": [], "ir": [], "off": []}, [], [], [], None, 0
    for s in scans.itertuples():
        if s.dir is None:
            continue
        path = {k: os.path.join(s.dir, f"laser_{k}.jpg") for k in ("ch1", "ch2", "ch3", "dark")}
        if not os.path.exists(path["ch3"]):
            no_ir += 1
            continue
        src = Image.open(path["dark"])
        if qt is None:
            qt = [list(src.quantization[k]) for k in sorted(src.quantization)]
        assert [list(src.quantization[k]) for k in sorted(src.quantization)] == qt
        ir, off = np.asarray(Image.open(path["ch3"]).convert("RGB")), np.asarray(src.convert("RGB"))
        centres = [(sp.loc[(s.scan_id, c), "cx"], sp.loc[(s.scan_id, c), "cy"]) for c in ("ch1", "ch2", "ch4") if (s.scan_id, c) in sp.index]
        blocks.append(noise_blocks(ir, off, centres))
        for ch in LASERS:
            if (s.scan_id, ch) not in sp.index or not os.path.exists(path[ch]):
                continue
            r = sp.loc[(s.scan_id, ch)]
            on = np.asarray(Image.open(path[ch]).convert("RGB"))
            assert on.shape == ir.shape == off.shape
            xi, yi = int(round(r["cx"])), int(round(r["cy"]))
            x0, y0 = 16 * ((xi - 48) // 16), 16 * ((yi - 48) // 16)
            assert x0 >= 0 and y0 >= 0 and x0 + SIDE <= on.shape[1] and y0 + SIDE <= on.shape[0]
            for k, a in (("on", on), ("ir", ir), ("off", off)):
                cuts[k].append(a[y0:y0 + SIDE, x0:x0 + SIDE].copy())
            i = order[s.scan_id]
            K2.append(z[f"k2|{ch}|own"][i])
            PR.append(z[f"profile|{ch}|own"][i])
            rows.append({"scan_id": s.scan_id, "ch": ch, "object": str(s.object), "x0": int(x0), "y0": int(y0),
                         "cx": float(r["cx"] - x0), "cy": float(r["cy"] - y0), "w": float(r["w_px"]),
                         "clipped_px": int(r["clipped_px"]), "clip_radius_eq_w": float(r["clip_radius_eq_w"]),
                         "ambient_share": float(r["ambient_share"])})
    # the round trip through PIL keeps the files' tables: checked on one cut
    buf = io.BytesIO()
    Image.fromarray(cuts["off"][0]).save(buf, "JPEG", qtables=qt, subsampling=2)
    back = Image.open(io.BytesIO(buf.getvalue()))
    assert [list(back.quantization[k]) for k in sorted(back.quantization)] == qt, "PIL did not keep the quantization tables"
    names = sorted({r["object"] for r in rows})
    for r in rows:
        r["half"] = int(names.index(r["object"]) % 2)                 # real objects split in two halves by name
    os.makedirs(args.data, exist_ok=True)
    np.savez_compressed(os.path.join(args.data, "scenes.npz"), rows=json.dumps(rows), qt=json.dumps(qt),
                        k2=np.array(K2), profile=np.array(PR), blocks=np.concatenate(blocks),
                        **{k: np.stack(v) for k, v in cuts.items()})
    t = pd.DataFrame(rows)
    print(f"{len(rows)} spots from {t['scan_id'].nunique()} scans of {len(names)} objects; scans without a 940 nm frame: {no_ir}")
    print(t.groupby(["ch", "half"]).size().to_string())
    print("noise blocks:", sum(len(b) for b in blocks))


_PACK = {}


def load_pack(folder):
    if folder not in _PACK:
        z = np.load(os.path.join(folder, "scenes.npz"))
        _PACK[folder] = dict(rows=json.loads(str(z["rows"])), qt=json.loads(str(z["qt"])), on=z["on"], ir=z["ir"], off=z["off"],
                             k2=z["k2"], profile=z["profile"], blocks=z["blocks"])
    return _PACK[folder]


# ---------------------------------------------------------------------------------------------------------------------
# what one spot looks like beyond the rings (the ten numbers of the harder test), and the pattern slope


def pattern_sums(D, regs, r, w, usable, sig2, lo=1.5, hi=3.5):
    """Does the laser light D follow the surface's pattern? In rings of a quarter beam radius between lo and hi beam
    radii: u = D over its ring mean minus 1, v = room-light brightness over its ring mean minus 1 (from the frames in
    regs). Returns sum(u v), sum(v v) minus the share of v that is camera noise, sum(v v), and the pixels used. With
    two regressor frames whose noise enters D with opposite signs (a hybrid: the 940 nm frame and the lasers-off
    frame) the two are averaged, which cancels the bias."""
    ib = np.floor((r - lo * w) / (0.25 * w)).astype(int)
    suv = svv = snoise = 0.0
    n = 0
    for b in range(int(round((hi - lo) / 0.25))):
        m = usable & (ib == b)
        if m.sum() < 8 or D[m].mean() < 0.02 * LIN_CLIP:
            continue
        u = D[m] / D[m].mean() - 1.0
        for A in regs:
            v = A[m] / max(A[m].mean(), 1e-6) - 1.0
            suv += float((u * v).sum()) / len(regs)
            svv += float((v * v).sum()) / len(regs)
            snoise += m.sum() * sig2 / max(A[m].mean(), 1e-6) ** 2 / len(regs)
        n += int(m.sum())
    return suv, svv - snoise, svv, n


def describe(on8, off8, ir8, cx, cy, w, hybrid):
    """ten numbers that E07's rings do not see, for a real spot (on8 = the laser's own frame) or a hybrid"""
    R, G, B = (LUT[on8[..., c]] - LUT[off8[..., c]] for c in range(3))
    yy, xx = np.indices(R.shape)
    r, phi = np.hypot(xx - cx, yy - cy), np.arctan2(yy - cy, xx - cx)
    h = int(np.ceil(e6.FIELD_W * w))
    win = (np.abs(xx - int(round(cx))) <= h) & (np.abs(yy - int(round(cy))) <= h)
    cl = [(on8[..., c] >= CLIP8) & (off8[..., c] < CLIP8) & win for c in range(3)]
    nR = int(cl[0].sum())
    out = dict.fromkeys(EXTRA, np.nan)
    if nR >= 6:
        ys, xs = np.nonzero(cl[0])
        lam = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
        out["core_ellipticity"] = float((lam[1] - lam[0]) / max(lam[1] + lam[0], 1e-9))
        out["core_outline"] = float((cl[0] & ~binary_erosion(cl[0])).sum() / (2.0 * np.sqrt(np.pi * nR)))
    if nR >= 4:
        out["green_clip_ratio"], out["blue_clip_ratio"] = float(cl[1].sum() / nR), float(cl[2].sum() / nR)
    free = (on8[..., 0] < CLIP8) & (off8[..., 0] < CLIP8)
    band = free & (r >= 1.5 * w) & (r <= 3.5 * w)
    ib = np.floor((r - 1.5 * w) / (0.25 * w)).astype(int)
    u = np.full(R.shape, np.nan)
    for b in range(8):
        m = band & (ib == b)
        if m.sum() >= 8 and R[m].mean() >= 0.02 * LIN_CLIP:
            u[m] = R[m] / R[m].mean() - 1.0
    ok = np.isfinite(u)
    if ok.sum() >= 40:
        out["amp_2fold"] = float(2 * abs(np.mean(u[ok] * np.exp(2j * phi[ok]))))
        out["amp_4fold"] = float(2 * abs(np.mean(u[ok] * np.exp(4j * phi[ok]))))
    # noise of one frame at this place, from the two lasers-off photographs
    null = (LUT[ir8[..., 0]] - LUT[off8[..., 0]])[band]
    sig2 = float(np.var(null)) / 2.0 if null.size >= 8 else np.nan
    regs = [LUT[ir8[..., 0]], LUT[off8[..., 0]]] if hybrid else [LUT[ir8[..., 0]]]
    suv, svv_c, svv, n = pattern_sums(R, regs, r, w, band, sig2)
    if n >= 40 and svv >= 2.0 * (svv - svv_c) and svv_c > 0:
        out["pattern_slope"] = suv / svv_c
    far, outer = free & (r > 3.5 * w) & (r <= 6 * w), free & (r >= 2.5 * w) & (r <= 3.5 * w)
    if far.sum() >= 30 and outer.sum() >= 30 and R[outer].mean() > 0.01 * LIN_CLIP:
        out["far_glow"] = float(R[far].mean() / R[outer].mean())
    glow = free & (R >= 0.08 * LIN_CLIP) & (r <= 6 * w)
    if glow.sum() >= 20:
        out["green_slope"] = float((G[glow] * R[glow]).sum() / (R[glow] ** 2).sum())
        out["blue_slope"] = float((B[glow] * R[glow]).sum() / (R[glow] ** 2).sum())
    return out, (suv, svv_c, svv, n), (nR, int(cl[1].sum()), int(cl[2].sum()))


# ---------------------------------------------------------------------------------------------------------------------
# measure: the real photographs, without labels


def photon_number(blocks):
    """full-scale photon number N of the frames as they are (after the camera's processing and JPEG): the variance of
    the difference of two lasers-off photographs rises with brightness as 2 x / N"""
    lv, var = blocks[:, 0], blocks[:, 1]
    edges = np.quantile(lv, np.linspace(0, 1, 13))
    mid, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lv >= a) & (lv <= b)
        if m.sum() >= 50:
            mid.append(float(np.median(lv[m])))
            med.append(float(np.median(var[m])))
    slope, icpt = np.polyfit(mid, med, 1)
    return {"bins": [mid, med], "slope": float(slope), "intercept": float(icpt), "N_full_scale": float(2.0 / slope) if slope > 0 else None,
            "blocks": int(len(lv))}


def stack(D, V, sig, w, iters=25, thr=1.0):
    """the common shape of the spots. D: (spots, n, n) laser light in clip units; V: unclipped pixels; sig: noise of
    each spot's difference image. Every spot is a multiple a_s of one shape K. Alternates between the amplitudes
    (least squares over the pixels where the model expects more than thr sigma) and the shape (the median over the
    spots that qualify at a pixel; where fewer than 3 do, the weighted mean over all unclipped spots). K is scaled to
    a ring mean of 1 at 2 beam radii, so a_s is the spot's brightness there. A pixel is chosen by what the model
    expects there, not by its own value, so the choice does not favour upward noise. (The plan (af) had thr = 5; that
    left red 1, whose glow is mostly under 0.1 of the clip level, with a handful of pixels per spot.)"""
    S, n, _ = D.shape
    yy, xx = np.indices((n, n))
    r = np.hypot(yy - n // 2, xx - n // 2)
    ring, outer = (r >= 1.75 * w) & (r <= 2.25 * w), (r >= 2.5 * w) & (r <= 3.5 * w)
    a = np.array([np.median(D[s][outer & V[s]]) if (outer & V[s]).sum() >= 10 else np.nan for s in range(S)])
    a = np.where(np.isfinite(a) & (a > 0), a, 0.1 * np.nanmedian(a[a > 0]))
    K, hist = None, []
    for _ in range(iters):
        Dn = D / a[:, None, None]
        sel = V & ((D >= 5 * sig[:, None, None]) if K is None else (a[:, None, None] * np.nan_to_num(K)[None] >= thr * sig[:, None, None]))
        cnt = sel.sum(0)
        med = np.nanmedian(np.where(sel, Dn, np.nan), 0)
        wgt = np.where(V, (a / sig)[:, None, None] ** 2, 0.0)
        mean = (wgt * np.where(V, Dn, 0.0)).sum(0) / np.maximum(wgt.sum(0), 1e-30)
        Kn = np.where(cnt >= 3, med, np.where(wgt.sum(0) > 0, mean, np.nan))
        Kn = Kn / np.nanmean(Kn[ring])
        a_new = a.copy()
        for s in range(S):
            m = V[s] & np.isfinite(Kn) & (a[s] * Kn >= thr * sig[s])
            if m.sum() >= 20:
                a_new[s] = float((Kn[m] * D[s][m]).sum() / (Kn[m] ** 2).sum())
        hist.append(float(np.max(np.abs(np.log(np.maximum(a_new, 1e-12) / np.maximum(a, 1e-12))))))
        a, K = np.maximum(a_new, 1e-12), Kn
    return K, a, cnt, hist


def ring_means(K, w, rmax=None, step=0.25):
    n = K.shape[0]
    yy, xx = np.indices(K.shape)
    r = np.hypot(yy - n // 2, xx - n // 2)
    edges = np.arange(0.0, (rmax or (n // 2) / w) + 1e-9, step)
    out = np.array([np.nanmean(K[(r >= a * w) & (r < b * w)]) if np.isfinite(K[(r >= a * w) & (r < b * w)]).any() else np.nan
                    for a, b in zip(edges[:-1], edges[1:])])
    return 0.5 * (edges[:-1] + edges[1:]), out


def harmonics(K, w, r0=2.0, r1=6.0):
    """how far from round K is between r0 and r1 beam radii: the 2-, 4- and 6-fold amplitudes of K over its ring mean"""
    n = K.shape[0]
    yy, xx = np.indices(K.shape)
    r, phi = np.hypot(yy - n // 2, xx - n // 2), np.arctan2(yy - n // 2, xx - n // 2)
    u = np.full(K.shape, np.nan)
    for a in np.arange(r0, r1, 0.25):
        m = (r >= a * w) & (r < (a + 0.25) * w) & np.isfinite(K)
        if m.sum() >= 8 and np.mean(K[m]) > 0:
            u[m] = K[m] / np.mean(K[m]) - 1.0
    ok = np.isfinite(u)
    return {f"{k}-fold": float(2 * abs(np.mean(u[ok] * np.exp(1j * k * phi[ok])))) for k in (2, 4, 6)}


def wing_kernel(K, w):
    """the stray-light kernel from the measured shape: K beyond 2 beam radii as it is (in two dimensions, lightly
    smoothed, gaps filled with the ring mean), continued inwards at its mean level at 2 beam radii; sum 1"""
    n = K.shape[0]
    yy, xx = np.indices(K.shape)
    r = np.hypot(yy - n // 2, xx - n // 2)
    mid, prof = ring_means(K, w, rmax=np.sqrt(2) * (n // 2) / w + 0.25)
    good = np.isfinite(prof) & (prof > 0)
    fill = np.exp(np.interp(r / w, mid[good], np.log(prof[good])))
    Kf = np.where(np.isfinite(K) & (K > 0), K, fill)
    Ks = np.exp(gaussian_filter(np.log(Kf), 1.0))
    level = float(np.exp(np.interp(2.0, mid[good], np.log(prof[good]))))
    h = np.where(r >= 2.0 * w, Ks, level)
    return h / h.sum()


def real_light(P, i, half_size=HC):
    """the laser light of real spot i (its own frame minus the lasers-off frame, red plane, linear light) on the
    canvas, the unclipped pixels, and the noise of a difference image at that place"""
    r = P["rows"][i]
    xi, yi = int(round(r["cx"])), int(round(r["cy"]))
    sl = (slice(yi - half_size, yi + half_size + 1), slice(xi - half_size, xi + half_size + 1))
    on, off, ir = P["on"][i][sl][..., 0], P["off"][i][sl][..., 0], P["ir"][i][sl][..., 0]
    D = LUT[on] - LUT[off]
    null = LUT[ir] - LUT[off]
    yy, xx = np.indices(D.shape)
    far = np.hypot(yy - half_size, xx - half_size) >= 10
    sig = 1.4826 * np.median(np.abs(null[far] - np.median(null[far])))
    return D, (on < CLIP8) & (off < CLIP8), float(max(sig, 1e-4))


def measure(args):
    P = load_pack(args.data)
    rows = P["rows"]
    t = pd.DataFrame(rows)
    res = {"spots": {ch: int((t["ch"] == ch).sum()) for ch in LASERS}}
    # 1. zero laser power: the 940 nm frame against the lasers-off frame through the analysis of a real spot
    null, null2, ext, sums = [], [], [], []
    for i, r in enumerate(rows):
        ir, off = P["ir"][i], P["off"][i]
        a, _ = e6.spot(ir[..., 0].astype(float), off[..., 0].astype(float), r["cx"], r["cy"], r["w"], fixed=True)
        a2, _ = e6.spot(rejpeg(ir, P["qt"])[..., 0].astype(float), off[..., 0].astype(float), r["cx"], r["cy"], r["w"], fixed=True)
        null.append(a["profile"] / LIN_CLIP)
        null2.append(a2["profile"] / LIN_CLIP)
        d, s, _ = describe(P["on"][i], off, ir, r["cx"], r["cy"], r["w"], hybrid=False)
        ext.append(d)
        sums.append(s)
    null, null2 = np.array(null), np.array(null2)
    worst = np.nanmax(np.abs(null), 1)
    flag = worst > 0.02
    t["flag_zero_power"] = flag
    t["zero_power_worst_ring"] = worst
    for k in EXTRA:
        t[k] = [d[k] for d in ext]
    res["zero_power"] = {}
    for ch in LASERS:
        m = (t["ch"] == ch).to_numpy()
        res["zero_power"][ch] = {
            "spots": int(m.sum()), "flagged": int(flag[m].sum()), "share_unflagged": float(1 - flag[m].mean()),
            "worst_ring_quartiles": [float(x) for x in np.percentile(worst[m], (25, 50, 75, 90, 100))],
            "ring_brightness_median": [float(x) for x in np.nanmedian(null[m], 0)],
            "real_ring_brightness_median": [float(x) for x in np.nanmedian(np.where(P["profile"][m] > 0, P["profile"][m], np.nan), 0) / LIN_CLIP],
            "largest_change_by_one_more_jpeg": float(np.nanmax(np.abs(null2[m] - null[m]))),
            "median_change_by_one_more_jpeg": float(np.nanmedian(np.abs(null2[m] - null[m])))}
        print(f"zero power, {LASERS[ch]['name']}: flagged {int(flag[m].sum())} of {int(m.sum())}; worst ring quartiles "
              f"{np.round(res['zero_power'][ch]['worst_ring_quartiles'], 4).tolist()}; one more JPEG changes a ring by at most "
              f"{res['zero_power'][ch]['largest_change_by_one_more_jpeg']:.4f}", flush=True)
    # 2. photon number
    res["photon_number"] = photon_number(P["blocks"])
    print("photon number (full scale):", res["photon_number"]["N_full_scale"], "from", res["photon_number"]["blocks"], "blocks")
    # 3. colour and 4. the pattern slope, per laser and per half of the real objects
    res["colour"], res["pattern_slope"] = {}, {}
    sums = np.array(sums)
    for ch in LASERS:
        res["colour"][ch], res["pattern_slope"][ch] = {}, {}
        for name, m in (("all", t["ch"] == ch), ("half0", (t["ch"] == ch) & (t["half"] == 0)), ("half1", (t["ch"] == ch) & (t["half"] == 1))):
            m = m.to_numpy()
            res["colour"][ch][name] = {k: float(np.nanmedian(t.loc[m, k])) for k in ("green_slope", "blue_slope", "green_clip_ratio", "blue_clip_ratio")}
            s = sums[m]
            use = (s[:, 3] >= 40) & (s[:, 2] >= 2.0 * (s[:, 2] - s[:, 1])) & (s[:, 1] > 0)       # a pattern above the noise
            res["pattern_slope"][ch][name] = {
                "spots_with_a_pattern": int(use.sum()), "spots": int(m.sum()),
                "pooled": float(s[use, 0].sum() / s[use, 1].sum()) if use.any() else None,
                "pooled_without_noise_correction": float(s[use, 0].sum() / s[use, 2].sum()) if use.any() else None,
                "median_over_spots": float(np.nanmedian(s[use, 0] / s[use, 1])) if use.any() else None}
        print(f"{LASERS[ch]['name']}: colour {res['colour'][ch]['all']}; pattern slope {res['pattern_slope'][ch]['all']}", flush=True)
    # 5. the common spot shape
    Ks, res["stack"] = {}, {}
    for ch in LASERS:
        w = LASERS[ch]["w"]
        idx = np.nonzero((t["ch"] == ch).to_numpy())[0]
        L = [real_light(P, i) for i in idx]
        D, V, sig = np.array([x[0] for x in L]) / LIN_CLIP, np.array([x[1] for x in L]), np.array([x[2] for x in L]) / LIN_CLIP
        half = t["half"].to_numpy()[idx]
        out = {}
        for name, m in (("all", np.ones(len(idx), bool)), ("half0", half == 0), ("half1", half == 1)):
            K, a, cnt, hist = stack(D[m], V[m], sig[m], w)
            Ks[f"{ch}|{name}"] = K
            mid, prof = ring_means(K, w)
            out[name] = {"spots": int(m.sum()), "ring_mid_w": mid.tolist(), "ring_mean": [None if not np.isfinite(x) else float(x) for x in prof],
                         "amplitude_quartiles": [float(x) for x in np.percentile(a, (0, 25, 50, 75, 100))],
                         "last_change_of_log_amplitude": hist[-1], "pixels_without_data": int((~np.isfinite(K)).sum()),
                         "harmonics_2_to_6_w": harmonics(K, w)}
            if name == "all":
                Ks[f"{ch}|amplitude"], Ks[f"{ch}|count"] = a, cnt
                # how much of the spots the one shape describes: over the pixels the model calls bright enough
                model = a[:, None, None] * np.nan_to_num(K)[None]
                sel = V & (model >= 5 * sig[:, None, None]) & (D > 0)
                lr = np.log10(D[sel] / model[sel])
                out["fit"] = {"pixels": int(sel.sum()), "rms_log10_residual": float(np.sqrt(np.mean(lr ** 2))),
                              "r2_log": float(1 - np.var(lr) / np.var(np.log10(D[sel])))}
        g = lambda name, x: float(np.interp(x, out[name]["ring_mid_w"], [np.nan if v is None else v for v in out[name]["ring_mean"]]))
        p0, p1 = (np.array([np.nan if v is None else v for v in out[h]["ring_mean"]]) for h in ("half0", "half1"))
        mid = np.array(out["half0"]["ring_mid_w"])
        rng_ = (mid >= 1.0) & (mid <= 6.0) & np.isfinite(p0) & np.isfinite(p1) & (p0 > 0) & (p1 > 0)
        out["halves_rms_log10_1_to_6_w"] = float(np.sqrt(np.mean(np.log10(p0[rng_] / p1[rng_]) ** 2)))
        out["fall_1p5_to_3p4_w"] = g("all", 1.5) / g("all", 3.4)
        res["stack"][ch] = out
        print(f"stack, {LASERS[ch]['name']}: halves agree within {out['halves_rms_log10_1_to_6_w']:.3f} in log10 (1 to 6 beam radii); "
              f"K falls {out['fall_1p5_to_3p4_w']:.2f}-fold from 1.5 to 3.4; harmonics {out['all']['harmonics_2_to_6_w']}; "
              f"one shape leaves {out['fit']['rms_log10_residual']:.3f} rms in log10 (R2 {out['fit']['r2_log']:.3f})", flush=True)
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.data, "stack.npz"), **Ks)
    t.to_csv(os.path.join(args.data, "real_spots.csv"), index=False)
    with open(os.path.join(args.out, "measurements.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------------------------------------------------------------
# the hybrid frame


def surface_pattern(off8, cx, cy, w):
    """rho on the canvas: room-light brightness of the lasers-off frame (red plane, smoothed over 0.7 pixels) over its
    median within 3.5 beam radii, limited to 0.25..4; 1 everywhere where that median is under 0.05 of the clip level"""
    xi, yi = int(round(cx)), int(round(cy))
    A = gaussian_filter(LUT[off8[..., 0]], 0.7)[yi - HC:yi + HC + 1, xi - HC:xi + HC + 1]
    yy, xx = np.indices(A.shape)
    med = float(np.median(A[np.hypot(xx - HC, yy - HC) <= 3.5 * w]))
    return np.clip(A / med, 0.25, 4.0) if med >= 0.05 * LIN_CLIP else np.ones(A.shape)


def on_canvas(I):
    """the simulated speckle image in the middle of the canvas. The simulated field ends at 4 beam radii; beyond it
    the light is continued with the power law of the field's outer profile (at least 1/r), so that a strongly exposed
    hybrid does not show the field's square edge."""
    n = I.shape[0]
    c = np.zeros((2 * HC + 1, 2 * HC + 1))
    o = HC - n // 2
    c[o:o + n, o:o + n] = I
    inside = np.zeros(c.shape, bool)
    inside[o:o + n, o:o + n] = True
    yy, xx = np.indices(c.shape)
    r = np.hypot(xx - (o + 0.5 * (n - 1)), yy - (o + 0.5 * (n - 1)))
    r1, r2 = 0.5 * n - 4.5, 0.5 * n - 1.5
    m1, m2 = (float(c[inside & (r >= a - 1.5) & (r < a + 1.5)].mean()) for a in (r1, r2))
    if m1 > 0 and m2 > 0:
        c[~inside] = m2 * (r[~inside] / r2) ** min(np.log(m2 / m1) / np.log(r2 / r1), -1.0)
    return c


def unit_light(I, h, g, rho=None, wings="lens"):
    """the laser light on the canvas for unit exposure: (1 - g) direct + g stray. The direct light is the simulated
    speckle image times the surface pattern rho. wings="lens": the stray light is made by the direct light and falls
    on the sensor whatever the surface there; wings="object": it lies on the object and takes the pattern too."""
    c = on_canvas(I)
    direct = c if rho is None else c * rho
    if g <= 0:
        return direct
    if wings == "object" and rho is not None:
        stray = np.clip(fftconvolve(c, h, mode="same"), 0, None) * rho
    else:
        stray = np.clip(fftconvolve(direct, h, mode="same"), 0, None)
    return (1 - g) * direct + g * stray


def exposure_for(L0, bgR, win, n_target):
    """the exposure at which n_target red pixels of the window reach the clip level, before noise and JPEG"""
    q = np.sort(np.where(L0[win] > 1e-12, (LIN_CLIP - bgR[win]) / np.maximum(L0[win], 1e-12), np.inf))
    k = int(min(max(n_target, 1), len(q) - 1))
    lo, hi = max(q[k - 1], 1e-9), q[k]
    return float(np.sqrt(lo * hi)) if np.isfinite(hi) and hi > lo else float(lo * 1.001)


def colour_add(L, bg, col):
    """the laser light in the three planes. col=None: red only. Otherwise green and blue follow the red plane with
    the slopes measured in the unclipped glow (sg, sb) up to the light that clips red at that pixel, and with a second
    slope (kg, kb) above it (the white core)."""
    out = np.zeros(L.shape + (3,))
    out[..., 0] = L
    if col and "cg" in col:
        # E10 (notebook (ak)): the camera turns the inside of a red-saturated patch white. In the real spots the white
        # patch is a share of the red-clipped patch that hardly depends on the exposure, so the rule is one of place,
        # not of light: green and blue follow the red plane with the slopes of the glow, and inside the red-clipped
        # patch they rise with the distance from its edge, reaching the ceiling at the depth that leaves a white patch
        # of radius cg (cb) times the red one's. cg and cb are taken from a real spot of similar size.
        lo = np.minimum(L, np.clip(LIN_CLIP - bg[..., 0], 0, None))
        for c, p in ((1, "g"), (2, "b")):
            out[..., c] = col["s" + p] * lo
        # The patch is where the laser alone would saturate red. On a dark surface that is the red-clipped patch; on a
        # bright one red clips far beyond it, wherever a little laser light tops up the surface's own red, and that
        # wide and ragged area is not the laser's core.
        lab, n = ndi.label(L >= LIN_CLIP)
        if n:
            core = lab == 1 + int(np.argmax(ndi.sum(L, lab, index=np.arange(1, n + 1))))
            d = ndi.distance_transform_edt(core)
            r_red = np.sqrt(core.sum() / np.pi)
            edge = np.clip(d, 0, 1)                                            # one pixel from the rim to the plateau
            for c, p in ((1, "g"), (2, "b")):
                share = float(col["c" + p])
                # Inside the red-clipped patch a real spot is nearly white at once: the plane sits on a plateau a
                # little under its ceiling (level p, that of a real spot), and at its ceiling in the inner part.
                now = bg[..., c] + out[..., c]
                val = now + edge * (np.maximum(now, col["p" + p]) - now)
                if share > 0:
                    val = np.where(d >= max((1.0 - share) * r_red, 0.5), 1.0, val)
                out[..., c] = np.where(core, val - bg[..., c], out[..., c])
    elif col and "L0g" in col:
        # E10 (notebook (aj), (ak)): green and blue answer the laser light itself, whatever the surface under the pixel.
        # In units of the clip level: a slope s up to the light L0, then a rise that is straight in the log of the
        # light and reaches the camera's full range at L1.
        x = np.clip(L, 0, None) / LIN_CLIP
        for c, p in ((1, "g"), (2, "b")):
            s, L0, L1 = col["s" + p], col["L0" + p], col["L1" + p]
            rise = np.clip(np.log(np.maximum(x, 1e-9) / L0) / np.log(L1 / L0), 0, None)
            out[..., c] = (s * np.minimum(x, L0) + (1.0 - s * L0) * rise) * LIN_CLIP
    elif col:
        L1 = np.clip(LIN_CLIP - bg[..., 0], 0, None)
        lo, hi = np.minimum(L, L1), np.clip(L - L1, 0, None)
        out[..., 1] = col["sg"] * lo + col["kg"] * hi
        out[..., 2] = col["sb"] * lo + col["kb"] * hi
    return out


def render(P, i, I, gen, rng=None, exposure=None):
    """the hybrid frame (the cut around real spot i, three planes, after JPEG) of simulated object image I, and its
    exposure. gen: dict(g, h, pattern (bool), wings, colour (None or dict), N (photon number or None)).

    Without a given exposure it is set so that, after JPEG, as many red pixels of the analysis window are clipped as
    in the real spot at that place (within 3% or one pixel); for a real spot with fewer than 4 clipped pixels, so
    that the peaks of the laser light within one beam radius agree (within 3%)."""
    r = P["rows"][i]
    w, cx, cy = r["w"], r["cx"], r["cy"]
    xi, yi = int(round(cx)), int(round(cy))
    sl = (slice(yi - HC, yi + HC + 1), slice(xi - HC, xi + HC + 1))
    ir, off = P["ir"][i], P["off"][i]
    bg = LUT[ir]                                                         # the 940 nm frame in linear light, three planes
    rho = surface_pattern(off, cx, cy, w) if gen.get("pattern") else None
    L0 = unit_light(I, gen["h"], gen["g"], rho, gen.get("wings", "lens"))
    noise = rng.normal(size=L0.shape) if (rng is not None and gen.get("N")) else None
    yy, xx = np.indices(L0.shape)
    h = int(np.ceil(e6.FIELD_W * w))
    win = (np.abs(xx - HC) <= h) & (np.abs(yy - HC) <= h) & (off[sl][..., 0] < CLIP8)
    inner = np.hypot(xx - HC, yy - HC) <= w

    colour = [gen.get("colour")]

    def shoot(e):
        L = e * L0
        if noise is not None:
            L = L + noise * np.sqrt(np.clip(L, 0, None) / gen["N"])
        lin = bg.copy()
        lin[sl] = lin[sl] + colour_add(L, lin[sl], colour[0])
        return rejpeg(to8(lin), P["qt"])

    if exposure is not None:
        return shoot(exposure), exposure
    n_t = int(r["clipped_px"])
    best = None
    if n_t >= 4:
        target = n_t
        for _ in range(7):
            e = exposure_for(L0, bg[sl][..., 0], win, target)
            hyb = shoot(e)
            n = int(((hyb[sl][..., 0] >= CLIP8) & win).sum())
            if best is None or abs(n - n_t) < best[0]:
                best = (abs(n - n_t), hyb, e)
            if abs(n - n_t) <= max(1, int(round(0.03 * n_t))):
                break
            target = max(1, target + (n_t - n))
        col = colour[0]
        if col and "rg" in col:
            # E10: the white centre is matched after JPEG too. The depth of the white patch is changed until the green
            # and the blue clipped areas are the shares rg and rb of the red-clipped area (those of a real spot of
            # similar size), within a pixel or 10%. JPEG's colour subsampling eats small white patches otherwise.
            col = colour[0] = dict(col)
            box = (np.abs(xx - HC) <= h) & (np.abs(yy - HC) <= h)
            e = best[2]
            for _ in range(6):
                hyb = shoot(e)
                n = [int(((hyb[sl][..., c] >= CLIP8) & (off[sl][..., c] < CLIP8) & box).sum()) for c in range(3)]
                done = True
                for c, p in ((1, "g"), (2, "b")):
                    want = col["r" + p] * n[0]
                    if abs(n[c] - want) > max(1.0, 0.1 * want):
                        done = False
                        step = 0.7 * (np.sqrt(want / max(n[0], 1)) - np.sqrt(n[c] / max(n[0], 1)))
                        col["c" + p] = float(np.clip(col["c" + p] + step + (0.1 if n[c] == 0 and want >= 1 else 0.0), 0.0, 0.98))
                best = (best[0], hyb, e)
                if done:
                    break
    else:
        peak_t = float((LUT[P["on"][i][sl][..., 0]] - LUT[off[sl][..., 0]])[inner].max())
        e = max(peak_t, 1e-4) / max(L0[inner].max(), 1e-12)
        for _ in range(5):
            hyb = shoot(e)
            peak = float((LUT[hyb[sl][..., 0]] - LUT[off[sl][..., 0]])[inner].max())
            d = abs(np.log(max(peak, 1e-6) / max(peak_t, 1e-4)))
            if best is None or d < best[0]:
                best = (d, hyb, e)
            if d < 0.03:
                break
            e *= max(peak_t, 1e-4) / max(peak, 1e-6)
    return best[1], best[2]


def hybrid(P, i, I, gen, rng, exposure=None):
    """the hybrid frame of simulated object image I at the place of real spot i, and what the analysis reads from it"""
    r = P["rows"][i]
    w, cx, cy = r["w"], r["cx"], r["cy"]
    ir, off = P["ir"][i], P["off"][i]
    hyb, exposure = render(P, i, I, gen, rng, exposure)
    a, d = e6.spot(hyb[..., 0].astype(float), off[..., 0].astype(float), cx, cy, w, fixed=False)
    ext, sums, clips = describe(hyb, off, ir, d["cx"], d["cy"], w, hybrid=True)
    return {"k2": a["k2"], "profile": a["profile"], "clip_radius_eq_w": d["clip_radius_eq_w"], "ambient_share": d["ambient_share"],
            "clipped_px": d["clipped_px"], "exposure": exposure, "fell_back": d["fell_back"], "ext": ext, "sums": sums, "clips": clips,
            "frame": hyb}


# ---------------------------------------------------------------------------------------------------------------------
# make: generators A1 to A3


def deal(P, ch, n_objects, seed=8):
    """which real spot every simulated object sits on: a fixed random order of the objects, the real spots in turn"""
    spots = [i for i, r in enumerate(P["rows"]) if r["ch"] == ch]
    order = np.random.default_rng(seed + (0 if ch == "ch1" else 1)).permutation(n_objects)
    place = np.empty(n_objects, int)
    for j, o in enumerate(order):
        place[o] = spots[j % len(spots)]
    return place


def _render(data, cache, ch, obj, spot_i, gen, seed, keep_frame=False):
    P = load_pack(data)
    if cache not in _PACK:
        _PACK[cache] = s2r.load_cache(cache)
    _, arr = _PACK[cache]
    I = arr[f"I{LASERS[ch]['bin']}"][obj].astype(float)
    out = hybrid(P, spot_i, I, gen, np.random.default_rng(seed))
    if not keep_frame:
        out.pop("frame")
    return out


def _render_each(data, cache, ch, tasks, gens):
    """like _render_many, with a colour rule of its own for every hybrid: tasks = (object, spot, half, seed, colour)"""
    return [_render(data, cache, ch, o, i, dict(gens[h], colour=col), seed) for o, i, h, seed, col in tasks]


def _render_many(data, cache, ch, tasks, gens):
    return [_render(data, cache, ch, o, i, gens[h], seed) for o, i, h, seed in tasks]


def run(args, ch, objs, place, gens, jobs=6):
    """the hybrids of the objects objs; gens[half] is the generator for the spots of that half of the real objects.
    The objects go to the workers in a few large batches (one small task per object costs more than it saves)."""
    from joblib import Parallel, delayed
    P = load_pack(args.data)
    tasks = [(int(o), int(place[o]), P["rows"][place[o]]["half"], 1000 * (1 + int(ch[-1])) + int(o)) for o in objs]
    parts = [tasks[k::jobs] for k in range(jobs)]
    out = Parallel(n_jobs=jobs)(delayed(_render_many)(args.data, args.cache, ch, part, gens) for part in parts if part)
    res = [None] * len(tasks)
    for k, part in enumerate(p for p in parts if p):
        for j, o in enumerate(out[k]):
            res[k + j * jobs] = o
    return res


def collect(out):
    K, Pf, C = np.array([o["k2"] for o in out]), np.array([o["profile"] for o in out]), np.array([o["clip_radius_eq_w"] for o in out])
    return K, Pf, C


def real_summary(P, idx):
    K, Pf = P["k2"][idx], P["profile"][idx]
    C = np.array([P["rows"][i]["clip_radius_eq_w"] for i in idx])
    return s2r.summary(K, Pf, C)


def _clip_counts(data, cache, ch, obj, spot_i, gen):
    """clipped pixels per colour plane of one hybrid, after JPEG, in the analysis window"""
    P = load_pack(data)
    if cache not in _PACK:
        _PACK[cache] = s2r.load_cache(cache)
    _, arr = _PACK[cache]
    r = P["rows"][spot_i]
    hyb, _ = render(P, spot_i, arr[f"I{LASERS[ch]['bin']}"][obj].astype(float), gen)
    xi, yi = int(round(r["cx"])), int(round(r["cy"]))
    h = int(np.ceil(e6.FIELD_W * r["w"]))
    sl = (slice(yi - h, yi + h + 1), slice(xi - h, xi + h + 1))
    return [int(((hyb[sl][..., c] >= CLIP8) & (P["off"][spot_i][sl][..., c] < CLIP8)).sum()) for c in range(3)]


def _clip_counts_many(data, cache, ch, tasks, gen):
    return [_clip_counts(data, cache, ch, o, i, gen) for o, i in tasks]


def clip_ratio_fit(args, ch, objs, place, gen, half, target, which, jobs=6):
    """the second colour slope (above the red clip level) at which the median green (blue) clipped area over the red
    one, after JPEG, matches the real median of that half"""
    from joblib import Parallel, delayed
    P = load_pack(args.data)
    use = [int(o) for o in objs if P["rows"][place[o]]["half"] == half and P["rows"][place[o]]["clipped_px"] >= 4]
    c = 1 if which == "g" else 2

    def ratio(k):
        g = dict(gen, colour=dict(gen["colour"], **{"k" + which: k}))
        parts = [use[j::jobs] for j in range(jobs)]
        n = Parallel(n_jobs=jobs)(delayed(_clip_counts_many)(args.data, args.cache, ch, [(o, int(place[o])) for o in part], g)
                                  for part in parts if part)
        return float(np.median([x[c] / x[0] for part in n for x in part if x[0] >= 4]))

    lo, hi = 0.0, 4.0
    r0 = ratio(lo)
    if r0 >= target:
        return lo, r0
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ratio(mid) < target else (lo, mid)
    k = 0.5 * (lo + hi)
    return k, ratio(k)


def make(args):
    t0 = time.time()
    P = load_pack(args.data)
    rows = P["rows"]
    sim_rows, arr = s2r.load_cache(args.cache)
    _PACK[args.cache] = (sim_rows, arr)
    M = json.load(open(os.path.join(args.out, "measurements.json"), encoding="utf-8"))
    Kst = np.load(os.path.join(args.data, "stack.npz"))
    e07 = json.load(open(os.path.join(args.e07, "fit.json"), encoding="utf-8"))["fitted"]
    N = M["photon_number"]["N_full_scale"]
    n_obj = len(sim_rows)
    objs = np.arange(n_obj)
    res = {"photon_number": N, "e07_glow": {k: e07[k] for k in ("g", "r0", "p")}, "lasers": {}}
    feats = {}
    for ch in LASERS:
        w = LASERS[ch]["w"]
        n = arr[f"I{LASERS[ch]['bin']}"].shape[1]
        place = deal(P, ch, n_obj)
        idx_half = {h: [i for i, r in enumerate(rows) if r["ch"] == ch and r["half"] == h] for h in (0, 1)}
        h07 = s2r.kernel(n, e07["r0"], e07["p"])
        info = {"spots": int(len(set(place.tolist()))), "objects": int(n_obj)}
        # A1: E07's laser light as fitted, red plane only
        A1 = {h: dict(g=e07["g"], h=h07, pattern=False, colour=None, N=N) for h in (0, 1)}
        # A2: the direct light takes the surface pattern, and the colour response measured on the other half
        A2, col = {}, {}
        for h in (0, 1):
            c = M["colour"][ch][f"half{1 - h}"]
            base = dict(g=e07["g"], h=h07, pattern=True, wings="lens", N=N,
                        colour=dict(sg=c["green_slope"], sb=c["blue_slope"], kg=0.0, kb=0.0))
            # the second slopes are set on the hybrids that sit on the other half (the half the numbers come from)
            kg, rg = clip_ratio_fit(args, ch, objs, place, base, 1 - h, c["green_clip_ratio"], "g")
            kb, rb = clip_ratio_fit(args, ch, objs, place, base, 1 - h, c["blue_clip_ratio"], "b")
            col[h] = dict(sg=c["green_slope"], sb=c["blue_slope"], kg=kg, kb=kb)
            A2[h] = dict(base, colour=col[h])
            info[f"colour_for_half{h}"] = dict(col[h], green_ratio_reached=rg, blue_ratio_reached=rb,
                                              green_ratio_real=c["green_clip_ratio"], blue_ratio_real=c["blue_clip_ratio"])
        print(f"{LASERS[ch]['name']}: colour {info['colour_for_half0']} | {info['colour_for_half1']} ({time.time() - t0:.0f} s)", flush=True)
        # A3: the stray-light kernel is the measured wing of K (from the other half); its share g is fitted on the
        # hybrids that sit on that other half, against that half's real rings; and the wings follow the pattern or not
        A3, fit = {}, {}
        grid = np.round(np.geomspace(0.03, 0.8, 11), 4)
        for h in (0, 1):
            src = 1 - h
            hk = wing_kernel(Kst[f"{ch}|half{src}"], w)
            target = real_summary(P, idx_half[src])
            sub = np.array([o for o in objs if rows[place[o]]["half"] == src])
            real_slope = M["pattern_slope"][ch][f"half{src}"]["pooled"]
            fit[h] = {"from_half": src, "real_pattern_slope": real_slope, "variants": {}}
            for wings in ("lens", "object"):
                losses = []
                for g in grid:
                    gen = dict(g=float(g), h=hk, pattern=True, wings=wings, colour=col[h], N=N)
                    out = run(args, ch, sub, place, {src: gen})
                    losses.append(s2r.loss(s2r.summary(*collect(out)), target)["total"])
                j = int(np.argmin(losses))
                fine = np.round(np.geomspace(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)], 7)[1:-1], 4)
                for g in fine:
                    gen = dict(g=float(g), h=hk, pattern=True, wings=wings, colour=col[h], N=N)
                    out = run(args, ch, sub, place, {src: gen})
                    losses.append(s2r.loss(s2r.summary(*collect(out)), target)["total"])
                gs = np.r_[grid, fine]
                best = float(gs[int(np.argmin(losses))])
                gen = dict(g=best, h=hk, pattern=True, wings=wings, colour=col[h], N=N)
                out = run(args, ch, sub, place, {src: gen})
                s = np.array([o["sums"] for o in out])
                use = (s[:, 3] >= 40) & (s[:, 2] >= 2.0 * (s[:, 2] - s[:, 1])) & (s[:, 1] > 0)
                slope = float(s[use, 0].sum() / s[use, 1].sum()) if use.any() else float("nan")
                fit[h]["variants"][wings] = {"g": best, "loss": float(min(losses)), "g_tried": gs.tolist(), "losses": [float(x) for x in losses],
                                             "pattern_slope": slope, "hybrids_with_a_pattern": int(use.sum())}
                print(f"{LASERS[ch]['name']}, for half {h}, wings on the {wings}: g {best:.3f}, loss {min(losses):.3f}, pattern slope "
                      f"{slope:.3f} (real {real_slope:.3f}) ({time.time() - t0:.0f} s)", flush=True)
            v = fit[h]["variants"]
            pick = min(v, key=lambda k: abs(v[k]["pattern_slope"] - real_slope))
            fit[h]["chosen"] = pick
            A3[h] = dict(g=v[pick]["g"], h=hk, pattern=True, wings=pick, colour=col[h], N=N)
        info["A3_fit"] = fit
        # the E07 loss of the same hybrids with E07's glow, for comparison (A2 on the fitting half)
        for name, gens in (("A1", A1), ("A2", A2), ("A3", A3)):
            out = run(args, ch, objs, place, gens)
            K, Pf, C = collect(out)
            feats[f"k2|{ch}|{name}"], feats[f"profile|{ch}|{name}"], feats[f"clip|{ch}|{name}"] = K, Pf, C
            feats[f"ambient|{ch}|{name}"] = np.array([o["ambient_share"] for o in out])
            feats[f"exposure|{ch}|{name}"] = np.array([o["exposure"] for o in out])
            feats[f"extra|{ch}|{name}"] = np.array([[o["ext"][k] for k in EXTRA] for o in out])
            feats[f"sums|{ch}|{name}"] = np.array([o["sums"] for o in out])
            feats[f"clips|{ch}|{name}"] = np.array([o["clips"] for o in out])
            real_clip = np.array([rows[place[o]]["clip_radius_eq_w"] for o in objs])
            info[name] = {"loss_against_all_real_spots": s2r.loss(s2r.summary(K, Pf, C), real_summary(P, idx_half[0] + idx_half[1])),
                          "clipped_radius_hybrid_minus_real_median": float(np.median(C - real_clip)),
                          "clipped_radius_hybrid_minus_real_iqr": [float(x) for x in np.percentile(C - real_clip, (25, 75))],
                          "exposure_times_over_quartiles": [float(x) for x in np.percentile(feats[f"exposure|{ch}|{name}"] / 0.10, (0, 25, 50, 75, 100))],
                          "fell_back": int(sum(o["fell_back"] for o in out))}
            print(f"{LASERS[ch]['name']} {name}: loss against the real rings {info[name]['loss_against_all_real_spots']['total']:.3f}; clipped radius "
                  f"hybrid minus real {info[name]['clipped_radius_hybrid_minus_real_median']:+.3f}; exposure (times over) quartiles "
                  f"{np.round(info[name]['exposure_times_over_quartiles'], 0).tolist()} ({time.time() - t0:.0f} s)", flush=True)
        feats[f"place|{ch}"] = place
        res["lasers"][ch] = info
        np.savez_compressed(os.path.join(args.data, f"generators_{ch}.npz"),
                            **{f"{name}|{h}|{k}": v for name, gens in (("A1", A1), ("A2", A2), ("A3", A3)) for h in (0, 1)
                               for k, v in gens[h].items() if k == "h"})
        res["lasers"][ch]["generators"] = {name: {str(h): {k: v for k, v in gens[h].items() if k != "h"} for h in (0, 1)}
                                           for name, gens in (("A1", A1), ("A2", A2), ("A3", A3))}
    np.savez_compressed(os.path.join(args.data, "hybrids.npz"), **feats)
    res["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "make.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, default=float)


# ---------------------------------------------------------------------------------------------------------------------
# tell: real against generated


def tell_apart(Xr, gr, Xs, gs, seeds=(0, 1, 2)):
    """area under the curve of boosted trees that separate real spots from generated ones; the folds keep a real
    object's spots and the generated spots that sit on that object together. 0.5: cannot tell; 1.0: every spot gives
    itself away."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    X = np.vstack([Xr, Xs])
    X = X[:, np.isfinite(X).sum(0) >= 10]
    y = np.r_[np.ones(len(Xr)), np.zeros(len(Xs))]
    groups = np.r_[gr, gs]
    aucs = []
    for seed in seeds:
        s = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
            m = HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.1, random_state=seed)
            m.fit(X[tr], y[tr])
            s[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(float(roc_auc_score(y, s)))
    return float(np.mean(aucs)), aucs


def tell(args):
    P = load_pack(args.data)
    rows = P["rows"]
    t = pd.read_csv(os.path.join(args.data, "real_spots.csv"))
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    sim_rows, arr = s2r.load_cache(args.cache)
    e07 = json.load(open(os.path.join(args.e07, "fit.json"), encoding="utf-8"))["fitted"]
    _, held = s2r.split(sim_rows)
    room = np.array([r["room"] for r in sim_rows])
    obj = np.array([r["object"] for r in rows])
    res = {"lasers": {}}
    for ch in LASERS:
        m = (t["ch"] == ch).to_numpy()
        idx = np.nonzero(m)[0]
        flag = t["flag_zero_power"].to_numpy()
        Xr = s2r.table(P["k2"][idx], P["profile"][idx], t["clip_radius_eq_w"].to_numpy()[idx], t["ambient_share"].to_numpy()[idx])
        Er = t[EXTRA].to_numpy()[idx]
        gr = obj[idx]
        place = H[f"place|{ch}"]
        gh = obj[place]
        out = {"real_spots": int(len(idx)), "generated": {}}
        # A0: E07's fitted simulation; its spots have no real object, so each is dealt to one at random for the folds
        K, Pf, C = s2r.simulate(sim_rows, arr, e07, ch, held)
        g0 = np.random.default_rng(3).choice(np.unique(gr), len(held))
        auc, runs = tell_apart(Xr, gr, s2r.table(K, Pf, C, room[held]), g0)
        out["generated"]["A0"] = {"rings": auc, "rings_runs": runs, "n": int(len(held))}
        print(f"{LASERS[ch]['name']} A0 (E07's fitted simulation): rings {auc:.3f}", flush=True)
        for name in ("A1", "A2", "A3"):
            Xh = s2r.table(H[f"k2|{ch}|{name}"], H[f"profile|{ch}|{name}"], H[f"clip|{ch}|{name}"], H[f"ambient|{ch}|{name}"])
            Eh = H[f"extra|{ch}|{name}"]
            r = {"n": int(len(Xh))}
            r["rings"], r["rings_runs"] = tell_apart(Xr, gr, Xh, gh)
            r["rings_and_ten_more"], r["rings_and_ten_more_runs"] = tell_apart(np.c_[Xr, Er], gr, np.c_[Xh, Eh], gh)
            r["ten_more_alone"], _ = tell_apart(Er, gr, Eh, gh)
            # without the spots flagged at zero laser power (and the hybrids that sit on them)
            keep_r, keep_h = ~flag[idx], ~flag[place]
            r["rings_unflagged"], _ = tell_apart(Xr[keep_r], gr[keep_r], Xh[keep_h], gh[keep_h])
            r["rings_and_ten_more_unflagged"], _ = tell_apart(np.c_[Xr, Er][keep_r], gr[keep_r], np.c_[Xh, Eh][keep_h], gh[keep_h])
            # each of the ten numbers alone, and each block of the ring table alone
            r["alone"] = {}
            for j, k in enumerate(EXTRA):
                if np.isfinite(Er[:, j]).sum() >= 10 and np.isfinite(Eh[:, j]).sum() >= 10:
                    r["alone"][k] = tell_apart(Er[:, [j]], gr, Eh[:, [j]], gh, seeds=(0,))[0]
            r["alone"]["ring brightness"] = tell_apart(Xr[:, :NR], gr, Xh[:, :NR], gh, seeds=(0,))[0]
            r["alone"]["ring K2"] = tell_apart(Xr[:, NR:2 * NR], gr, Xh[:, NR:2 * NR], gh, seeds=(0,))[0]
            # the single numbers of (ae)
            with np.errstate(invalid="ignore", divide="ignore"):
                vr = P["k2"][idx] * P["profile"][idx] ** 2
                vh = H[f"k2|{ch}|{name}"] * H[f"profile|{ch}|{name}"] ** 2
                ratio = np.nanmedian(np.where(vr > 0, vr, np.nan), 0) / np.nanmedian(np.where(vh > 0, vh, np.nan), 0)
                br = np.nanmean(np.log10(np.where(P["profile"][idx] > 0, P["profile"][idx], np.nan)), 1)
                bh = np.nanmean(np.log10(np.where(H[f"profile|{ch}|{name}"] > 0, H[f"profile|{ch}|{name}"], np.nan)), 1)
            ar, ah = t["ambient_share"].to_numpy()[idx], H[f"ambient|{ch}|{name}"]
            okr, okh = np.isfinite(br), np.isfinite(bh)
            r["variance_in_a_ring_real_over_generated"] = {"median_over_rings": float(np.nanmedian(ratio)), "by_ring": [None if not np.isfinite(x) else float(x) for x in ratio]}
            r["correlation_ring_brightness_room_light"] = {"real": float(np.corrcoef(br[okr], ar[okr])[0, 1]), "generated": float(np.corrcoef(bh[okh], ah[okh])[0, 1])}
            s = H[f"sums|{ch}|{name}"]
            use = (s[:, 3] >= 40) & (s[:, 2] >= 2.0 * (s[:, 2] - s[:, 1])) & (s[:, 1] > 0)
            r["pattern_slope_pooled"] = float(s[use, 0].sum() / s[use, 1].sum()) if use.any() else None
            out["generated"][name] = r
            print(f"{LASERS[ch]['name']} {name}: rings {r['rings']:.3f} (unflagged {r['rings_unflagged']:.3f}), with ten more {r['rings_and_ten_more']:.3f}, "
                  f"variance ratio {r['variance_in_a_ring_real_over_generated']['median_over_rings']:.2f}, pattern slope {r['pattern_slope_pooled']}", flush=True)
        # floor: one half of the real objects against the other, ten random splits
        fl, fl2 = [], []
        names = np.unique(gr)
        for s in range(10):
            pick = np.isin(gr, np.random.default_rng(s).permutation(names)[:len(names) // 2])
            fl.append(tell_apart(Xr[pick], gr[pick], Xr[~pick], gr[~pick], seeds=(s,))[0])
            fl2.append(tell_apart(np.c_[Xr, Er][pick], gr[pick], np.c_[Xr, Er][~pick], gr[~pick], seeds=(s,))[0])
        out["floor_real_half_against_real_half"] = {"rings": {"mean": float(np.mean(fl)), "min": float(min(fl)), "max": float(max(fl))},
                                                    "rings_and_ten_more": {"mean": float(np.mean(fl2)), "min": float(min(fl2)), "max": float(max(fl2))}}
        print(f"{LASERS[ch]['name']} floor: rings {np.mean(fl):.3f} ({min(fl):.3f} to {max(fl):.3f}); with ten more {np.mean(fl2):.3f} ({min(fl2):.3f} to {max(fl2):.3f})", flush=True)
        res["lasers"][ch] = out
    with open(os.path.join(args.out, "tell_apart.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------------------------------------------------------------
# readout: the simulated classes on real photographs


def readout(args):
    H = np.load(os.path.join(args.data, "hybrids.npz"))
    sim_rows, _ = s2r.load_cache(args.cache)
    y, scene = np.array([r["class"] for r in sim_rows]), np.array([r["scene"] for r in sim_rows])
    res = {"chance": 1 / 6, "chance_twin": 0.2, "real_values": {"ch1": 0.075, "ch2": 0.233}, "generators": {}}
    for name in ("A3", "A1", "A2"):
        res["generators"][name] = {}
        for ch in LASERS:
            a = {"k2|x": H[f"k2|{ch}|{name}"], "profile|x": H[f"profile|{ch}|{name}"]}
            r = {w: e05.score(y, e05.loso(e05.features(a, "x", w), y, scene)) for w in ("PM", "P", "M")}
            r["PM_boosted_trees"] = e05.score(y, e05.loso(e05.features(a, "x", "PM"), y, scene, "trees"))
            tw = e6.twin(e05.features(a, "x", "PM"), y, scene, args.n_rep)
            v = np.array(tw["values"])
            r["twin"] = {k: x for k, x in tw.items() if k != "values"}
            r["twin"]["share_of_draws_at_or_below_real"] = float((v <= res["real_values"][ch]).mean())
            r["twin"]["values"] = tw["values"]
            res["generators"][name][ch] = r
            print(f"{name} {LASERS[ch]['name']}: ridge {r['PM']['balanced_accuracy']:.3f} {np.round(r['PM']['ci95'], 2).tolist()}, trees "
                  f"{r['PM_boosted_trees']['balanced_accuracy']:.3f}, twin {tw['median']:.3f} ({tw['p05']:.3f} to {tw['p95']:.3f}), "
                  f"real {res['real_values'][ch]} at or above {r['twin']['share_of_draws_at_or_below_real']:.2f} of the draws", flush=True)
    with open(os.path.join(args.out, "readout.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pack", "measure", "make", "tell", "readout"])
    p.add_argument("--features")
    p.add_argument("--images")
    p.add_argument("--e06", help="E06's data folder (the real spots at the corrected radii)")
    p.add_argument("--e07", help="E07's results folder (fit.json)")
    p.add_argument("--cache", help="E07's cache of the simulated objects")
    p.add_argument("--data", required=True, help="this experiment's data folder")
    p.add_argument("--out")
    p.add_argument("--n-rep", type=int, default=300)
    a_ = p.parse_args()
    # Run the steps from this file loaded as a module, not as the script: worker processes then load the code by name
    # and keep their own copy of the data. (Functions of a script are sent to the workers by value, together with the
    # data they refer to, with every batch.)
    os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
    sys.path.insert(0, HERE)
    import hybrid as _mod
    getattr(_mod, a_.step)(a_)
