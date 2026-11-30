"""E06: the pilot analysis and E05's readout on the existing 3DAI laser frames. Plan: lab notebook entry (z).

    python -P run_e06.py extract --features $LF --images $IM --e03 ../../data/e03 --out ../../data/e06
    python -P run_e06.py twin --e05 ../../data/e05 --out ../../results/e06
    python -P run_e06.py score --features $LF --images $IM --e03 ../../data/e03 --e02 ../../data/e02/features_3dai.csv \
        --e05 ../../data/e05 --data ../../data/e06 --out ../../results/e06

E03 tested its own wave features on these frames (a model fit and one speckle number per spot) and found chance. E05's
simulation of frames with the scanner's limits still scored well above chance with other features: the brightness and
the speckle contrast in rings around the spot, from analyze_pilot.py. This experiment puts the real frames through
that same analysis and that same readout.

extract  every usable laser spot goes through analyze_pilot.analyze as one exposure, one frame, lasers-off frame
         subtracted, no lit frame (the path of E05's scanner-like settings). Uses no labels.
twin     what the simulation predicts for a set built like the real one: 31 simulated objects in five classes of 16,
         8, 3, 2 and 2 objects, from E05's scanner-like settings. Simulation only.
score    the readouts on the real frames with the real labels, the comparison with the twin, a readout trained on the
         simulation and applied to the real frames, and the validity checks of E03.
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "e03_wave_methods"), os.path.join(HERE, "..", "e05_synthetic_pilot")):
    sys.path.insert(0, _p)                       # our own code; python -P leaves the current folder out
import analyze_pilot as ap  # noqa: E402
import run_e05 as e05  # noqa: E402
from common import CHANNELS, PRIMARY, load_rgb, scan_table, srgb_to_linear  # noqa: E402

warnings.filterwarnings("ignore")
LASERS = list(CHANNELS)
GAMMA = 2.2                                      # the power law analyze_pilot assumes when it has one exposure
SNR_MIN = 5.0                                    # E03's rule for a spot bright enough to analyse
FIELD_W = 4.0                                    # half-width of the analysed window in beam radii (E05's frames: 4)
TWIN_OF = {"ch1": "Kinect-like 400x over, radius 5 px", "ch2": "Kinect-like 400x over, radius 10 px"}
TWIN_OF_MEASURED = {"ch1": "as measured, radius 3.3 px, room light", "ch2": "as measured, radius 5 px, room light"}
REAL_COUNTS = (16, 8, 3, 2, 2)                   # objects per material in the real set: plastic, metal, paper, cardboard, foam


# ---------------------------------------------------------------------------------------------------------------------
# extract: ring features of the real spots (no labels)


def reencode(v8):
    """sRGB 8-bit values -> the same light in the power-law encoding analyze_pilot assumes, on the 0..255 scale (floats).
    Level 240 of that scale, from which the analysis calls a pixel clipped, is sRGB level 240.5."""
    return 255.0 * srgb_to_linear(v8) ** (1.0 / GAMMA)


def beam_radii(e03, override=""):
    """1/e^2 beam radius per laser, pixels of the preview: twice E03's label-free beam width (a Gaussian's sigma).
    override, e.g. "ch1=3.3,ch2=5.0", replaces single values (lab notebook (aa): E03's widths are about twice the
    beam for the red lasers)."""
    sig = json.load(open(os.path.join(e03, "beam_widths.json"), encoding="utf-8"))["sigma_c_px"]
    W = {ch: 2.0 * float(sig[ch]) for ch in LASERS}
    for item in filter(None, (override or "").split(",")):
        ch, v = item.split("=")
        W[ch.strip()] = float(v)
    return W


def window(a8, d8, x, y, h):
    """the two frames cut to a square of half-size h around (x, y), in the analysis' encoding; and the cut's origin"""
    H, Wd = a8.shape
    xi, yi = int(round(x)), int(round(y))
    y0, y1, x0, x1 = max(0, yi - h), min(H, yi + h + 1), max(0, xi - h), min(Wd, xi + h + 1)
    return reencode(a8[y0:y1, x0:x1]), reencode(d8[y0:y1, x0:x1]), x0, y0, bool(y1 - y0 < 2 * h + 1 or x1 - x0 < 2 * h + 1)


def spot(a8, d8, x, y, w, fixed):
    """analyze_pilot on one real spot. E05's frames are centred on the beam; here the window (4 beam radii each way)
    starts on E03's spot position and is moved onto the centre the analysis finds, until that centre stays within a
    quarter of a beam radius. If it has not settled after 6 moves the search has left the spot, and the rings are put
    around the starting position. With fixed=True the rings are put around (x, y) as given."""
    h = int(np.ceil(FIELD_W * w))
    start, moves, asked_fixed = (x, y), 0, fixed
    while True:
        on, off, x0, y0, cut = window(a8, d8, x, y, h)
        a = ap.analyze({0.0: [on]}, {0.0: [off]}, {}, [0.0], gamma=GAMMA, w_px=w,
                       centre_xy=(x - x0, y - y0) if fixed else None)
        cx, cy = x0 + a["cx"], y0 + a["cy"]
        if fixed or np.hypot(cx - x, cy - y) <= 0.25 * w:
            break
        if moves >= 6:
            (x, y), fixed = start, True
            continue
        x, y, moves = cx, cy, moves + 1
    clipped = (on >= ap.CLIP) & ~(off >= ap.CLIP)
    yy, xx = np.indices(on.shape)
    rr = np.hypot(xx - a["cx"], yy - a["cy"])
    lin_off = (off / 255.0) ** GAMMA
    near = rr <= 3.5 * w
    return a, {"cx": cx, "cy": cy, "moves": moves, "fell_back": bool(fixed and not asked_fixed), "truncated": cut,
               "clipped_px": int(clipped.sum()),
               "clip_radius_eq_w": float(np.sqrt(clipped.sum() / np.pi) / w),
               "clip_radius_max_w": float(rr[clipped].max() / w) if clipped.any() else 0.0,
               "lamp_px": int((off >= ap.CLIP).sum()),
               # room light at the spot with the lasers off, as a share of the level at which a pixel clips
               "ambient_share": float(np.median(lin_off[near]) / (ap.CLIP / 255.0) ** GAMMA),
               "rings_with_k2": int(np.isfinite(a["k2"]).sum()), "rings_with_profile": int(np.isfinite(a["profile"]).sum())}


def extract(args):
    scans = scan_table(args.features, args.images)
    sp = pd.read_csv(os.path.join(args.e03, "features_m2_spots.csv")).set_index(["scan_id", "ch"])
    W = beam_radii(args.e03, args.beam)
    n, nr = len(scans), len(ap.EDGES_W) - 1
    VARIANTS = ("own", "e03")                    # rings around the analysis' own centre (primary) / around E03's centre
    arr = {f"{k}|{ch}|{v}": np.full((n, nr), np.nan) for ch in LASERS for k in ("k2", "profile") for v in VARIANTS}
    diag = []
    for i, s in enumerate(scans.itertuples()):
        for ch in LASERS:
            r = sp.loc[(s.scan_id, ch)]
            d = {"scan_id": s.scan_id, "ch": ch, "usable": False, "w_px": W[ch]}
            diag.append(d)
            if s.dir is None or not bool(r["found"]) or not r["snr"] >= SNR_MIN or bool(r["flag_invalid"]):
                continue
            fn, col, _ = CHANNELS[ch]
            a8 = load_rgb(os.path.join(s.dir, fn))[..., col]
            d8 = load_rgb(os.path.join(s.dir, "laser_dark.jpg"))[..., col]
            d.update(usable=True, x_e03=float(r["x"]), y_e03=float(r["y"]))
            for v in VARIANTS:
                a, g = spot(a8, d8, float(r["x"]), float(r["y"]), W[ch], fixed=(v == "e03"))
                arr[f"k2|{ch}|{v}"][i], arr[f"profile|{ch}|{v}"][i] = a["k2"], a["profile"]
                if v == "own":
                    d.update(g, centre_shift_w=float(np.hypot(g["cx"] - r["x"], g["cy"] - r["y"]) / W[ch]))
                else:
                    d.update(rings_with_k2_e03=g["rings_with_k2"])
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, f"rings_real{args.name}.npz"), scan_id=np.array(scans["scan_id"].tolist()),
                        edges_w=ap.EDGES_W, beam=json.dumps(W), **arr)
    dg = pd.DataFrame(diag)
    dg.to_csv(os.path.join(args.out, f"spots{args.name}.csv"), index=False)
    u = dg[dg["usable"].astype(bool)]
    q = u.groupby("ch").agg(spots=("scan_id", "size"), truncated=("truncated", "sum"), moved=("moves", lambda v: int((v > 0).sum())),
                            fell_back=("fell_back", "sum"),
                            shift_median=("centre_shift_w", "median"), shift_over_half=("centre_shift_w", lambda v: int((v > 0.5).sum())),
                            shift_over_1=("centre_shift_w", lambda v: int((v > 1).sum())),
                            clip_eq_p25=("clip_radius_eq_w", lambda v: v.quantile(.25)), clip_eq_median=("clip_radius_eq_w", "median"),
                            clip_eq_p75=("clip_radius_eq_w", lambda v: v.quantile(.75)),
                            ambient_p25=("ambient_share", lambda v: v.quantile(.25)), ambient_median=("ambient_share", "median"),
                            ambient_p75=("ambient_share", lambda v: v.quantile(.75)),
                            rings_k2_mean=("rings_with_k2", "mean"), no_ring=("rings_with_k2", lambda v: int((v == 0).sum())))
    print("beam radius (px):", {k: round(v, 2) for k, v in W.items()})
    print(q.round(2).T.to_string())
    for ch in LASERS:
        print(ch, "share of usable spots with a K2 value, ring by ring:",
              np.round(np.isfinite(arr[f"k2|{ch}|own"][dg[dg.ch == ch]["usable"].to_numpy(bool)]).mean(0), 2).tolist())


# ---------------------------------------------------------------------------------------------------------------------
# twin: the simulation's prediction for a set built like the real one (simulation only)


def twin_draw(y, scene, rng, counts=REAL_COUNTS):
    """indices of one simulated set shaped like the real one: five of the six classes take the real class sizes at
    random; a class's objects are spread evenly over its scenes, so that leaving a scene out never leaves a class
    without training objects (the real test leaves one object out and keeps the others of its material)"""
    idx = []
    for c, k in zip(rng.choice(sorted(set(y)), len(counts), replace=False), counts):
        sc = rng.permutation(np.unique(scene[y == c]))
        for j, s in enumerate(sc):
            m = k // len(sc) + (1 if j < k % len(sc) else 0)
            if m:
                idx += list(rng.choice(np.nonzero((y == c) & (scene == s))[0], m, replace=False))
    return np.array(idx)


def twin(X, y, scene, n_rep=500, seed=0, kind="ridge"):
    rng = np.random.default_rng(seed)
    ba = []
    for _ in range(n_rep):
        idx = twin_draw(y, scene, rng)
        ba.append(balanced_accuracy_score(y[idx], e05.loso(X[idx], y[idx], scene[idx], kind)))
    ba = np.array(ba)
    return {"objects": int(sum(REAL_COUNTS)), "class_sizes": list(REAL_COUNTS), "repeats": n_rep, "median": float(np.median(ba)),
            "mean": float(ba.mean()), "p05": float(np.percentile(ba, 5)), "p25": float(np.percentile(ba, 25)),
            "p75": float(np.percentile(ba, 75)), "p95": float(np.percentile(ba, 95)), "values": ba.round(4).tolist()}


def load_sim(e05_dir):
    """E05's simulated features: the planned settings, the ones added in (x), and the as-measured ones of (aa) if made"""
    rows, arr, _, conds = e05.load(e05_dir, "features_extra_part*.npz")
    conds = list(conds)
    more = [e05.load(e05_dir)]
    if glob.glob(os.path.join(e05_dir, "features_measured_part*.npz")):
        more.append(e05.load(e05_dir, "features_measured_part*.npz"))
    for rows1, arr1, _, conds1 in more:
        assert [r["id"] for r in rows] == [r["id"] for r in rows1]
        arr.update(arr1)
        conds += list(conds1)
    return rows, arr, conds


def run_twin(args):
    rows, arr, conds = load_sim(args.e05)
    y, scene = np.array([r["class"] for r in rows]), np.array([r["scene"] for r in rows])
    res = {"chance": 1.0 / len(REAL_COUNTS), "settings": {}}
    for cond in ["Kinect-like 400x over, radius 5 px", "Kinect-like 400x over, radius 10 px", "Kinect-like, radius 5 px",
                 "Kinect-like, radius 10 px", "Kinect-like (corrected centre)", "standard"] + [
                     c for c in conds if c.startswith("as measured")]:
        t = twin(e05.features(arr, cond, "PM"), y, scene, args.n_rep)
        res["settings"][cond] = t
        print(f"{cond:38s} twin of 31 objects: median {t['median']:.3f}, 5th to 95th percentile {t['p05']:.3f} to {t['p95']:.3f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "twin.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------------------------------------------------------------
# score: the readouts on the real frames (labels used from here on)


def ring_features(k2, pr, ref=None):
    """E05's features with the reference ring given: log brightness of every ring over the reference ring, and K^2"""
    fin = np.isfinite(pr) & (pr > 0)
    if ref is None:
        ref = int(np.argmax(fin.mean(0) >= 0.9)) if (fin.mean(0) >= 0.9).any() else int(np.argmax(fin.mean(0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.log10(np.where(fin, pr, np.nan) / np.where(fin[:, [ref]], pr[:, [ref]], np.nan))
    return np.concatenate([np.delete(P, ref, 1), np.clip(k2, -1, 5)], 1), ref


def slopes_and_k2(k2, pr):
    """the same information without a reference ring, so that it means the same for every laser: the log step of the
    brightness from each ring to the next, and K^2 per ring"""
    fin = np.isfinite(pr) & (pr > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log10(np.where(fin, pr, np.nan))
    return np.concatenate([np.diff(lp, axis=1), np.clip(k2, -1, 5)], 1)


def perm_p(null, value):
    return float((1 + (np.asarray(null) >= value - 1e-12).sum()) / (1 + len(null)))


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj.tolist()


def score(args):
    import posthoc_models as pm
    import run_e03
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    b = argparse.Namespace(features=args.features, images=args.images, data=args.e03, e02=args.e02)
    scans, _, app, _, _ = run_e03.build(b)
    if args.shuffle_labels:                      # dry run of this code: materials dealt at random among the objects
        o = scans[scans["material"].isin(PRIMARY)].groupby("object")["material"].first()
        deal = dict(zip(o.index, np.random.default_rng(12345).permutation(o.to_numpy())))
        scans["material"] = [deal.get(ob, m) for ob, m in zip(scans["object"], scans["material"])]
    z = np.load(os.path.join(args.data, f"rings_real{args.name}.npz"))
    assert list(z["scan_id"]) == list(scans.index)
    twin_of = {} if args.no_sim else (TWIN_OF_MEASURED if args.measured else TWIN_OF)
    prim =(scans["material"].isin(PRIMARY) & scans["dir"].notna()).to_numpy()
    y, groups = scans["material"].to_numpy()[prim], scans["object"].to_numpy()[prim]
    classes = sorted(set(y))
    obj = pd.Series(y, index=groups).groupby(level=0).first()
    res = {"n_scans": int(prim.sum()), "n_objects": int(obj.size), "classes": classes, "chance": 1.0 / len(classes),
           "objects_per_material": obj.value_counts().to_dict(),
           "beam_radius_px": json.loads(str(z["beam"])) if "beam" in z.files else beam_radii(args.e03)}
    X = {}
    for v in ("own", "e03"):                     # rings around the analysis' own centre (primary) / around E03's centre
        for ch in LASERS:
            arr = {"k2|real": z[f"k2|{ch}|{v}"], "profile|real": z[f"profile|{ch}|{v}"]}
            for which in ("PM", "P", "M"):
                X[(ch, which, v)] = e05.features(arr, "real", which)[prim]
        X[("all", "PM", v)] = np.concatenate([X[(ch, "PM", v)] for ch in LASERS], 1)
        X[("red", "PM", v)] = np.concatenate([X[("ch1", "PM", v)], X[("ch2", "PM", v)]], 1)

    def test(key, kind, n_perm, seed):
        key = key if len(key) == 3 else key + ("own",)
        pm.JOBS = 1 if kind == "ridge" else 6
        ba, op, ot = pm.object_ba(X[key], y, groups, kind, classes)
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(n_perm):
            lab = pd.Series(rng.permutation(obj.to_numpy()), index=obj.index)
            null.append(pm.object_ba(X[key], np.array([lab[g] for g in groups]), groups, kind, classes)[0])
        r = {"features": f"{key[0]} {key[1]}", "centre": key[2], "model": kind, "n_features": int(X[key].shape[1]),
             "object_balanced_accuracy": ba, "ci95_objects": run_e03.boot_objects(op, ot), "shuffled_mean": float(np.mean(null)),
             "shuffled_95th": float(np.percentile(null, 95)), "p_one_sided": perm_p(null, ba), "n_perm": int(n_perm),
             "recall": {c: float((op[ot == c] == c).mean()) for c in classes}}
        print(f"{r['features']:8s} {key[2]:4s} {kind:14s} {ba:.3f} CI {np.round(r['ci95_objects'], 2).tolist()} shuffled {r['shuffled_mean']:.3f} "
              f"P {r['p_one_sided']:.4f} ({r['n_features']} features, {n_perm} shuffles, {time.time() - t0:.0f} s)", flush=True)
        return r, op

    # primary: ridge on profile and speckle, each red laser and the three lasers together
    res["primary"], preds = [], {}
    for k, key in enumerate([("ch1", "PM"), ("ch2", "PM"), ("all", "PM")]):
        r, op = test(key, "ridge", args.n_perm, k)
        res["primary"].append(r)
        preds[r["features"]] = op
    for r, a in zip(res["primary"], holm([r["p_one_sided"] for r in res["primary"]])):
        r["p_holm"] = a
    # the same three tests with the rings around E03's centre instead of the analysis' own
    res["primary_e03_centre"] = [test(key + ("e03",), "ridge", args.n_perm, 50 + k)[0]
                                 for k, key in enumerate([("ch1", "PM"), ("ch2", "PM"), ("all", "PM")])]
    # the twin: where the real value falls in what the simulation predicts for a set built like this one
    tw = {}
    for _ in range(240 if twin_of else 0):       # the twin of a new simulated setting may still be running: wait for it
        tw = json.load(open(os.path.join(args.out, "twin.json"), encoding="utf-8"))["settings"]
        if all(c in tw for c in twin_of.values()):
            break
        time.sleep(15)
    for r, ch in zip(res["primary"][:2], [c for c in ("ch1", "ch2") if c in twin_of]):
        v = np.array(tw[twin_of[ch]]["values"])
        r["twin"] = {"setting": twin_of[ch], "median": tw[twin_of[ch]]["median"], "p05": tw[twin_of[ch]]["p05"],
                     "p95": tw[twin_of[ch]]["p95"], "share_of_twin_draws_at_or_below_real": float((v <= r["object_balanced_accuracy"]).mean())}
    # secondary: other feature groups, the green laser, the two red lasers together, boosted trees
    res["secondary"] = []
    for k, (key, kind, n) in enumerate([] if args.primary_only else [
            (("ch1", "P"), "ridge", 200), (("ch1", "M"), "ridge", 200), (("ch2", "P"), "ridge", 200),
            (("ch2", "M"), "ridge", 200), (("ch4", "PM"), "ridge", 200), (("red", "PM"), "ridge", 200),
            (("ch1", "PM"), "boosted_trees", 100), (("ch2", "PM"), "boosted_trees", 100),
            (("all", "PM"), "boosted_trees", 100)]):
        res["secondary"].append(test(key, kind, n, 100 + k)[0])
    pd.DataFrame({k: v.reindex(obj.index) for k, v in preds.items()}).assign(truth=obj).to_csv(
        os.path.join(args.out, f"predictions_objects{args.name}.csv"))

    # the simulation's own readout, trained on simulated frames as metal against not metal, applied to the real spots
    rows, sim, _ = ([], {}, []) if args.no_sim else load_sim(args.e05)
    ys = np.array([r["class"] for r in rows])
    is_metal = pd.Series((obj == "metal").to_numpy(), index=obj.index)
    res["sim_trained_metal_vs_rest"] = {}
    for ch, cond in twin_of.items():
        Xs, ref = ring_features(sim[f"k2|{cond}"], sim[f"profile|{cond}"])
        keep = np.isfinite(Xs).mean(0) >= 0.2
        m = e05.model("ridge").fit(Xs[:, keep], ys == "metal")
        Xr, _ = ring_features(z[f"k2|{ch}|own"][prim], z[f"profile|{ch}|own"][prim], ref)
        have = np.isfinite(Xr[:, keep]).any(1)
        dec = pd.Series(m.decision_function(Xr[:, keep])[have]).groupby(groups[have]).mean().reindex(obj.index)
        ok = dec.notna().to_numpy()
        auc = float(roc_auc_score(is_metal[ok], dec[ok]))
        rng = np.random.default_rng(7)
        null = [roc_auc_score(rng.permutation(is_metal[ok].to_numpy()), dec[ok]) for _ in range(10000)]
        res["sim_trained_metal_vs_rest"][ch] = {
            "trained_on": cond, "reference_ring": int(ref), "features": int(keep.sum()), "objects": int(ok.sum()),
            "metal_objects": int(is_metal[ok].sum()), "auc": auc, "p_one_sided": perm_p(null, auc),
            "balanced_accuracy_at_zero": float(balanced_accuracy_score(is_metal[ok], dec[ok] > 0)),
            "share_of_real_values_inside_simulated_range": float(
                ((Xr[:, keep] >= np.nanmin(Xs[:, keep], 0)) & (Xr[:, keep] <= np.nanmax(Xs[:, keep], 0)))[np.isfinite(Xr[:, keep])].mean()),
            "share_of_real_values_missing": float(1 - np.isfinite(Xr[:, keep]).mean()),
            "simulated_training_accuracy": float(balanced_accuracy_score(ys == "metal", m.predict(Xs[:, keep])))}
        print(f"simulation-trained metal readout on {ch}: AUC {auc:.3f} (P {res['sim_trained_metal_vs_rest'][ch]['p_one_sided']:.3f}), "
              f"{int(ok.sum())} objects", flush=True)

    # validity, as in E03: two red lasers, two poses, material signal, how much the look explains
    names = [f"step_r{i + 1}" for i in range(len(ap.EDGES_W) - 2)] + [f"k2_r{i + 1}" for i in range(len(ap.EDGES_W) - 1)]
    long = []
    for ch in LASERS:
        V = slopes_and_k2(z[f"k2|{ch}|own"], z[f"profile|{ch}|own"])
        t = pd.DataFrame(V, columns=names)
        t.insert(0, "scan_id", list(scans.index))
        t.insert(1, "ch", ch)
        long.append(t)
    v = run_e03.validity({"rings": (pd.concat(long, ignore_index=True), names)}, scans, app)
    v["kind"] = np.where(v["feature"].str.startswith("step"), "profile", "speckle")
    v.to_csv(os.path.join(args.out, f"validity{args.name}.csv"), index=False)
    res["validity_medians"] = {
        kind: {"icc_red1_red2": float(g.drop_duplicates("feature")["icc_red1_red2"].median()),
               "icc_pose": float(g["icc_pose"].median()), "eta2_material": float(g["eta2_material"].median()),
               "appearance_partial_r2": float(g["appearance_partial_r2"].median()),
               "rows_with_pose_icc": int(g["icc_pose"].notna().sum()), "rows_with_laser_icc": int(g.drop_duplicates("feature")["icc_red1_red2"].notna().sum())}
        for kind, g in v.groupby("kind")}
    print(json.dumps(res["validity_medians"], indent=1))
    # the same material-signal measure in the simulation (class instead of material), for comparison
    res["simulated_eta2_class"] = {}
    for cond in twin_of.values():
        V = slopes_and_k2(sim[f"k2|{cond}"], sim[f"profile|{cond}"])
        e = []
        for j in range(V.shape[1]):
            ok = np.isfinite(V[:, j])
            if ok.sum() >= 48 and V[ok, j].std() > 0:
                gm = V[ok, j].mean()
                ssb = sum((ys[ok] == c).sum() * (V[ok, j][ys[ok] == c].mean() - gm) ** 2 for c in set(ys[ok]))
                e.append((names[j], float(ssb / ((V[ok, j] - gm) ** 2).sum())))
        res["simulated_eta2_class"][cond] = {"profile_median": float(np.median([x for n_, x in e if n_.startswith("step")])),
                                             "speckle_median": float(np.median([x for n_, x in e if n_.startswith("k2")]))}
    res["runtime_s"] = round(time.time() - t0, 1)
    res["labels_shuffled_dry_run"] = bool(args.shuffle_labels)
    with open(os.path.join(args.out, f"summary{args.name}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["extract", "twin", "score"])
    p.add_argument("--features")
    p.add_argument("--images")
    p.add_argument("--e03", help="E03's data folder (spot table, beam widths)")
    p.add_argument("--e02", help="E02's feature table (run_e03.build reads it)")
    p.add_argument("--e05", help="E05's data folder (simulated features)")
    p.add_argument("--data", help="this experiment's data folder (written by extract)")
    p.add_argument("--out", required=True)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-rep", type=int, default=500)
    p.add_argument("--shuffle-labels", action="store_true", help="score: dry run with the materials dealt at random")
    p.add_argument("--beam", default="", help='extract: beam radii that replace E03\'s, e.g. "ch1=3.3,ch2=5.0" (notebook (aa))')
    p.add_argument("--name", default="", help="suffix of this run's files, e.g. _corrected_radii")
    p.add_argument("--measured", action="store_true", help="score: compare with the as-measured simulated settings of (aa)")
    p.add_argument("--primary-only", action="store_true", help="score: leave the secondary tests out")
    p.add_argument("--no-sim", action="store_true", help="score: leave out everything that reads simulated features")
    a_ = p.parse_args()
    {"extract": extract, "twin": run_twin, "score": score}[a_.step](a_)
