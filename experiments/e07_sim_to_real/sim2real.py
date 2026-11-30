"""E07: a camera for the simulation, fitted to the real scanner frames. Plan: lab notebook entry (ad).

    python -P sim2real.py targets --e06 ../../data/e06 --out ../../results/e07
    python -P sim2real.py fit     --cache ../../data/e07 --out ../../results/e07
    python -P sim2real.py check   --cache ../../data/e07 --e06 ../../data/e06 --e05 ../../data/e05 --out ../../results/e07
    python -P sim2real.py readout --cache ../../data/e07 --out ../../results/e07

Dr. Zhang (30 November): use the real images to guide the simulation, until it generates scattering close to the real
photos. E06 showed where E05's simulated frames differ from the real ones: the beam is 3.3 and 5 pixels in radius, the
room light is on, and around every real spot there is a glow that falls off far more slowly than any simulated one.

The camera here adds what the frames call for. Per object: an exposure (drawn between two bounds), room light (as in
E06's as-measured settings), and a glow: a share g of the laser light is spread by a wide kernel h(r) ~ (1 + r^2 /
r0^2)^(-p/2), as stray light inside a lens or the wings of a beam would be. Then shot noise for a given full well, 8
bits with a tone curve, JPEG. The parameters are fitted to statistics of the real frames that use no labels (targets),
on half of the simulated scenes (fit); the other half shows whether simulated and real frames can still be told apart
(check), and the readout of E05 is run on the fitted frames (readout).
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings
import zlib

import numpy as np
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "e06_pilot_analysis_3dai"), os.path.join(HERE, "..", "e05_synthetic_pilot")):
    sys.path.insert(0, _p)
import analyze_pilot as ap  # noqa: E402
import make_synthetic as ms  # noqa: E402
import run_e05 as e05  # noqa: E402

warnings.filterwarnings("ignore")
LASERS = {"ch1": dict(bin=12, w=40 / 12, name="red 1"), "ch2": dict(bin=8, w=5.0, name="red 2")}
CLIP_LIN = ms.CLIP_LIN
NR = len(ap.EDGES_W) - 1
# the camera E06 called "as measured": no glow, one exposure for all objects, E05's full well
AS_MEASURED = dict(g=0.0, r0=2.0, p=2.0, full_well=10000.0, lo1=400.0, hi1=1.0, lo2=400.0, hi2=1.0)
BOUNDS = dict(g=(1e-3, 0.5), r0=(0.5, 8.0), p=(1.2, 4.0), full_well=(1500.0, 30000.0), lo1=(10.0, 2000.0), hi1=(1.0, 300.0),
              lo2=(10.0, 2000.0), hi2=(1.0, 300.0))        # hi*: the upper exposure bound as a multiple of the lower
LOG = ("g", "full_well", "lo1", "hi1", "lo2", "hi2")


# ---------------------------------------------------------------------------------------------------------------------
# the cached objects and the camera


def load_cache(folder):
    rows, arr = [], {}
    for p in sorted(glob.glob(os.path.join(folder, "cache_part*.npz"))):
        z = np.load(p)
        rows += json.loads(str(z["rows"]))
        for k in z.files:
            if k != "rows":
                arr.setdefault(k, []).append(z[k])
    arr = {k: np.concatenate(v) for k, v in arr.items()}
    order = np.argsort([r["id"] for r in rows], kind="stable")       # a fixed order whatever the parts were
    return [rows[i] for i in order], {k: v[order] for k, v in arr.items()}


def kernel(n, r0, p):
    """the glow's kernel on a (2n-1)^2 grid, normalized to sum 1: the share g is what it spreads inside the frame"""
    y, x = np.mgrid[-(n - 1):n, -(n - 1):n]
    h = (1.0 + (x * x + y * y) / (r0 * r0)) ** (-0.5 * p)
    return h / h.sum()


def shoot(I, T, look, par, ch, seed, exposure=None, room=True, frames=1, exposures=(1.0,), jpeg=90):
    """the frames of one object under the camera `par`: {exposure: [on frames]}, {exposure: [off frames]}"""
    k = "1" if ch == "ch1" else "2"
    rng = np.random.default_rng(seed)
    u = rng.uniform()                                                # the object's place between the exposure bounds
    over_cam = par["lo" + k] * par["hi" + k] ** u                    # the exposure this camera gives the object
    over = exposure if exposure is not None else over_cam
    laser = T * look["bright"] * I * (ms.S0 * over)                  # laser light at the sensor, share of the full well
    if par["g"] > 0:
        laser = (1 - par["g"]) * laser + par["g"] * fftconvolve(laser, kernel(I.shape[0], par["r0"], par["p"]), mode="same")
    # room light is given at the camera's own exposure; a shorter exposure of the same scene collects less of it
    amb = T * (look["stray"] * ms.S0 * over + (look["room"] * CLIP_LIN * over / over_cam if room else 0.0))
    fw = par["full_well"]

    def shot(lin):
        e = rng.poisson(np.clip(lin, 0, None) * fw) + rng.normal(0, ms.READ, lin.shape)
        return np.clip(np.round(255 * np.clip(e / fw, 0, 1) ** (1 / ms.GAMMA)), 0, 255).astype(np.uint8)

    on, off = {}, {}
    for g_ in exposures:
        e = float(np.log2(g_))
        on[e] = [shot((laser + amb) * g_) for _ in range(frames)]
        off[e] = [shot(amb * g_) for _ in range(frames)]
        if jpeg:
            ref = off[e][0]
            on[e] = [ms.jpeg(f, ref, jpeg) for f in on[e]]
            off[e] = [ms.jpeg(f, f, jpeg) for f in off[e]]
    return on, off, over


def measure(on, off, w):
    a = ap.analyze(on, off, {}, sorted(on), w_px=w)
    e0 = sorted(on)[0]
    clipped = (np.asarray(on[e0][0]) >= ap.CLIP) & ~(np.asarray(off[e0][0]) >= ap.CLIP)
    return a["k2"], a["profile"], float(np.sqrt(clipped.sum() / np.pi) / w)


def simulate(rows, arr, par, ch, idx, **kw):
    """ring features of the objects idx under camera par: K^2, profile, clipped radius"""
    b, w = LASERS[ch]["bin"], LASERS[ch]["w"]
    K, P, C = np.full((len(idx), NR), np.nan), np.full((len(idx), NR), np.nan), np.zeros(len(idx))
    for j, i in enumerate(idx):
        on, off, _ = shoot(arr[f"I{b}"][i].astype(float), arr[f"T{b}"][i].astype(float), rows[i], par, ch,
                           zlib.crc32((rows[i]["id"] + "|" + ch).encode()), **kw)
        K[j], P[j], C[j] = measure(on, off, w)
    return K, P, C


# ---------------------------------------------------------------------------------------------------------------------
# targets: what the real frames look like, without labels


def summary(K, P, C):
    """the statistics the fit matches: per ring the share of spots with a value, and the quartiles of the log
    brightness (in units of the clip level) and of the log K^2; and the quartiles of the clipped radius"""
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log10(np.where(P > 0, P, np.nan) / CLIP_LIN)
        lk = np.log10(np.clip(np.where(np.isfinite(K), K, np.nan), 1e-3, 5.0))
    q = lambda v: [[float(x) for x in np.nanpercentile(v, pc, 0)] for pc in (25, 50, 75)]
    return {"has_profile": np.isfinite(lp).mean(0).tolist(), "has_k2": np.isfinite(lk).mean(0).tolist(),
            "log_profile": q(lp), "log_k2": q(lk), "clip_radius": [float(x) for x in np.percentile(C, (25, 50, 75))]}


def loss(sim, real):
    """squared distance between two summaries; rings count where at least 30% of the real spots have a value"""
    t = {}
    for name, has in (("log_profile", "has_profile"), ("log_k2", "has_k2")):
        ok = np.array(real[has]) >= 0.3
        d = np.array(sim[name])[:, ok] - np.array(real[name])[:, ok]
        d = np.where(np.isfinite(d), d, 2.0)                         # a ring the simulation never fills counts as far off
        t[name] = float(np.mean(d ** 2))
    t["availability"] = float(np.mean((np.array(sim["has_k2"]) - np.array(real["has_k2"])) ** 2))
    t["clip_radius"] = float(np.mean((np.array(sim["clip_radius"]) - np.array(real["clip_radius"])) ** 2))
    t["total"] = t["log_profile"] + 0.25 * t["log_k2"] + 4.0 * t["availability"] + 0.25 * t["clip_radius"]
    return t


def real_features(e06, ch):
    import pandas as pd
    z = np.load(os.path.join(e06, "rings_real_corrected_radii.npz"))
    sp = pd.read_csv(os.path.join(e06, "spots_corrected_radii.csv"))
    sp = sp[sp["ch"] == ch]
    use = sp["usable"].to_numpy(bool)
    return z[f"k2|{ch}|own"][use], z[f"profile|{ch}|own"][use], sp["clip_radius_eq_w"].to_numpy(float)[use], \
        sp["ambient_share"].to_numpy(float)[use]


def targets(args):
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for ch in LASERS:
        K, P, C, A = real_features(args.e06, ch)
        res[ch] = summary(K, P, C)
        res[ch]["spots"] = int(len(C))
        res[ch]["room_light"] = [float(x) for x in np.percentile(A, (25, 50, 75))]
        print(ch, "spots", len(C), "clip radius quartiles", np.round(res[ch]["clip_radius"], 2).tolist(),
              "rings with a value", np.round(res[ch]["has_k2"], 2).tolist())
        print("   median log brightness over clip:", np.round(res[ch]["log_profile"][1], 2).tolist())
        print("   median log K2:                  ", np.round(res[ch]["log_k2"][1], 2).tolist())
    with open(os.path.join(args.out, "targets.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------------------------------------------------------------
# fit


def split(rows):
    """fit on the scenes with an even number, check on the odd ones (a scene is a material parameter combination)"""
    num = np.array([int("".join(c for c in r["scene"] if c.isdigit())) for r in rows])
    return np.nonzero(num % 2 == 0)[0], np.nonzero(num % 2 == 1)[0]


def total_loss(rows, arr, par, idx, tg):
    parts = {}
    for ch in LASERS:
        parts[ch] = loss(summary(*simulate(rows, arr, par, ch, idx)), tg[ch])
    return sum(p["total"] for p in parts.values()), parts


def draw(rng):
    par = {}
    for k, (lo, hi) in BOUNDS.items():
        par[k] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi))) if k in LOG else float(rng.uniform(lo, hi))
    return par


def search(rows, arr, fit_idx, tg, trials, sweeps, seed, glow=True, jobs=6, t0=None):
    """random draws over the whole box, then steps along one parameter at a time around the best, halving the step
    when no step helps. With glow=False the glow is switched off and its three parameters stay out of the search."""
    from joblib import Parallel, delayed
    t0 = t0 or time.time()
    rng = np.random.default_rng(seed)
    free = [k for k in BOUNDS if glow or k not in ("g", "r0", "p")]

    def evaluate(pars):
        return [v[0] for v in Parallel(n_jobs=jobs)(delayed(total_loss)(rows, arr, p, fit_idx, tg) for p in pars)]

    pars = [draw(rng) if glow else dict(draw(rng), g=0.0) for _ in range(trials)]
    L = evaluate(pars)
    ranked = sorted(zip(L, range(len(pars))))
    best_L, best = ranked[0][0], pars[ranked[0][1]]
    print(f"{trials} random draws ({'with' if glow else 'without'} glow): best {best_L:.3f}, {time.time() - t0:.0f} s", flush=True)
    step = 0.5
    for sweep in range(sweeps):
        cand = []
        for k in free:
            lo, hi = BOUNDS[k]
            for sgn in (-1, 1):
                par = dict(best)
                par[k] = float(np.clip(best[k] * 10 ** (sgn * step * 0.5), lo, hi)) if k in LOG else \
                    float(np.clip(best[k] + sgn * step * 0.25 * (hi - lo), lo, hi))
                cand.append(par)
        Lc = evaluate(cand)
        j = int(np.argmin(Lc))
        if Lc[j] < best_L - 1e-6:
            best_L, best = Lc[j], cand[j]
        else:
            step *= 0.5
        print(f"  sweep {sweep + 1}: step {step:.3f}, loss {best_L:.3f}, {time.time() - t0:.0f} s", flush=True)
        if step < 0.04:
            break
    return best_L, best, [{"loss": l, **pars[i]} for l, i in ranked[:10]]


def fit(args):
    rows, arr = load_cache(args.cache)
    tg = json.load(open(os.path.join(args.out, "targets.json"), encoding="utf-8"))
    fit_idx, _ = split(rows)
    fit_idx = fit_idx[::args.thin]
    t0 = time.time()
    base, base_parts = total_loss(rows, arr, AS_MEASURED, fit_idx, tg)
    print(f"as measured (no glow): loss {base:.3f}", {ch: {k: round(v, 3) for k, v in p.items()} for ch, p in base_parts.items()}, flush=True)
    best_L, best, top = search(rows, arr, fit_idx, tg, args.trials, args.sweeps, 0, True, t0=t0)
    # the same search without a glow: how much of the fit the glow carries
    ng_L, ng, _ = search(rows, arr, fit_idx, tg, args.trials, args.sweeps, 1, False, t0=t0)
    _, parts = total_loss(rows, arr, best, fit_idx, tg)
    _, ng_parts = total_loss(rows, arr, ng, fit_idx, tg)
    res = {"fitted": best, "loss": best_L, "loss_parts": parts, "no_glow": ng, "loss_no_glow": ng_L, "loss_parts_no_glow": ng_parts,
           "as_measured": AS_MEASURED, "loss_as_measured": base, "loss_parts_as_measured": base_parts,
           "objects_in_fit": int(len(fit_idx)), "random_draws": args.trials, "runtime_s": round(time.time() - t0, 1),
           "top_draws": top}
    with open(os.path.join(args.out, "fit.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print("fitted camera:", {k: round(v, 4) for k, v in best.items()}, "loss", round(best_L, 3))
    print("best without a glow:", {k: round(v, 4) for k, v in ng.items()}, "loss", round(ng_L, 3))


# ---------------------------------------------------------------------------------------------------------------------
# check: can the simulated frames still be told from the real ones?


def table(K, P, C, A):
    """one row per spot for the real-against-simulated test: log brightness and log K^2 per ring, clipped radius,
    room light"""
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log10(np.where(P > 0, P, np.nan) / CLIP_LIN)
        lk = np.log10(np.clip(np.where(np.isfinite(K), K, np.nan), 1e-3, 5.0))
    return np.column_stack([lp, lk, C, A])


def tell_apart(Xr, Xs, seed=0):
    """cross-validated area under the curve of a classifier that separates real spots from simulated ones: 0.5 means
    it cannot, 1.0 means every spot gives itself away"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    X = np.vstack([Xr, Xs])
    X = X[:, np.isfinite(X).sum(0) >= 10]                            # a ring no spot ever fills is no column
    y = np.r_[np.ones(len(Xr)), np.zeros(len(Xs))]
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.1, random_state=seed)
        m.fit(X[tr], y[tr])
        s[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, s))


def check(args):
    rows, arr = load_cache(args.cache)
    tg = json.load(open(os.path.join(args.out, "targets.json"), encoding="utf-8"))
    ft = json.load(open(os.path.join(args.out, "fit.json"), encoding="utf-8"))
    _, held = split(rows)
    room = np.array([r["room"] for r in rows])
    res = {"held_out_objects": int(len(held)), "cameras": {}}
    for name, par in (("as measured", ft["as_measured"]), ("fitted without a glow", ft["no_glow"]), ("fitted", ft["fitted"])):
        res["cameras"][name] = {}
        for ch in LASERS:
            Kr, Pr, Cr, Ar = real_features(args.e06, ch)
            K, P, C = simulate(rows, arr, par, ch, held)
            auc = [tell_apart(table(Kr, Pr, Cr, Ar), table(K, P, C, room[held]), s) for s in range(3)]
            res["cameras"][name][ch] = {"loss": loss(summary(K, P, C), tg[ch]), "auc_real_against_simulated": float(np.mean(auc)),
                                        "auc_runs": auc, "summary": summary(K, P, C)}
            print(f"{name:22s} {LASERS[ch]['name']}: loss on held-out objects {res['cameras'][name][ch]['loss']['total']:.3f}, "
                  f"real against simulated AUC {np.mean(auc):.3f}", flush=True)
    # two real halves against each other: what the test gives when nothing differs
    for ch in LASERS:
        Kr, Pr, Cr, Ar = real_features(args.e06, ch)
        Xr = table(Kr, Pr, Cr, Ar)
        a = []
        for s in range(10):
            perm = np.random.default_rng(s).permutation(len(Xr))
            a.append(tell_apart(Xr[perm[:len(Xr) // 2]], Xr[perm[len(Xr) // 2:]], s))
        res.setdefault("real_half_against_real_half", {})[ch] = {"mean": float(np.mean(a)), "min": float(min(a)), "max": float(max(a))}
        print(f"real half against real half, {LASERS[ch]['name']}: {np.mean(a):.3f} ({min(a):.3f} to {max(a):.3f})")
    with open(os.path.join(args.out, "check.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------------------------------------------------------------
# readout: E05's test on the fitted frames, and on the same frames with one thing changed


def readout(args):
    sys.path.insert(0, os.path.join(HERE, "..", "e06_pilot_analysis_3dai"))
    import run_e06 as e6
    rows, arr = load_cache(args.cache)
    ft = json.load(open(os.path.join(args.out, "fit.json"), encoding="utf-8"))
    y, scene = np.array([r["class"] for r in rows]), np.array([r["scene"] for r in rows])
    allidx = np.arange(len(rows))
    fitted = ft["fitted"]
    noglow = dict(fitted, g=0.0)
    best = dict(room=False, exposures=(1.0, 8.0, 64.0), bracket=True, frames=2, jpeg=None)
    good = dict(fitted, full_well=10000.0)                           # E05's sensor instead of the fitted, noisier one
    cases = {"fitted camera": (fitted, {}),
             "room light off": (fitted, dict(room=False)),
             "exposures bracketed (nothing clips)": (fitted, dict(exposures=(1.0, 8.0, 64.0), bracket=True)),
             "room light off, bracketed": (fitted, dict(room=False, exposures=(1.0, 8.0, 64.0), bracket=True)),
             "room light off, bracketed, two frames, no JPEG": (fitted, best),
             "the same without the glow": (noglow, best),
             "fitted camera without the glow": (noglow, {}),
             # added after the fit, whose full well ran into the lower bound of its box: a quieter sensor
             "room light off, bracketed, two frames, no JPEG, quiet sensor": (good, best),
             "the same without the glow (quiet sensor)": (dict(good, g=0.0), best)}
    res = {"chance": 1 / 6, "cases": {}}
    for name, (par, kw) in cases.items():
        res["cases"][name] = {}
        for ch in LASERS:
            kw2 = dict(kw)
            if kw2.pop("bracket", False):
                kw2["exposure"] = 1.0                                 # the standard exposure: the brightest peak at a tenth of the range
            K, P, C = simulate(rows, arr, par, ch, allidx, **kw2)
            a = {"k2|x": K, "profile|x": P}
            r = {w: e05.score(y, e05.loso(e05.features(a, "x", w), y, scene)) for w in ("PM", "P", "M")}
            r["PM_boosted_trees"] = e05.score(y, e05.loso(e05.features(a, "x", "PM"), y, scene, "trees"))
            tw = e6.twin(e05.features(a, "x", "PM"), y, scene, args.n_rep if name == "fitted camera" else max(100, args.n_rep // 3))
            r["twin"] = {k: v for k, v in tw.items() if k != "values"}
            if name == "fitted camera":
                r["twin"]["values"] = tw["values"]
            r["rings_with_k2"] = float(np.isfinite(K).mean())
            res["cases"][name][ch] = r
            print(f"{name:62s} {LASERS[ch]['name']}: ridge {r['PM']['balanced_accuracy']:.3f} {np.round(r['PM']['ci95'], 2).tolist()}, "
                  f"trees {r['PM_boosted_trees']['balanced_accuracy']:.3f}, twin {r['twin']['median']:.3f} "
                  f"({r['twin']['p05']:.3f} to {r['twin']['p95']:.3f})", flush=True)
    with open(os.path.join(args.out, "readout.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["targets", "fit", "check", "readout"])
    p.add_argument("--cache")
    p.add_argument("--e06")
    p.add_argument("--e05")
    p.add_argument("--out", required=True)
    p.add_argument("--trials", type=int, default=300)
    p.add_argument("--sweeps", type=int, default=12)
    p.add_argument("--thin", type=int, default=1, help="fit: use every n-th object of the fitting half")
    p.add_argument("--n-rep", type=int, default=300)
    a_ = p.parse_args()
    {"targets": targets, "fit": fit, "check": check, "readout": readout}[a_.step](a_)
