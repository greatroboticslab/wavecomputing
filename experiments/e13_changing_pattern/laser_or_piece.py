r"""E13, test 5: does the laser change, or does the light change the piece where it falls? Plan: lab notebook entry (as).

    python -P laser_or_piece.py --out ../../results/e13 [--photons 120000] [--jobs 4]

Photons walk through a thick cloudy medium (isotropic scattering, reflection at the inside of the surface by Fresnel's
law). Every photon that comes back out has two scores from the same path:

    L = the length of its path in the medium             a change of wavelength turns its phase by kappa x L
    J = the sum of h along its path                      a change of the piece in proportion to the absorbed light h turns
                                                         its phase by beta x J

h is the light absorbed per mm3 for one unit of light sent in, tallied by a first pass of the same walk: as it is, spread by
heat conduction for 0.55 s, or for 20 s (what earlier switch-ons left behind; added after the first run). The match of the two speckle patterns at distance r is |mean of exp(i phase)|^2 over
the photons that come out there. kappa and beta are set so that -ln(match) between 70 and 110 px is the measured one; what is
compared is how much larger it is between 150 and 250 px (the growth Q).

Checks: light out + light absorbed = light in; the match for a change of wavelength against diffusion theory (theory.py).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import changing_pattern as cp  # noqa: E402
import theory  # noqa: E402

PX = theory.PX_PER_MM
SCATTER, ABSORB = (0.6, 1.0, 1.6, 3.0), (0.003, 0.03, 0.1)              # 1/mm
INDEX, BEAM = 1.46, 0.5                                                  # refractive index; beam radius (1/e2) in mm
HEAT = [float(np.sqrt(2 * 0.08 * t)) for t in (0.0, 0.55, 20.0)]         # mm: heat conduction at 0.08 mm2/s for t seconds
PIECE = ("piece", "piece, heat spread", "piece, heat of 20 s")
NEAR, FAR = ((65, 80), (80, 95), (95, 110)), ((150, 175), (175, 200), (200, 230), (230, 250))
ALL = NEAR + ((110, 130), (130, 150)) + FAR
LONGEST, CELL, CELLS, SUB = 200.0, 0.1, 150, 4                            # mm; mm; cells each way; points per flight
PATH_PER_DEGREE, HEAT_CAPACITY, TIME = 2.5e-4, 2.2e-3, 0.3                # 1/K (upper limit), J/(mm3 K), s between the two photos
GREEN = 530e-6                                                           # mm


def fresnel(c, n=INDEX):
    """share reflected back inside for unpolarised light that meets the surface at cos = c from inside"""
    s = n * np.sqrt(np.maximum(1 - c * c, 0))
    out = np.ones_like(c)
    ok = s < 1
    t = np.sqrt(1 - s[ok] ** 2)
    a, b = (n * c[ok] - t) / (n * c[ok] + t), (n * t - c[ok]) / (n * t + c[ok])
    out[ok] = 0.5 * (a * a + b * b)
    return out


def walk(musp, photons, seed, score):
    """photons one flight at a time; score(positions, lengths of the pieces, path so far, index of the photon) for every flight.
    Returns the exit radius and path length of the photons that came out, and their numbers."""
    rng = np.random.default_rng(seed)
    ids = np.arange(photons)
    p = np.zeros((photons, 3))
    p[:, :2] = rng.normal(0, BEAM / 2, (photons, 2))
    u = np.zeros((photons, 3))
    u[:, 2] = 1.0
    path = np.zeros(photons)
    out = []
    while len(ids):
        L = rng.exponential(1.0 / musp, len(ids))
        zend = p[:, 2] + u[:, 2] * L
        hit = zend < 0
        leave = np.zeros(len(ids), bool)
        if hit.any():
            leave[hit] = rng.random(hit.sum()) >= fresnel(-u[hit, 2])
            L = np.where(leave, p[:, 2] / np.maximum(-u[:, 2], 1e-12), L)
        for j in range(SUB):
            q = p + u * (L * (j + 0.5) / SUB)[:, None]
            q[:, 2] = np.abs(q[:, 2])                                    # a reflected flight runs on in the mirror
            score(q, L / SUB, path + L * (j + 0.5) / SUB, ids)
        p = p + u * L[:, None]
        path = path + L
        out.append((ids[leave], np.hypot(p[leave, 0], p[leave, 1]), path[leave]))
        go = ~leave & (path < LONGEST)
        p, path, ids = p[go], path[go], ids[go]
        p[:, 2] = np.abs(p[:, 2])
        c, f = rng.uniform(-1, 1, len(ids)), rng.uniform(0, 2 * np.pi, len(ids))
        s = np.sqrt(1 - c * c)
        u = np.stack([s * np.cos(f), s * np.sin(f), c], 1)
    i, r, L = (np.concatenate([o[k] for o in out]) for k in range(3))
    return i, r, L, 1.0 - len(i) / photons


def cell(q):
    a = np.minimum((np.hypot(q[:, 0], q[:, 1]) / CELL).astype(np.int64), CELLS)
    b = np.minimum((q[:, 2] / CELL).astype(np.int64), CELLS)
    return a * (CELLS + 1) + b


def one(job):
    musp, photons, seed = job
    size = (CELLS + 1) ** 2
    H = np.zeros((len(ABSORB), len(HEAT), size))
    blur = np.random.default_rng(seed + 1000)

    def tally(q, dl, sofar, ids):
        w = [np.exp(-m * sofar) * dl for m in ABSORB]
        g = blur.standard_normal(q.shape)
        for b, spread in enumerate(HEAT):
            s = q + spread * g
            s[:, 2] = np.abs(s[:, 2])                                    # no heat leaves through the surface
            k = cell(s)
            for i in range(len(ABSORB)):
                H[i, b] += np.bincount(k, w[i], size)

    i, r, L, stay = walk(musp, photons, seed, tally)
    absorbed = [float(ABSORB[m] * H[m, 0].sum() / photons) for m in range(len(ABSORB))]
    outside = [float(np.exp(-ABSORB[m] * L).sum() / photons) for m in range(len(ABSORB))]
    vol = np.pi * CELL ** 3 * np.repeat(2 * np.arange(CELLS + 1) + 1, CELLS + 1)
    h = H * np.array(ABSORB)[:, None, None] / photons / vol
    h.reshape(len(ABSORB), len(HEAT), CELLS + 1, CELLS + 1)[:, :, CELLS, :] = 0    # the last cells collect what is further out
    h.reshape(len(ABSORB), len(HEAT), CELLS + 1, CELLS + 1)[:, :, :, CELLS] = 0
    J = np.zeros((len(ABSORB), len(HEAT), photons), np.float64)

    def along(q, dl, sofar, ids):
        k = cell(q)
        for m in range(len(ABSORB)):
            for b in range(len(HEAT)):
                J[m, b, ids] += h[m, b][k] * dl

    i, r, L, stay = walk(musp, photons, seed, along)                      # the same photons again
    J = J[:, :, i]
    res = {"scattering": musp, "still_inside": stay, "light_out": outside, "light_absorbed": absorbed, "media": []}
    ring = {z: (r * PX >= z[0]) & (r * PX < z[1]) for z in ALL}

    def change(phase, w, zones):
        return float(np.mean([-np.log(np.abs((w[ring[z]] * np.exp(1j * phase[ring[z]])).sum() / w[ring[z]].sum()) ** 2) for z in zones]))

    # check against diffusion theory: a change of 5 pm, absorption 0.03 per mm
    kap = 2 * np.pi * INDEX * 5e-9 / GREEN ** 2
    w = np.exp(-0.03 * L)
    chk = []
    for lo, hi in ((2, 3), (4, 6)):
        k = (r >= lo) & (r < hi)
        rr = np.linspace(lo, hi, 60)
        f = np.abs((theory.kernel(rr, 0.03, musp, INDEX, kap) * rr).sum() / (theory.kernel(rr, 0.03, musp, INDEX).real * rr).sum()) ** 2
        chk.append([float(np.abs((w[k] * np.exp(1j * kap * L[k])).sum() / w[k].sum()) ** 2), float(f)])
    res["check_5pm_walk_and_theory"] = chk

    for m, mua in enumerate(ABSORB):
        w = np.exp(-mua * L)
        rec = {"absorption": mua, "photons_far": [int(ring[z].sum()) for z in FAR], "median_path_near_far_mm": [
            float(np.median(L[np.any([ring[z] for z in zz], 0)])) for zz in (NEAR, FAR)]}
        for name, x in (("wavelength", L),) + tuple((n, J[m, b]) for b, n in enumerate(PIECE)):
            unit = x / np.average(x, weights=w)                          # phases in units of the mean score
            got = {}
            for near in MEASURED_NEAR:
                f = lambda a: change(np.exp(a) * unit, w, NEAR) - near
                grid = np.linspace(-6, 5, 45)
                v = [f(a) for a in grid]
                k = next((n for n in range(len(v) - 1) if v[n] < 0 <= v[n + 1]), None)
                if k is None:
                    got["%.2f" % near] = None
                    continue
                a = np.exp(brentq(f, grid[k], grid[k + 1], xtol=1e-3))
                scale = float(a / np.average(x, weights=w))
                e = {"Q": change(a * unit, w, FAR) / near, "by_ring": [change(a * unit, w, (z,)) for z in ALL]}
                if name == "wavelength":
                    e["pm"] = theory.picometres(scale, GREEN, INDEX)
                else:
                    e["milliwatts"] = 1e3 * scale * GREEN * HEAT_CAPACITY / (2 * np.pi * PATH_PER_DEGREE * TIME)
                got["%.2f" % near] = e
            rec[name] = got
        res["media"].append(rec)
    return res


def measured(out):
    """growth of -ln(match) on the green spots of the white blocks, from the fitted c(ring) of test 4"""
    with open(os.path.join(out, "one_number.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    rows = []
    for s in d["spots"]:
        if s["laser"] != 4 or s["object"] not in ("white plastic 01", "white plastic 02") or "fit" not in s:
            continue
        f = s["fit"]
        v = np.array(f["c"]) * abs(f["positions"][1]) ** f["power"]
        r = np.array(f["ring_radius"])
        pick = lambda zones: [float(v[(r >= lo) & (r < hi)][0]) for lo, hi in zones]
        n, q = pick(NEAR), pick(FAR)
        # error of each value: the smallest relative error among the pairs of that ring
        err = []
        for zones, val in ((NEAR, n), (FAR, q)):
            e = []
            for (lo, hi), x in zip(zones, val):
                p = [a for a in s["pairs"] if lo <= a["radius"] < hi and a["match"] > 0.03]
                e.append(min(a["error"] / a["match"] / max(-np.log(a["match"]), 0.05) for a in p) * x)
            err.append(float(np.sqrt(np.sum(np.square(e))) / len(e)))
        N, F = float(np.mean(n)), float(np.mean(q))
        rows.append({"id": s["id"], "near": N, "far": F, "Q": F / N, "Q_error": F / N * float(np.hypot(err[0] / N, err[1] / F))})
    return rows


MEASURED_NEAR = ()


def start(near):
    global MEASURED_NEAR
    MEASURED_NEAR = near


def main(a):
    rows = measured(a.out)
    for q in rows:
        print("%-26s green: -ln(match) near %.2f far %.2f, growth Q %.2f +- %.2f" % (q["id"], q["near"], q["far"], q["Q"], q["Q_error"]))
    near = tuple(round(q["near"], 2) for q in rows)
    with Pool(a.jobs, initializer=start, initargs=(near,)) as p:
        res = p.map(one, [(m, a.photons, 7 + k) for k, m in enumerate(SCATTER)], chunksize=1)
    for r in res:
        print("scattering %.1f: out + absorbed %s (still inside %.1f%%); 5 pm, walk and theory: %s" % (
            r["scattering"], " ".join("%.3f" % (x + y) for x, y in zip(r["light_out"], r["light_absorbed"])), 100 * r["still_inside"],
            "  ".join("%.2f %.2f" % tuple(c) for c in r["check_5pm_walk_and_theory"])))
        for m in r["media"]:
            for name in ("wavelength",) + PIECE:
                e = m[name]
                print("   absorption %.3f %-18s Q %s   %s   (path near, far %.0f %.0f mm)" % (
                    m["absorption"], name, " ".join("%5.2f" % e[k]["Q"] if e[k] else "  -- " for k in e),
                    " ".join(("%.3g pm" % e[k]["pm"] if "pm" in e[k] else "%.3g mW" % e[k]["milliwatts"]) if e[k] else "--" for k in e), *m["median_path_near_far_mm"]))
    verdict = []
    for q, k in zip(rows, ["%.2f" % n for n in near]):
        best = {name: [m[name][k] for r in res for m in r["media"] if m[name][k]] for name in ("wavelength",) + PIECE}
        verdict.append({"id": q["id"], "Q": q["Q"], "Q_error": q["Q_error"], "Q_wavelength": [min(e["Q"] for e in best["wavelength"]), max(e["Q"] for e in best["wavelength"])],
                        "Q_piece": [min(e["Q"] for n in PIECE for e in best[n]), max(e["Q"] for n in PIECE for e in best[n])],
                        "least_milliwatts": min(e["milliwatts"] for e in best["piece, heat spread"])})
        print(json.dumps(verdict[-1]))
    cp.write(a.out, "laser_or_piece.json", {"measured": rows, "walk": res, "verdict": verdict, "photons": a.photons, "rings": ALL})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="../../results/e13")
    p.add_argument("--photons", type=int, default=120000)
    p.add_argument("--jobs", type=int, default=4)
    main(p.parse_args())
