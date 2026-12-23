r"""E13, test 3: does diffusion theory with one change of wavelength per laser give the match by distance?

    python -P theory.py check
    python -P theory.py profiles <folder wave_pilot> --out ../../results/e13 --jobs 5     brightness by distance, 1 px steps
    python -P theory.py fit --out ../../results/e13                                      the solid white block (needs rings.json, profiles.json)

The spot on a cloudy medium = the beam as the camera sees it on steel (beam and lens together), a share s of it sent back
by the surface, the rest convolved with the diffusion kernel R(rho) of Farrell, Patterson and Wilson (E11's tissue.py).
Two photos taken at wavelengths that differ by dl: light that travelled a path of length p inside the medium (index n)
has turned its phase by 2 pi n p dl / l^2. Averaged over all paths that is the same kernel with the absorption mu_a
replaced by mu_a + i kappa, kappa = 2 pi n dl / l^2 (as for the frequency response of a turbid medium; Webster et al.
2003). With G = s beam + (1 - s) beam * R, the match of the two speckle patterns at distance r is |G_kappa(r) / G_0(r)|^2.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import changing_pattern as cp  # noqa: E402
from changing_pattern import fl  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "e11_tissue_sim"))
import tissue  # noqa: E402

PX_PER_MM = 29.5             # 31 along one direction of the picture and 28 along the other (slant); their geometric mean
N_PLASTIC = 1.46
WAVELENGTH = {1: 635e-6, 2: 635e-6, 4: 530e-6}         # mm
BLOCK = "white plastic 02"


def kernel(rho, mua, musp, n, kappa=0.0):
    """Farrell's reflectance with mu_a -> mu_a + i kappa in the decay rate; the sources stay where they are"""
    mut = mua + musp
    z0, zb = 1.0 / mut, 2 * tissue.a_factor(n) / (3 * mut)
    mueff = np.sqrt(3 * (mua + 1j * kappa) * mut)

    def F(z):
        r = np.sqrt(rho ** 2 + z ** 2)
        return z * (mueff + 1.0 / r) * np.exp(-mueff * r) / r ** 2

    return musp / mut / (4 * np.pi) * (F(z0) + F(z0 + 2 * zb))


class Model:
    """a round spot on a grid of `step` pixels; everything is a function of the distance from the centre"""

    def __init__(self, core, px_per_mm, n=N_PLASTIC, step=2.5, size=320):
        self.d, self.size, self.scale, self.n = step, size, px_per_mm, n
        ax = (np.arange(size) - size // 2) * step
        self.r = np.hypot(*np.meshgrid(ax, ax))
        x = np.arange(len(core)) + 0.5
        c = np.interp(self.r, x, core, right=0.0)
        self.core = c / c.sum()
        self.fc = np.fft.rfft2(np.fft.ifftshift(self.core))
        self.bins = np.floor(self.r / step).astype(int)
        self.count = np.bincount(self.bins.ravel())
        self.rb = np.bincount(self.bins.ravel(), self.r.ravel()) / np.maximum(self.count, 1)

    def radial(self, img):
        return np.bincount(self.bins.ravel(), img.ravel()) / np.maximum(self.count, 1)

    def glow(self, mua, musp, kappa=0.0):
        """beam * kernel, as a radial profile; normalised by the light of the kernel at kappa = 0"""
        rho = np.maximum(self.r, 0.35 * self.d) / self.scale
        k0 = kernel(rho, mua, musp, self.n).real
        k = kernel(rho, mua, musp, self.n, kappa) if kappa else k0
        out = np.fft.irfft2(np.fft.rfft2(np.fft.ifftshift(k.real)) * self.fc, k.shape)
        if kappa:
            out = out + 1j * np.fft.irfft2(np.fft.rfft2(np.fft.ifftshift(k.imag)) * self.fc, k.shape)
            a = np.fft.fftshift(out)
            return (self.radial(a.real) + 1j * self.radial(a.imag)) / k0.sum()
        return self.radial(np.fft.fftshift(out)) / k0.sum()

    def spot(self, s, mua, musp, kappa=0.0):
        return s * self.radial(self.core) + (1 - s) * self.glow(mua, musp, kappa)

    def match(self, s, mua, musp, kappa):
        return np.abs(self.spot(s, mua, musp, kappa) / self.spot(s, mua, musp)) ** 2


def picometres(kappa, wavelength, n=N_PLASTIC):
    return kappa * wavelength ** 2 / (2 * np.pi * n) * 1e9


# ---------------------------------------------------------------------------------------------------------------------


def check(a):
    rho = np.linspace(0.05, 8, 200)
    for mua, musp in ((0.01, 1.0), (0.05, 2.0), (1.0, 10.0)):
        print("kappa = 0 against E11's kernel: largest deviation %.1e" % np.max(np.abs(kernel(rho, mua, musp, 1.4).real / tissue.reflectance(rho, mua, musp, 1.4) - 1)))
    # the match as a Fourier transform of the path lengths: random walk against the formula
    rng = np.random.default_rng(3)
    mua, musp, n = 0.01, 1.5, 1.46
    N, longest = 150000, 150.0
    x, y, z, path = np.zeros(N), np.zeros(N), np.full(N, 1.0 / (mua + musp)), np.full(N, 1.0 / (mua + musp))
    R, P = [], []
    while len(x):
        L, u, ph = rng.exponential(1.0 / musp, len(x)), rng.uniform(-1, 1, len(x)), rng.uniform(0, 2 * np.pi, len(x))
        t = np.sqrt(1 - u * u)
        x, y, z, path = x + L * t * np.cos(ph), y + L * t * np.sin(ph), z + L * u, path + L
        up = z <= 0
        R.append(np.hypot(x[up], y[up]))
        P.append(path[up])
        go = ~up & (path < longest)
        x, y, z, path = x[go], y[go], z[go], path[go]
    R, P = np.concatenate(R), np.concatenate(P)
    print("random walk with the same index inside and outside (A = 1): %d of %d photons back out within a path of %.0f mm" % (len(R), N, longest))
    f = tissue.a_factor
    tissue.a_factor = lambda n_: 1.0
    for dl in (1e-9, 5e-9):
        kap = 2 * np.pi * n * dl / (635e-6) ** 2
        row = []
        for lo, hi in ((1, 1.5), (2, 3), (4, 6)):
            k = (R >= lo) & (R < hi)
            w = np.exp(-mua * P[k])
            mc = abs((w * np.exp(1j * kap * P[k])).sum() / w.sum()) ** 2
            rr = np.linspace(lo, hi, 60)
            num = (kernel(rr, mua, musp, n, kap) * rr).sum() / (kernel(rr, mua, musp, n).real * rr).sum()
            row.append("%g to %g mm: walk %.2f, formula %.2f" % (lo, hi, mc, abs(num) ** 2))
        print("change of %.0f pm:  %s" % (dl * 1e9, ";  ".join(row)))
    tissue.a_factor = f


def profile_one(job):
    cap, ch, root = job
    lut = fl.luts(root)
    light, r, phi = cp.spot(cap, ch, lut)
    k = np.floor(r).astype(int)
    n = np.bincount(k.ravel(), minlength=cp.HALF)[:cp.HALF]
    p = np.bincount(k.ravel(), light.ravel(), minlength=cp.HALF)[:cp.HALF] / np.maximum(n, 1)
    return {"id": cap["id"], "object": cap["object"], "group": cap["session_group"], "pose": cap["pose"], "laser": ch,
            "light": [float("%.5g" % v) for v in p]}


def profiles(a):
    jobs = [(c, ch, a.root) for c in fl.captures(a.root) for ch in c["channels"]]
    with Pool(a.jobs) as p:
        rows = p.map(profile_one, jobs)
    cp.write(a.out, "profiles.json", {"meaning": "mean light in rings of 1 pixel around the spot's centre (0 to 1 px, 1 to 2 px, ...), in units of exposure -13", "spots": rows})


def fit_one(job):
    q, steel, ring, scale = job
    ch = q["laser"]
    mod = Model(np.array(steel), scale)
    x = np.arange(cp.HALF) + 0.5
    R = np.geomspace(12, 130, 28)
    ly = np.log(np.interp(R, x, np.array(q["light"])))

    def miss_log(t):
        s, mua, musp = 1 / (1 + np.exp(-t[0])), np.exp(t[1]), np.exp(t[2])
        d = np.log(np.maximum(np.interp(R, mod.rb, mod.spot(s, mua, musp)), 1e-12)) - ly
        return d - d.mean()

    best = None
    for t0 in ((0.0, -4.0, 0.5), (-2.0, -5.0, 1.5), (1.5, -3.0, 0.0)):
        f = least_squares(miss_log, t0, bounds=([-8, -9, -2.5], [6, 2, 3.5]), max_nfev=40)
        if best is None or f.cost < best.cost:
            best = f
    s, mua, musp = 1 / (1 + np.exp(-best.x[0])), float(np.exp(best.x[1])), float(np.exp(best.x[2]))
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    rec = {"id": q["id"], "object": q["object"], "laser": ch, "surface_share": float(s), "mu_a": mua, "mu_s_reduced": musp, "brightness_rms_log": rms}
    rr, mm, ee = (np.array([d[k] for d in ring]) for k in ("radius", "match", "error"))
    top = 0.985                                                      # what the camera gives for a pattern that stands still (steel)

    def miss(lk):
        return float(np.mean((top * np.interp(rr, mod.rb, mod.match(s, mua, musp, np.exp(lk))) - mm) ** 2))

    g = np.linspace(np.log(1e-3), np.log(3.0), 25)
    k0 = g[int(np.argmin([miss(v) for v in g]))]
    o = minimize_scalar(miss, bounds=(k0 - 0.4, k0 + 0.4), method="bounded", options={"maxiter": 15})
    kap = float(np.exp(o.x))
    pred = top * np.interp(rr, mod.rb, mod.match(s, mua, musp, kap))
    rec.update(kappa_per_mm=kap, wavelength_change_pm=picometres(kap, WAVELENGTH[ch]), match_rms=float(np.sqrt(o.fun)),
               radius=rr.tolist(), match=mm.tolist(), error=ee.tolist(), predicted=pred.tolist())
    return rec


def fit(a):
    with open(os.path.join(a.out, "profiles.json"), encoding="utf-8") as fh:
        P = json.load(fh)["spots"]
    with open(os.path.join(a.out, "rings.json"), encoding="utf-8") as fh:
        M = json.load(fh)["spots"]
    area = np.arange(cp.HALF) + 0.5
    jobs = []
    for q in [q for q in P if q["object"] in cp.GLOWING]:
        steel = np.mean([np.array(s["light"]) / np.sum(np.array(s["light"]) * area) for s in P
                         if s["object"].startswith("bare") and s["group"] == q["group"] and s["laser"] == q["laser"]], 0)
        ring = [d for d in next(m for m in M if m["id"] == q["id"] and m["laser"] == q["laser"])["rings"] if "match" in d]
        jobs.append((q, steel.tolist(), ring, a.scale))
    with Pool(a.jobs) as p:
        out = p.map(fit_one, jobs, chunksize=1)
    for r in out:
        print("%-24s L%d  surface share %.2f  mu_a %.4f  mu_s' %5.2f /mm  brightness off by %3.0f %%  |  wavelength change %6.2f pm, match off by %.3f rms"
              % (r["id"], r["laser"], r["surface_share"], r["mu_a"], r["mu_s_reduced"], 100 * (np.exp(r["brightness_rms_log"]) - 1),
                 r["wavelength_change_pm"], r["match_rms"]))
    cp.write(a.out, "theory_fit.json", {"px_per_mm": a.scale, "index": N_PLASTIC, "spots": out})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "profiles", "fit"])
    p.add_argument("root", nargs="?")
    p.add_argument("--out", default="../../results/e13")
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--scale", type=float, default=PX_PER_MM)
    a_ = p.parse_args()
    {"check": check, "profiles": profiles, "fit": fit}[a_.step](a_)
