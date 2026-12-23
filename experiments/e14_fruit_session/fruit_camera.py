r"""E14, question 3: fruit flesh as the measured camera would see it. Plan: notebook (av).

    python -P fruit_camera.py --out ../../results/e14

Light spot on fruit flesh = a share sent back by the surface of the skin + diffusion theory (Farrell, as in E11), blurred with
the beam and the lens as they were measured on steel, on the measured scale, with speckle, cut at the camera's threshold and
read ring by ring from 12 to 250 px. Fruits of one kind differ in absorption, scattering and surface share; on top comes
the scatter that the pilot shows between two places on one piece. A linear discriminant learns from 40 simulated fruits
(20 of each kind) and is tested on 2,000.

Textbook values and a model: this says what to expect and how to measure, not what fruit does.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import gamma, ttest_1samp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e13_changing_pattern"))
import changing_pattern as cp  # noqa: E402
import theory  # noqa: E402
import tissue  # noqa: E402

RINGS = np.array(cp.RINGS, float)
FIRM = {"mua": 0.02, "musp": 1.6}                                        # per mm, E11
KINDS = {"soft": (1.0, 0.5), "bruised": (1.0, 0.68), "browned": (10.0, 1.0), "slightly browned": (2.0, 1.0)}      # factors on absorption, scattering
SPREADS = (0.1, 0.2, 0.3)
SURFACE = (0.05, 0.30)
INDEX = 1.36
FLOOR, LIGHT = 0.157, 40.1524                                            # the camera's threshold; the longest exposure (E12)
CONTRAST = 0.55                                                          # speckle contrast in a glow (E12)
WHITE_REFLECTS = 0.7                                                     # assumed for the solid white block, to set the amount of light


def ring_mean(light):
    r = np.arange(len(light)) + 0.5
    return np.array([np.average(light[(r >= lo) & (r < hi)], weights=r[(r >= lo) & (r < hi)]) for lo, hi in zip(RINGS[:-1], RINGS[1:])])


def seen(mean, cut=True):
    """what is left of a ring's mean brightness when every pixel below the threshold counts as zero (speckle: gamma law)"""
    if not cut:
        return mean
    k = 1 / CONTRAST ** 2
    t = FLOOR / LIGHT
    return mean * gamma.sf(t / np.maximum(mean, 1e-12) * k, k + 1)


class Fruit:
    """ring brightness, in the camera's light units, on a grid of absorption and scattering; interpolated in between"""

    def __init__(self, core, power):
        self.m = theory.Model(core, theory.PX_PER_MM, INDEX)
        self.power = power
        self.a = np.geomspace(0.004, 0.8, 24)
        self.s = np.geomspace(0.3, 5.0, 16)
        glow = np.array([[self.rings(self.m.glow(x, y)) * tissue.total_reflectance_closed_form(x, y, INDEX) for y in self.s] for x in self.a])
        self.f = RegularGridInterpolator((np.log(self.a), np.log(self.s)), np.log(glow), bounds_error=False, fill_value=None)
        self.surface = self.rings(self.m.radial(self.m.core))

    def rings(self, radial):
        """from the model's radial profile (light per model pixel) to light per camera pixel in each ring"""
        r = np.arange(250) + 0.5
        return ring_mean(np.interp(r, self.m.rb, radial) / self.m.d ** 2)

    def __call__(self, mua, musp, share):
        """share = the part of the beam sent back by the surface; the rest enters the flesh"""
        g = np.exp(self.f(np.stack([np.log(mua), np.log(musp)], -1)))
        return self.power * (share[:, None] * self.surface + (1 - share)[:, None] * g)


def spread_of(spread, n, rng):
    """n factors around 1 with this relative spread (lognormal, mean 1)"""
    ln = np.sqrt(np.log(1 + spread ** 2))
    return np.exp(ln * rng.standard_normal(n) - ln ** 2 / 2)


def place(fruit, mua, musp, share, scatter, rng, cut=True):
    """log ring brightness of one place on each fruit, with the scatter between places"""
    x = np.log(np.maximum(seen(fruit(mua, musp, share), cut), 1e-5))
    return x + rng.standard_normal((len(mua), len(scatter))) @ scatter / np.sqrt(2 * len(scatter))


def draw(fruit, kind, spread, n, scatter, rng, cut=True):
    fa, fs = KINDS.get(kind, (1.0, 1.0))
    mua = FIRM["mua"] * fa * spread_of(spread, n, rng)
    musp = FIRM["musp"] * fs * spread_of(spread, n, rng)
    return place(fruit, mua, musp, rng.uniform(*SURFACE, n), scatter, rng, cut)


def draw_pair(fruit, kind, spread, within, n, scatter, rng):
    """the place in question minus a sound place on the same fruit; the two places differ by `within` among themselves"""
    fa, fs = KINDS.get(kind, (1.0, 1.0))
    a, s, share = FIRM["mua"] * spread_of(spread, n, rng), FIRM["musp"] * spread_of(spread, n, rng), rng.uniform(*SURFACE, n)
    w = lambda: spread_of(within, n, rng)
    two = place(fruit, a * fa * w(), s * fs * w(), share * w(), scatter, rng)
    return two - place(fruit, a * w(), s * w(), share * w(), scatter, rng)


def far_over_near(x):
    """Q = log(mean light 95 to 150 px from the beam / mean light 20 to 36 px): one number per place. Up: the light spreads
    further (less scattering). Down: it is swallowed on the way (more absorption)"""
    area = RINGS[1:] ** 2 - RINGS[:-1] ** 2
    mean = lambda lo, hi: (lambda k: np.log((np.exp(x[:, k]) * area[k]).sum(1) / area[k].sum()))(np.flatnonzero((RINGS[:-1] >= lo) & (RINGS[1:] <= hi)))
    return mean(95, 150) - mean(20, 36)


def session(fruit, kind, fruits, within, sessions, scatter, rng):
    """before and after on the same fruits: one place changes, another is left alone. Score of a fruit: change of Q at the one
    minus change of Q at the other. Every photo session puts the fruit back a little differently (`within`)"""
    n = fruits * sessions
    a, s = FIRM["mua"] * spread_of(0.2, n, rng), FIRM["musp"] * spread_of(0.2, n, rng)
    fa, fs = KINDS.get(kind, (1.0, 1.0))
    w = lambda: spread_of(within, n, rng)
    score = np.zeros(n)
    for ka, ks, sign in ((fa, fs, 1), (1.0, 1.0, -1)):
        share, pa, ps = rng.uniform(*SURFACE, n), w(), w()
        for changed, sg in ((True, sign), (False, -sign)):
            q = place(fruit, a * pa * w() * (ka if changed else 1), s * ps * w() * (ks if changed else 1), share * w(), scatter, rng)
            score += sg * far_over_near(q)
    d = score.reshape(sessions, fruits)
    return d.mean(), d.std(1, ddof=1).mean(), float((ttest_1samp(d, 0, axis=1).pvalue < 0.05).mean())


def accuracy(sample, kind, fruits, repeats):
    """sample(kind, n) -> features. A discriminant learns from `fruits` fruits, half of them of the kind; tested on 2,000"""
    A, B, acc = sample("firm", 1000), sample(kind, 1000), []
    for _ in range(repeats):
        w, t = discriminant(sample("firm", fruits // 2), sample(kind, fruits // 2))
        acc.append(0.5 * ((A @ w < t).mean() + (B @ w > t).mean()))
    return [float(np.mean(acc)), float(np.percentile(acc, 10)), float(np.percentile(acc, 90))]


def discriminant(a, b, shrink=0.1):
    """a linear discriminant with the covariance pulled a little towards a multiple of the unit matrix"""
    ma, mb = a.mean(0), b.mean(0)
    c = (np.cov(a.T) * (len(a) - 1) + np.cov(b.T) * (len(b) - 1)) / (len(a) + len(b) - 2)
    c = (1 - shrink) * c + shrink * np.trace(c) / len(c) * np.eye(len(c))
    w = np.linalg.solve(c, mb - ma)
    return w, 0.5 * w @ (ma + mb)


def main(a):
    rng = np.random.default_rng(14)
    with open(os.path.join(a.out, "..", "e13", "profiles.json"), encoding="utf-8") as fh:
        P = json.load(fh)["spots"]
    get = lambda obj, ch: [q for q in P if q["object"] == obj and q["laser"] == ch]
    core = np.mean([np.array(q["light"]) / np.sum(q["light"]) for ch in (1, 2) for q in get("bare stainless steel 01", ch) if q["group"] == 1], 0)
    r = np.arange(250) + 0.5
    total = np.mean([(2 * np.pi * r * np.array(q["light"])[:250]).sum() for ch in (1, 2) for q in get("white plastic 02", ch)])
    fruit = Fruit(core, total / WHITE_REFLECTS)
    # scatter between two places on one piece: the four glowing pieces, two red lasers
    scatter = []
    for obj in ("white plastic 01", "white plastic 02", "pink foam block 01", "white foam piece 01"):
        for ch in (1, 2):
            q = get(obj, ch)
            d = np.log(np.maximum(ring_mean(np.array(q[0]["light"])[:250]), 1e-5)) - np.log(np.maximum(ring_mean(np.array(q[1]["light"])[:250]), 1e-5))
            scatter.append(d)
    scatter = np.array(scatter)
    print("light sent in: %.0f; scatter between two places on one piece (rms of one place), rings 1, 6, 12, 18: %s" % (
        fruit.power, " ".join("%.0f%%" % (100 * v) for v in (np.sqrt((scatter ** 2).mean(0) / 2))[[0, 5, 11, 17]])))

    # check: the light of the rings plus the centre is the light sent back (the grid ends at 13.6 mm from the beam)
    m, back = fruit.m, tissue.total_reflectance_closed_form(FIRM["mua"], FIRM["musp"], INDEX)
    whole = 0.15 * m.core.sum() + 0.85 * back * (m.radial(m.core) * 0 + m.glow(FIRM["mua"], FIRM["musp"])) @ m.count
    print("check, firm flesh: light sent back %.3f of the beam, by adding up the picture %.3f" % (0.15 + 0.85 * back, whole))
    curves = {}
    one = np.ones(1)
    for kind in ("firm",) + tuple(KINDS):
        fa, fs = KINDS.get(kind, (1.0, 1.0))
        mean = fruit(FIRM["mua"] * fa * one, FIRM["musp"] * fs * one, 0.15 * one)[0]
        cut = seen(mean)
        wide = np.pi * (RINGS[1:] ** 2 - RINGS[:-1] ** 2)
        fine = np.interp(np.arange(250) + 0.5, 0.5 * (RINGS[1:] + RINGS[:-1]), np.log(mean))
        kept = seen(np.exp(fine)) / np.exp(fine)
        reach = float((np.argmax(kept < 0.9) if (kept < 0.9).any() else 250) / theory.PX_PER_MM)
        mueff = np.sqrt(3 * FIRM["mua"] * fa * (FIRM["mua"] * fa + FIRM["musp"] * fs))
        curves[kind] = {"light": mean.tolist(), "seen": cut.tolist(), "decay_length_mm": float(1 / mueff), "reflectance": float(tissue.total_reflectance_closed_form(FIRM["mua"] * fa, FIRM["musp"] * fs, INDEX)),
                        "reach_mm": reach, "share_beyond_40px": float((mean * wide)[RINGS[:-1] >= 42].sum() / ((mean * wide).sum()))}
        print("%-17s decay length %.1f mm, light sent back by the flesh %.2f, ring light at 2, 4, 8 mm: %s; seen in full out to %.1f mm" % (
            kind, 1 / mueff, curves[kind]["reflectance"], " ".join("%.3f" % mean[np.searchsorted(RINGS, v * theory.PX_PER_MM) - 1] for v in (2, 4, 8)), reach))

    res = {}
    for feature in ("shape and amount", "shape only"):
        f = (lambda x: x) if feature == "shape and amount" else (lambda x: x - x.mean(1, keepdims=True))
        for kind in KINDS:
            for spread in SPREADS:
                sample = lambda k, n: f(draw(fruit, k, spread, n, scatter, rng))
                res["%s | %s | %.0f%%" % (feature, kind, 100 * spread)] = accuracy(sample, kind, 40, a.repeats)
    for feature in ("shape and amount", "shape only"):
        print("accuracy against firm flesh, %s (mean of %d training sets of 40 fruits; 10 to 90%%)" % (feature, a.repeats))
        for kind in KINDS:
            print("   %-17s %s" % (kind, "   ".join("spread %.0f%%: %.0f%% (%.0f to %.0f)" % ((100 * s,) + tuple(100 * v for v in res["%s | %s | %.0f%%" % (feature, kind, 100 * s)])) for s in SPREADS)))
    # added after the rule of (av) was judged, to plan the session (shape and amount; own random numbers)
    rng = np.random.default_rng(15)
    firm = np.log(np.array(curves["firm"]["light"]))
    typical = np.exp(np.percentile(draw(fruit, "firm", 0.2, 4000, scatter, rng) - firm, [10, 90], 0))
    plan = {}
    for kind in KINDS:
        plan["no threshold | %s | 20%%" % kind] = accuracy(lambda k, n: draw(fruit, k, 0.2, n, scatter, rng, False), kind, 40, a.repeats)
        for n_fruit in (10, 20, 40, 80, 160):
            plan["%d fruits | %s | 20%%" % (n_fruit, kind)] = accuracy(lambda k, n: draw(fruit, k, 0.2, n, scatter, rng), kind, n_fruit, a.repeats)
        for within in (0.05, 0.1):
            for spread in SPREADS:
                plan["same fruit, places differ by %.0f%% | %s | %.0f%%" % (100 * within, kind, 100 * spread)] = accuracy(
                    lambda k, n: draw_pair(fruit, k, spread, within, n, scatter, rng), kind, 40, a.repeats)
        pick = lambda text: "%.0f%%" % (100 * plan[text][0])
        print("%-17s no threshold %s | 10, 20, 40, 80, 160 fruits: %s | against a sound place on the same fruit, places 5%% apart, fruits 10, 20, 30%%: %s; places 10%% apart: %s" % (
            kind, pick("no threshold | %s | 20%%" % kind), " ".join(pick("%d fruits | %s | 20%%" % (n, kind)) for n in (10, 20, 40, 80, 160)),
            " ".join(pick("same fruit, places differ by 5%% | %s | %.0f%%" % (kind, 100 * s)) for s in SPREADS),
            " ".join(pick("same fruit, places differ by 10%% | %s | %.0f%%" % (kind, 100 * s)) for s in SPREADS)))
    # the session of docs/FRUIT_SESSION.md: how often does it find the change (two-sided t test, 5%)?
    rng, found = np.random.default_rng(16), {}
    for kind in ("firm",) + tuple(KINDS):
        for within in (0.05, 0.1):
            for n_fruit in (5, 10, 20):
                m, sd, share = session(fruit, kind, n_fruit, within, 400, scatter, rng)
                found["%s | put back within %.0f%% | %d fruits" % (kind, 100 * within, n_fruit)] = [float(m), float(sd), share]
        print("before and after, %-17s change of Q %+.2f; found in %s of sessions with 5, 10, 20 fruits (put back within 5%% and 10%%)" % (
            kind, found["%s | put back within 5%% | 20 fruits" % kind][0],
            " and ".join(" ".join("%.0f%%" % (100 * found["%s | put back within %d%% | %d fruits" % (kind, w, n)][2]) for n in (5, 10, 20)) for w in (5, 10))))
    cp.write(a.out, "fruit_camera.json", {"session_found": found, "firm_10_to_90_at_20pct": typical.tolist(), "plan": plan, "firm": FIRM, "kinds": KINDS, "surface_share": SURFACE, "ring_edges_px": RINGS.tolist(), "power": fruit.power,
                                          "scatter_one_place": np.sqrt((scatter ** 2).mean(0) / 2).tolist(), "curves": curves, "accuracy": res})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="../../results/e14")
    p.add_argument("--repeats", type=int, default=60)
    main(p.parse_args())
