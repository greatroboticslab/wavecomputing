"""E11: a laser spot on plant tissue, from diffusion theory. Plan: lab notebook entry (al).

    python -P tissue.py check
    python -P tissue.py table --out ../../results/e11

Dr. Zhang's crop direction (9 to 12 December) asks for simulated laser scattering on healthy and diseased plant
tissue. The forward model here is the standard one for a narrow beam on a cloudy medium (Farrell, Patterson and
Wilson, Med. Phys. 19, 879, 1992): the light that comes back out at a distance rho from the beam is that of a pair
of point sources, one inside the tissue and its mirror image above the surface. A thin sheet such as a leaf adds
mirror images at its far side (Contini, Martelli and Zaccanti, Appl. Opt. 36, 4587, 1997).

    mu_a   absorption coefficient (1/mm)           mu_s'  reduced scattering coefficient (1/mm)
    a'   = mu_s' / (mu_a + mu_s')                  mu_eff = sqrt(3 mu_a (mu_a + mu_s')), the decay rate of the glow
    z0   = 1 / (mu_a + mu_s')                      z_b    = 2 A / (3 (mu_a + mu_s')), A from the refractive index

check   the code against the closed form of the total reflectance, and the sheet against the thick limit.
table   decay lengths and glow widths for the tissues listed in TISSUES, at the scanner's scale and at a close-up's.
"""
import argparse
import json
import os

import numpy as np

# Optical properties at about 635 nm. "source" says where the number comes from; "assumed" means my own choice of a
# plausible value, to be replaced by a measurement. Fruit flesh: time-resolved reflectance of apples and pears gives
# mu_s' of about 1.5 to 1.8 per mm and mu_a of a few hundredths per mm near 670 nm (Cubeddu et al., Appl. Opt. 40,
# 538, 2001, and later work of that group). Leaves: a green leaf about 0.2 mm thick reflects roughly 5 to 10% of red
# light and lets a few percent through (the standard picture of leaf optics since Gates et al., Appl. Opt. 4, 11,
# 1965; the 6% used here was not read off a table for this work). The absorption below is what diffusion theory
# needs to give that reflectance for the assumed scattering.
TISSUES = {
    "fruit flesh, firm":            dict(mua=0.02, musp=1.6, n=1.36, thickness=None, source="measured range (apple, pear)"),
    "fruit flesh, soft (watery)":   dict(mua=0.02, musp=0.8, n=1.36, thickness=None, source="assumed: scattering halved"),
    "fruit flesh, browned":         dict(mua=0.20, musp=1.6, n=1.36, thickness=None, source="assumed: absorption ten-fold"),
    "leaf, green":                  dict(mua=19.0, musp=15.0, n=1.42, thickness=0.2, source="reflectance 6%, scattering assumed"),
    "leaf, yellowed (chlorotic)":   dict(mua=1.2, musp=15.0, n=1.42, thickness=0.2, source="assumed: reflectance about 35%"),
    "leaf, water-soaked":           dict(mua=19.0, musp=5.0, n=1.36, thickness=0.2, source="assumed: air spaces filled, scattering a third"),
    "leaf, dead and brown":         dict(mua=6.0, musp=25.0, n=1.42, thickness=0.15, source="assumed"),
}


def a_factor(n):
    """the internal-reflection factor A of a tissue of refractive index n against air (Groenhuis' fit)"""
    rd = -1.440 / n ** 2 + 0.710 / n + 0.668 + 0.0636 * n
    return (1 + rd) / (1 - rd)


def reflectance(rho, mua, musp, n=1.4, thickness=None, terms=30):
    """light coming back out per unit area (1/mm^2) at distance rho (mm) from a pencil beam of unit power.
    thickness=None: a medium that is thick compared with the glow. Otherwise a sheet of that thickness (mm)."""
    rho = np.asarray(rho, float)
    mut = mua + musp
    ap, mueff, z0 = musp / mut, np.sqrt(3 * mua * mut), 1.0 / mut
    zb = 2 * a_factor(n) / (3 * mut)

    def F(z):
        r = np.sqrt(rho ** 2 + z ** 2)
        return z * (mueff + 1.0 / r) * np.exp(-mueff * r) / r ** 2

    if thickness is None:
        return ap / (4 * np.pi) * (F(z0) + F(z0 + 2 * zb))
    out = np.zeros_like(rho)
    for m in range(-terms, terms + 1):
        base = 2 * m * (thickness + 2 * zb)
        out = out + F(base + z0) - F(base - 2 * zb - z0)
    return ap / (4 * np.pi) * out


def total_reflectance_closed_form(mua, musp, n=1.4):
    """Farrell's closed form for the thick medium: the share of the beam that comes back out as diffuse light"""
    ap, A = musp / (mua + musp), a_factor(n)
    s = np.sqrt(3 * (1 - ap))
    return ap / 2 * (1 + np.exp(-4 / 3 * A * s)) * np.exp(-s)


def total_reflectance(mua, musp, n=1.4, thickness=None):
    """the same number by adding up reflectance(rho) over the surface"""
    z0 = 1.0 / (mua + musp)
    rho = np.geomspace(1e-4 * z0, 400 * z0 + 60 / np.sqrt(3 * mua * (mua + musp)), 200000)
    y = reflectance(rho, mua, musp, n, thickness) * 2 * np.pi * rho
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(rho)))


def spot(mua, musp, n=1.4, thickness=None, beam_radius=1.0, mm_per_px=0.3, size=26, surface=0.10, fine=8):
    """the laser spot as the camera's pixels see it, before any camera effect: a Gaussian beam of 1/e^2 radius
    beam_radius (mm) on the tissue; `surface` is the share of the beam's power that the surface itself sends to the
    camera (it has the beam's shape), the rest enters and comes back as the glow. Sum of the image = share of the
    beam's power that reaches the camera's field. Returns (image, image of the glow alone)."""
    from scipy.signal import fftconvolve
    d = mm_per_px / fine
    m = size * fine
    # the glow is followed well beyond the field, so that light arriving from outside it is not lost
    pad = int(np.ceil(min(6.0 / np.sqrt(3 * mua * (mua + musp)), 0.5 * size * mm_per_px) / d))
    ax = (np.arange(m + 2 * pad) - 0.5 * (m + 2 * pad - 1)) * d
    xx, yy = np.meshgrid(ax, ax)
    rr = np.hypot(xx, yy)
    beam = np.exp(-2 * rr ** 2 / beam_radius ** 2)
    beam /= beam.sum()
    ker = reflectance(np.maximum(rr, 0.5 * d), mua, musp, n, thickness) * d * d
    # the peak of the kernel is narrower than a fine cell for strongly absorbing tissue: the innermost cells take
    # what is missing to the full diffuse reflectance, so that no light is lost or made up
    total = total_reflectance(mua, musp, n, thickness)
    inner = rr <= 1.5 * d
    far = float(np.sum(reflectance(np.geomspace(rr.max(), rr.max() * 50, 4000), mua, musp, n, thickness) * 0))   # outside the grid: neglected
    ker[inner] += max(total - ker.sum() - far, 0.0) / inner.sum()
    glow = fftconvolve(beam, ker, mode="same")
    img = surface * beam + (1 - surface) * glow
    cut = lambda a: a[pad:pad + m, pad:pad + m].reshape(size, fine, size, fine).sum((1, 3))
    return cut(img), cut((1 - surface) * glow)


def glow_radius(mua, musp, n, thickness, beam_radius, level=0.01):
    """distance from the centre (mm) at which the spot of a narrow beam has fallen to `level` of its value at one
    beam radius; a number for how far the glow reaches"""
    # the field reaches 4 beam radii each way; a spot that has not fallen to `level` by then is reported as infinite
    img, _ = spot(mua, musp, n, thickness, beam_radius, mm_per_px=beam_radius / 12, size=96, surface=0.10, fine=2)
    c = img.shape[0] // 2
    prof = 0.5 * (img[c, c:] + img[c - 1, c:])
    x = (np.arange(len(prof)) + 0.5) * beam_radius / 12
    ref = np.interp(beam_radius, x, prof)
    below = np.nonzero((x > beam_radius) & (prof < level * ref))[0]
    return float(x[below[0]]) if len(below) else float("inf")


def check(args):
    worst = 0.0
    for mua, musp in ((0.01, 1.0), (0.02, 1.6), (0.1, 2.0), (1.0, 10.0), (5.0, 15.0), (19.0, 15.0)):
        a, b = total_reflectance(mua, musp, 1.4), total_reflectance_closed_form(mua, musp, 1.4)
        worst = max(worst, abs(a / b - 1))
        thick = total_reflectance(mua, musp, 1.4, thickness=200.0 / (mua + musp))
        print(f"mu_a {mua:5.2f} mu_s' {musp:5.1f}: summed {a:.4f}, closed form {b:.4f}, ratio {a / b:.4f}; sheet 200 transport lengths thick {thick:.4f}")
    print(f"largest deviation from the closed form: {100 * worst:.2f}%")
    img, glow = spot(0.02, 1.6, 1.36, None, 1.0, 0.3, 26)
    print(f"fruit flesh at the scanner's scale: {img.sum():.3f} of the beam's power inside the 26-pixel field, glow share {glow.sum() / img.sum():.2f}")
    img, glow = spot(19.0, 15.0, 1.42, 0.2, 1.0, 0.3, 26)
    print(f"green leaf at the scanner's scale: {img.sum():.3f} of the beam's power inside the field, glow share {glow.sum() / img.sum():.2f}")


def table(args):
    res = {}
    for name, t in TISSUES.items():
        mua, musp, n, th = t["mua"], t["musp"], t["n"], t["thickness"]
        mueff = float(np.sqrt(3 * mua * (mua + musp)))
        r = {"mu_a": mua, "mu_s_reduced": musp, "n": n, "thickness_mm": th, "source": t["source"],
             "decay_length_mm": 1.0 / mueff, "diffuse_reflectance": total_reflectance(mua, musp, n, th),
             "diffuse_reflectance_if_thick": total_reflectance_closed_form(mua, musp, n),
             # how far the spot reaches beyond the beam: a 1 mm beam (the scanner's) and a 0.15 mm beam (a close-up)
             "radius_at_1_percent_mm": {"beam 1 mm": glow_radius(mua, musp, n, th, 1.0), "beam 0.15 mm": glow_radius(mua, musp, n, th, 0.15)}}
        res[name] = r
        print(f"{name:30s} decay length {1 / mueff:7.3f} mm, comes back {r['diffuse_reflectance']:.3f} of the light, spot falls to 1% at "
              f"{r['radius_at_1_percent_mm']['beam 1 mm']:.2f} mm (1 mm beam) and {r['radius_at_1_percent_mm']['beam 0.15 mm']:.2f} mm (0.15 mm beam)")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "tissues.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "table"])
    p.add_argument("--out", default=".")
    a_ = p.parse_args()
    {"check": check, "table": table}[a_.step](a_)
