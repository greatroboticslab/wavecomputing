"""E05: synthetic pilot captures from the wave simulator, and their features under several camera settings.

    python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 0/2
    python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 1/2

Objects. Six made-up material classes: bare metal (surface light only) and volume scatterers of three strengths, two of
them also in a glossy version (30 to 50% surface light instead of 0 to 15%). Inside a class the transport length and
the absorption take four combinations ("scenes"); a test object's combination is never in training. Every object also
gets its own looks, drawn independently of the class: brightness, stray light, and a surface print (contrast and
grain size). The looks are what the readout has to ignore.

Camera. The speckle field of each object is synthesized once (E04's synth.py: path statistics -> Gaussian field ->
lens pupil -> intensity). It is then recorded under several camera settings (CONDITIONS): the pilot's standard (spot
radius 20 pixels, grain 3 pixels, three exposures 8 times apart, two frames, lossless 8-bit with a tone curve), and
versions with less zoom, one exposure, one frame, JPEG, a single-frequency laser, and a Kinect-like setting. Every
setting is analysed by analyze_pilot.py, the code meant for the real pilot.

A few objects are also written to disk in the pilot's folder layout (--write-pilot), to run analyze_pilot.py on files.
"""
import argparse
import io
import json
import os
import sys
import time
import zlib

import numpy as np
import scipy.fft as sfft

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "e04_wave_sim"))
import analyze_pilot as ap  # noqa: E402
import synth as sy  # noqa: E402
import theory as th  # noqa: E402
from transport_mc import load_kernel  # noqa: E402

GROUPS = {"strong": [(0.05, 0.05), (0.05, 0.20), (0.08, 0.05), (0.08, 0.20)],       # transport length mm, absorption /mm
          "medium": [(0.20, 0.03), (0.20, 0.10), (0.30, 0.03), (0.30, 0.10)],
          "weak": [(0.80, 0.01), (0.80, 0.04), (1.20, 0.01), (1.20, 0.04)]}
CLASSES = {"metal": (None, (1.0, 1.0)), "strong": ("strong", (0.0, 0.15)), "strong glossy": ("strong", (0.30, 0.50)),
           "medium": ("medium", (0.0, 0.15)), "medium glossy": ("medium", (0.30, 0.50)), "weak": ("weak", (0.0, 0.15))}
PER_SCENE = 10                                   # objects per class and scene (metal: 4 pseudo-scenes of 10)
STD = dict(bin=2, grain=0.15, frames=2, exposures=(1, 8, 64), jpeg=None, laser="multi", over=1.0)
CONDITIONS = {
    "standard": STD,
    "single-frequency laser": dict(STD, laser="single"),
    "spot radius 10 px": dict(STD, bin=4, grain=0.30),
    "spot radius 5 px": dict(STD, bin=8, grain=0.60),
    "spot radius 2.5 px": dict(STD, bin=16, grain=1.20),
    "one exposure, not clipped": dict(STD, exposures=(1,)),
    "one exposure, 40x over": dict(STD, exposures=(1,), over=40.0),
    "one frame": dict(STD, frames=1),
    "JPEG quality 90": dict(STD, jpeg=90),
    "Kinect-like": dict(bin=16, grain=0.40, frames=1, exposures=(1,), jpeg=90, laser="multi", over=40.0),
}
# post hoc (lab notebook (x)): the Kinect-like setting at the spot sizes the scanner's frames really have, and the
# grain size on its own
EXTRA = {
    "Kinect-like, radius 5 px": dict(bin=8, grain=0.20, frames=1, exposures=(1,), jpeg=90, laser="multi", over=40.0),
    "Kinect-like, radius 10 px": dict(bin=4, grain=0.10, frames=1, exposures=(1,), jpeg=90, laser="multi", over=40.0),
    "Kinect-like 400x over, radius 5 px": dict(bin=8, grain=0.20, frames=1, exposures=(1,), jpeg=90, laser="multi", over=400.0),
    "Kinect-like 400x over, radius 10 px": dict(bin=4, grain=0.10, frames=1, exposures=(1,), jpeg=90, laser="multi", over=400.0),
    "radius 5 px, grain 1 px": dict(STD, bin=8, grain=0.20),
    "radius 10 px, grain 1 px": dict(STD, bin=4, grain=0.10),
    # added after the centre finder of analyze_pilot.py was corrected (lab notebook (x)): the two planned settings the
    # error affected, and the pilot's setting with one exposure clipped as far out as the scanner's frames are
    "one exposure, 40x over (corrected centre)": dict(STD, exposures=(1,), over=40.0),
    "Kinect-like (corrected centre)": dict(bin=16, grain=0.40, frames=1, exposures=(1,), jpeg=90, laser="multi", over=40.0),
    "one exposure, 400x over": dict(STD, exposures=(1,), over=400.0),
}
# post hoc to E06 (lab notebook (aa)): the scanner's frames as E06 measured them. The beam radius is about 3 pixels
# (red laser 1, green) and at most 5 (red laser 2), half of what (x) assumed, and the room light is on: with the
# lasers off the level at the spot is 0.05 to 0.85 of the level at which a pixel clips. "room" adds that light to the
# laser frame and to the lasers-off frame; lit=False leaves the lit frame out, as on the scanner.
_SCAN = dict(frames=1, exposures=(1,), jpeg=90, laser="multi", over=400.0, lit=False)
MEASURED = {
    "as measured, radius 3.3 px, room light": dict(_SCAN, bin=12, grain=0.30, room=True),
    "as measured, radius 5 px, room light": dict(_SCAN, bin=8, grain=0.20, room=True),
    "as measured, radius 2.5 px, room light": dict(_SCAN, bin=16, grain=0.40, room=True),
    "as measured, radius 3.3 px, dark room": dict(_SCAN, bin=12, grain=0.30),
    "as measured, radius 5 px, dark room": dict(_SCAN, bin=8, grain=0.20),
    "as measured, radius 2.5 px, dark room": dict(_SCAN, bin=16, grain=0.40),
}
S0, FULL_WELL, READ, GAMMA = 0.10, 10000.0, 3.0, 2.2
CLIP_LIN = (ap.CLIP / 255.0) ** GAMMA            # the level at which a pixel counts as clipped, as a share of full well


def scenes():
    out = []
    for g, combos in GROUPS.items():
        for ell, mua in combos:
            out.append((g, ell, mua))
    return out


def pupil(rig, grain):
    f = sfft.fftfreq(rig.N, rig.dx)
    FX, FY = np.meshgrid(f, f)
    p = (np.hypot(FX, FY) <= 1.22 / grain).astype(np.float32)
    return p / np.sqrt(p.mean())


def binned(a, b):
    n = a.shape[0] // b
    return a[:n * b, :n * b].reshape(n, b, n, b).mean((1, 3))


def texture(rig, contrast, scale_mm, rng):
    """surface print: a log-normal map with mean 1, given contrast (std of the log) and grain size"""
    if contrast <= 0:
        return np.ones((rig.N, rig.N))
    f = sfft.fftfreq(rig.N, rig.dx)
    FX, FY = np.meshgrid(f, f)
    g = sfft.ifft2(sfft.fft2(rng.standard_normal((rig.N, rig.N))) * np.exp(-2 * (np.pi * scale_mm) ** 2 * (FX ** 2 + FY ** 2))).real
    g /= g.std()
    return np.exp(contrast * g - 0.5 * contrast ** 2)


def shot(lin, rng):
    """mean signal (share of full well) -> 8-bit value through shot noise, read noise and the tone curve"""
    e = rng.poisson(np.clip(lin, 0, None) * FULL_WELL) + rng.normal(0, READ, lin.shape)
    return np.clip(np.round(255 * np.clip(e / FULL_WELL, 0, 1) ** (1 / GAMMA)), 0, 255).astype(np.uint8)


def jpeg(frame, other, q):
    from PIL import Image
    rgb = np.stack([frame, other, other], -1)
    pad = [(0, (-s) % 16) for s in frame.shape] + [(0, 0)]
    rgb = np.pad(rgb, pad, mode="edge")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=q, subsampling=2)
    out = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))[..., 0]
    return out[:frame.shape[0], :frame.shape[1]]


def record(I, T, looks, cond, rng):
    """the frames of one laser under one camera setting: on, off (dark), lit, keyed by log2 of the exposure"""
    b = cond["bin"]
    Ip, Tp = binned(I, b), binned(T, b)
    on, off, lit = {}, {}, {}
    room = looks["room"] * CLIP_LIN if cond.get("room") else None     # room light: the same in both frames, printed too
    for g in cond["exposures"]:
        e = float(np.log2(g))
        s = S0 * g * cond["over"]
        if room is None:
            on[e] = [shot(Tp * (looks["bright"] * Ip + looks["stray"]) * s, rng) for _ in range(cond["frames"])]
            off[e] = [shot(Tp * looks["stray"] * s, rng) for _ in range(cond["frames"])]
        else:
            on[e] = [shot(Tp * ((looks["bright"] * Ip + looks["stray"]) * s + room), rng) for _ in range(cond["frames"])]
            off[e] = [shot(Tp * (looks["stray"] * s + room), rng) for _ in range(cond["frames"])]
        lit[e] = [shot(Tp * looks["lit"] * s, rng) for _ in range(cond["frames"])]
        if cond["jpeg"]:
            ref = off[e][0]
            on[e] = [jpeg(f, ref, cond["jpeg"]) for f in on[e]]
            off[e] = [jpeg(f, f, cond["jpeg"]) for f in off[e]]
            lit[e] = [jpeg(f, f, cond["jpeg"]) for f in lit[e]]
    return on, off, lit


def write_capture(folder, on, off, lit, meta):
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    for who, d in (("ch1", on), ("off", off), ("lit", lit)):
        for e, frames in d.items():
            for i, f in enumerate(frames, 1):
                amb = off[e][0] if who == "ch1" else f
                Image.fromarray(np.stack([f, amb, amb], -1)).save(os.path.join(folder, f"{who}_e{e:+.0f}_f{i}.png"))
    with open(os.path.join(folder, "capture.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)


def main(args):
    part, n_part = (int(v) for v in args.part.split("/"))
    kern = sy.Kernel(load_kernel(args.kernel))
    rig = sy.Rig()
    dk, wts = th.multimode_spectrum(rig.lam)
    m0 = int(np.argmax(wts))
    conds = {"planned": CONDITIONS, "extra": EXTRA, "measured": MEASURED}[args.conditions]
    first = next(iter(conds))
    grains = sorted({c["grain"] for c in conds.values()})
    pup = {g: pupil(rig, g) for g in grains}
    edges_mm = ap.EDGES_W * rig.w
    os.makedirs(args.out, exist_ok=True)
    jobs = [("scene", i, s) for i, s in enumerate(scenes())] + [("metal", i, None) for i in range(4)]
    jobs = [j for k, j in enumerate(jobs) if k % n_part == part]
    if args.jobs:
        want = {int(v) for v in args.jobs.split(",")}
        jobs = [j for k, j in enumerate([("scene", i, s) for i, s in enumerate(scenes())] + [("metal", i, None) for i in range(4)])
                if k in want]
    rows, feats = [], {c: {"k2": [], "profile": []} for c in conds}
    truth = {"k2": [], "profile": []}
    t0 = time.time()
    for kind, si, s in jobs:
        rng_scene = np.random.default_rng(1000 + si + (0 if kind == "scene" else 500))
        if kind == "scene":
            group, ell, mua = s
            sc = sy.Scene(kern, rig, sy.Material("v", ell, mua, 0.0), rng_scene)
            Ib = np.abs(rig.beam()) ** 2
            todo = [(c, r) for c, (g, r) in CLASSES.items() if g == group]
        else:
            group, ell, mua = "metal", None, None
            sc = sy.Scene(kern, rig, sy.Material("metal"), rng_scene)
            todo = [("metal", (1.0, 1.0))]
        phases = np.outer(dk, rig.n * sc.s)
        for cls, frange in todo:
            for j in range(args.per_scene):
                oid = f"{cls}|{kind}{si}|{j}"
                rng = np.random.default_rng(zlib.crc32(oid.encode()))
                f_surf = float(rng.uniform(*frange))
                if kind == "scene":
                    sc.W[0] = 0
                    sc.W[0, 0] = Ib * (f_surf / (1 - f_surf) * sc.p_vol)
                    if hasattr(sc, "_Wb"):
                        del sc._Wb
                looks = {"bright": float(rng.uniform(0.3, 1.0)), "stray": float(10 ** rng.uniform(-4, -3)),
                         "lit": float(rng.uniform(0.2, 0.5)), "print_contrast": float(rng.choice([0.0, rng.uniform(0.05, 0.3)])),
                         "print_grain_mm": float(10 ** rng.uniform(-1, 0))}
                # room light as a share of the clip level; its own generator, so the frames of the older settings stay
                looks["room"] = float(np.random.default_rng(zlib.crc32((oid + "|room").encode())).uniform(0.05, 0.85))
                T = texture(rig, looks["print_contrast"], looks["print_grain_mm"], rng)
                E = sc.fields(phases, rng)
                FE = sfft.fft2(E, axes=(-2, -1), workers=sy.WORKERS)
                mean = (sc.W[:, 0] + sc.W[:, 1]).sum(0)
                peak = float(binned(mean, 2).max())
                imgs = {}
                for g in grains:
                    U = sfft.ifft2(FE * pup[g], axes=(-2, -1), workers=sy.WORKERS)
                    P = (np.abs(U) ** 2).sum(1)                           # per laser line
                    imgs[(g, "multi")] = np.tensordot(wts, P, 1) / peak
                    imgs[(g, "single")] = P[m0] / peak
                for cname, cond in conds.items():
                    on, off, lit = record(imgs[(cond["grain"], cond["laser"])], T, looks, cond, rng)
                    if cond.get("lit") is False:
                        lit = {}
                    a = ap.analyze(on, off, lit, sorted(on), w_px=rig.w / (rig.dx * cond["bin"]))
                    feats[cname]["k2"].append(a["k2"])
                    feats[cname]["profile"].append(a["profile"])
                    if cname == first:
                        std_an = a
                        if args.write_pilot and j < args.write_pilot:
                            write_capture(os.path.join(args.out, "pilot", cls.replace(" ", "-"), f"{oid.replace('|', '_')}__pose1__synthetic"),
                                          on, off, lit, {"object": oid, "material": cls, "pose": 1, "synthetic": True, "looks": looks})
                # the truth for the standard setting: F1 and the mean brightness, ring by ring (first objects only: slow)
                if j < 2:
                    k2t = sy.ring_mean(sc.k2_theory(dk, wts), rig, edges_mm)
                    pt = sy.ring_mean(rig.blur(mean).real / peak, rig, edges_mm)
                else:
                    k2t, pt = np.full(len(edges_mm) - 1, np.nan), np.full(len(edges_mm) - 1, np.nan)
                truth["k2"].append(k2t)
                truth["profile"].append(pt)
                rows.append({"id": oid, "class": cls, "scene": f"{kind}{si}", "group": group, "ell": ell, "mua": mua,
                             "f_surf": f_surf, **looks, "gamma_est": std_an["gamma"], "texture_est": std_an["texture"],
                             "total_est": std_an["total"], "unresolved_est": std_an["unresolved"]})
            print(f"{kind}{si} {cls}: {len(rows)} objects, {time.time() - t0:.0f} s", flush=True)
    tag = {"planned": "", "extra": "extra_", "measured": "measured_"}[args.conditions]
    np.savez_compressed(os.path.join(args.out, f"features_{tag}part{part}.npz"),
                        rows=json.dumps(rows), edges_w=ap.EDGES_W, conditions=json.dumps(list(conds)),
                        truth_k2=np.array(truth["k2"]), truth_profile=np.array(truth["profile"]),
                        **{f"k2|{c}": np.array(v["k2"]) for c, v in feats.items()},
                        **{f"profile|{c}": np.array(v["profile"]) for c, v in feats.items()})
    print("saved part", part, len(rows), "objects")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--part", default="0/1")
    p.add_argument("--write-pilot", type=int, default=0, help="objects per class and scene to also write as files")
    p.add_argument("--per-scene", type=int, default=PER_SCENE)
    p.add_argument("--conditions", default="planned", choices=["planned", "extra", "measured"])
    p.add_argument("--jobs", default="", help="debug: comma list of job numbers (0-11 scenes, 12-15 metal)")
    main(p.parse_args())
