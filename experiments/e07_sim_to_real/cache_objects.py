"""E07: E05's 240 simulated objects as noise-free images, so that camera models can be swapped without resynthesizing.

    python -P cache_objects.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e07 --part 0/2
    python -P cache_objects.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e07 --part 1/2

The objects, their looks and their speckle fields are those of E05 (same seeds, same order of random draws up to the
field). For each object and each of three spot sizes (beam radius 3.3, 5 and 10 pixels, a speckle grain of one pixel)
the file holds the speckle image of the laser light before the camera, in units of the peak of the object's mean
brightness, and the object's surface print on the same grid. A camera (exposure, room light, lens glare, noise, 8
bits, JPEG) is applied afterwards by sim2real.py.
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import scipy.fft as sfft

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e05_synthetic_pilot"))
sys.path.insert(0, os.path.join(HERE, "..", "e04_wave_sim"))
import make_synthetic as ms  # noqa: E402
import synth as sy  # noqa: E402
import theory as th  # noqa: E402
from transport_mc import load_kernel  # noqa: E402

SIZES = {12: 0.30, 8: 0.20, 4: 0.10}             # binning factor -> speckle grain (mm): beam radius 40 / bin pixels, grain 1 px


def main(args):
    part, n_part = (int(v) for v in args.part.split("/"))
    kern = sy.Kernel(load_kernel(args.kernel))
    rig = sy.Rig()
    dk, wts = th.multimode_spectrum(rig.lam)
    pup = {g: ms.pupil(rig, g) for g in SIZES.values()}
    jobs = [("scene", i, s) for i, s in enumerate(ms.scenes())] + [("metal", i, None) for i in range(4)]
    jobs = [j for k, j in enumerate(jobs) if k % n_part == part]
    rows, I, T, M = [], {b: [] for b in SIZES}, {b: [] for b in SIZES}, {b: [] for b in SIZES}
    t0 = time.time()
    for kind, si, s in jobs:
        rng_scene = np.random.default_rng(1000 + si + (0 if kind == "scene" else 500))
        if kind == "scene":
            group, ell, mua = s
            sc = sy.Scene(kern, rig, sy.Material("v", ell, mua, 0.0), rng_scene)
            Ib = np.abs(rig.beam()) ** 2
            todo = [(c, r) for c, (g, r) in ms.CLASSES.items() if g == group]
        else:
            group, ell, mua = "metal", None, None
            sc = sy.Scene(kern, rig, sy.Material("metal"), rng_scene)
            todo = [("metal", (1.0, 1.0))]
        phases = np.outer(dk, rig.n * sc.s)
        for cls, frange in todo:
            for j in range(ms.PER_SCENE):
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
                looks["room"] = float(np.random.default_rng(zlib.crc32((oid + "|room").encode())).uniform(0.05, 0.85))
                Tx = ms.texture(rig, looks["print_contrast"], looks["print_grain_mm"], rng)
                E = sc.fields(phases, rng)
                FE = sfft.fft2(E, axes=(-2, -1), workers=sy.WORKERS)
                mean = (sc.W[:, 0] + sc.W[:, 1]).sum(0)
                peak = float(ms.binned(mean, 2).max())
                for b, g in SIZES.items():
                    U = sfft.ifft2(FE * pup[g], axes=(-2, -1), workers=sy.WORKERS)
                    img = np.tensordot(wts, (np.abs(U) ** 2).sum(1), 1) / peak
                    I[b].append(ms.binned(img, b).astype(np.float32))
                    T[b].append(ms.binned(Tx, b).astype(np.float32))
                    M[b].append(ms.binned(rig.blur(mean).real / peak, b).astype(np.float32))   # the speckle-free spot
                rows.append({"id": oid, "class": cls, "scene": f"{kind}{si}", "group": group, "ell": ell, "mua": mua,
                             "f_surf": f_surf, **looks})
            print(f"{kind}{si} {cls}: {len(rows)} objects, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, f"cache_part{part}.npz"), rows=json.dumps(rows),
                        **{f"I{b}": np.array(I[b]) for b in SIZES}, **{f"T{b}": np.array(T[b]) for b in SIZES},
                        **{f"M{b}": np.array(M[b]) for b in SIZES})
    print("saved part", part, len(rows), "objects")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kernel", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--part", default="0/1")
    main(p.parse_args())
