"""Where analyze_pilot.py puts the spot centre when the core is clipped: the committed version before lab notebook (x)
against the current one, on the same simulated frames, whose centre is known.

    git show fb6c81c:experiments/e05_synthetic_pilot/analyze_pilot.py > old_analyze_pilot.py
    python -P check_centre.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --old old_analyze_pilot.py \
        --out ../../results/e05/centre_check.json

Three objects each of metal, strong, medium and weak, under the standard setting and every setting with a clipped core.
Errors are in beam radii.
"""
import argparse
import importlib.util
import json
import os
import sys
import zlib

import numpy as np
import scipy.fft as sfft

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "e04_wave_sim"))
import analyze_pilot as ap  # noqa: E402
import make_synthetic as ms  # noqa: E402
import synth as sy  # noqa: E402
import theory as th  # noqa: E402
from transport_mc import load_kernel  # noqa: E402


def main(args):
    spec = importlib.util.spec_from_file_location("ap_old", args.old)
    ap_old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ap_old)
    kern = sy.Kernel(load_kernel(args.kernel))
    rig = sy.Rig()
    dk, wts = th.multimode_spectrum(rig.lam)
    conds = {"standard": ms.CONDITIONS["standard"], "one exposure, 40x over": ms.CONDITIONS["one exposure, 40x over"],
             "Kinect-like": ms.CONDITIONS["Kinect-like"], **{k: v for k, v in ms.EXTRA.items() if "corrected" not in k}}
    grains = sorted({c["grain"] for c in conds.values()})
    pup = {g: ms.pupil(rig, g) for g in grains}
    alljobs = [("scene", i, s) for i, s in enumerate(ms.scenes())] + [("metal", i, None) for i in range(4)]
    rows = []
    for kind, si, s in [alljobs[int(k)] for k in args.jobs.split(",")]:
        rng_scene = np.random.default_rng(1000 + si + (0 if kind == "scene" else 500))
        if kind == "scene":
            group, ell, mua = s
            sc = sy.Scene(kern, rig, sy.Material("v", ell, mua, 0.0), rng_scene)
            Ib = np.abs(rig.beam()) ** 2
            todo = [(c, r) for c, (g, r) in ms.CLASSES.items() if g == group][:1]
        else:
            sc = sy.Scene(kern, rig, sy.Material("metal"), rng_scene)
            todo = [("metal", (1.0, 1.0))]
        phases = np.outer(dk, rig.n * sc.s)
        for cls, frange in todo:
            for j in range(args.per):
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
                T = ms.texture(rig, looks["print_contrast"], looks["print_grain_mm"], rng)
                E = sc.fields(phases, rng)
                FE = sfft.fft2(E, axes=(-2, -1), workers=sy.WORKERS)
                mean = (sc.W[:, 0] + sc.W[:, 1]).sum(0)
                peak = float(ms.binned(mean, 2).max())
                imgs = {}
                for g in grains:
                    U = sfft.ifft2(FE * pup[g], axes=(-2, -1), workers=sy.WORKERS)
                    imgs[g] = np.tensordot(wts, (np.abs(U) ** 2).sum(1), 1) / peak
                for cname, cond in conds.items():
                    w_px = rig.w / (rig.dx * cond["bin"])
                    mb = ms.binned(rig.blur(mean).real, cond["bin"])          # the noise-free spot: its centroid is the truth
                    yy, xx = np.indices(mb.shape)
                    cx0, cy0 = float((mb * xx).sum() / mb.sum()), float((mb * yy).sum() / mb.sum())
                    on, off, lit = ms.record(imgs[cond["grain"]], T, looks, cond, rng)
                    a_new = ap.analyze(on, off, lit, sorted(on), w_px=w_px)
                    a_old = ap_old.analyze(on, off, lit, sorted(on), w_px=w_px)
                    e0 = sorted(on)[0]
                    rows.append({"object": oid, "class": cls, "setting": cname, "print": looks["print_contrast"],
                                 "bright": looks["bright"],
                                 "clipped_radius_w": float(np.sqrt((np.asarray(on[e0][0]) >= ap.CLIP).sum() / np.pi) / w_px),
                                 "old_error_w": float(np.hypot(a_old["cx"] - cx0, a_old["cy"] - cy0) / w_px),
                                 "new_error_w": float(np.hypot(a_new["cx"] - cx0, a_new["cy"] - cy0) / w_px),
                                 "old_rings_with_k2": int(np.isfinite(a_old["k2"]).sum()),
                                 "new_rings_with_k2": int(np.isfinite(a_new["k2"]).sum())})
                print(oid, "done", flush=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rows, fh, indent=1)
    print(f"\n{'setting':38s} {'class':8s} clipped radius   old centre error   new centre error (beam radii)")
    for cname in conds:
        for cls in dict.fromkeys(r["class"] for r in rows):
            rr = [r for r in rows if r["setting"] == cname and r["class"] == cls]
            fm = lambda k: " ".join(f"{r[k]:.2f}" for r in rr)
            print(f"{cname:38s} {cls:8s} {fm('clipped_radius_w'):16s} {fm('old_error_w'):18s} {fm('new_error_w')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kernel", required=True)
    p.add_argument("--old", required=True, help="the earlier analyze_pilot.py, saved under another name")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", default="12,0,4,8", help="job numbers: 0-11 scenes, 12-15 metal")
    p.add_argument("--per", type=int, default=3, help="objects per job")
    main(p.parse_args())
