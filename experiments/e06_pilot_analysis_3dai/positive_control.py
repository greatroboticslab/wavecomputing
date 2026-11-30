"""E06, post hoc: can the real test find a signal at all on a set this small and lopsided (31 objects, classes of 16,
8, 3, 2 and 2)?

    python -P positive_control.py --features $LF --images $IM --e03 ../../data/e03 --e02 ../../data/e02/features_3dai.csv \
        --e05 ../../data/e05 --data ../../data/e06 --out ../../results/e06

1. The simulated twin scored by the code of the real test: draws of 31 simulated objects in the real set's shape, every
   object left out in turn (the twin of run_e06.py leaves a scene out; this uses the real test's own function).
2. Planted columns next to the real ring features of red laser 1: one column per material (1 for the material, 0
   otherwise) plus an offset per object and noise per scan. The readout should find them when the noise is small and
   lose them when it is large.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_e06 as e6  # noqa: E402
import posthoc_models as pm  # noqa: E402  (run_e06 put E03's folder on the path)
import run_e03  # noqa: E402
from common import PRIMARY  # noqa: E402


def main(args):
    pm.JOBS = 1
    res = {}
    rows, sim, _ = e6.load_sim(args.e05)
    ys, sc = np.array([r["class"] for r in rows]), np.array([r["scene"] for r in rows])
    rng = np.random.default_rng(1)
    res["twin_scored_by_the_real_test"] = {}
    for cond in e6.TWIN_OF.values():
        Xs = e6.e05.features(sim, cond, "PM")
        v = []
        for _ in range(args.draws):
            idx = e6.twin_draw(ys, sc, rng)
            v.append(pm.object_ba(Xs[idx], ys[idx], np.arange(len(idx)).astype(str), "ridge", sorted(set(ys[idx])))[0])
        res["twin_scored_by_the_real_test"][cond] = {"draws": args.draws, "median": float(np.median(v)), "min": float(min(v)),
                                                     "max": float(max(v)), "p05": float(np.percentile(v, 5))}
        print(f"{cond}: {args.draws} twin draws through the real test's code: median {np.median(v):.3f}, range {min(v):.3f} to {max(v):.3f}")
    b = argparse.Namespace(features=args.features, images=args.images, data=args.e03, e02=args.e02)
    scans, _, _, _, _ = run_e03.build(b)
    z = np.load(os.path.join(args.data, "rings_real.npz"))
    prim = (scans["material"].isin(PRIMARY) & scans["dir"].notna()).to_numpy()
    y, groups = scans["material"].to_numpy()[prim], scans["object"].to_numpy()[prim]
    classes = sorted(set(y))
    X = e6.e05.features({"k2|real": z["k2|ch1|own"], "profile|real": z["profile|ch1|own"]}, "real", "PM")[prim]
    objs = sorted(set(groups))
    rng = np.random.default_rng(0)
    onehot = np.array([[float(c == k) for k in classes] for c in y])
    res["planted_columns"] = {"real_features_alone": pm.object_ba(X, y, groups, "ridge", classes)[0], "by_scan_noise": {}}
    for noise in (0.3, 1.0, 3.0):
        off = rng.normal(0, 0.3, (len(objs), len(classes)))
        P = onehot + off[[objs.index(g) for g in groups]] + rng.normal(0, noise, onehot.shape)
        r = {"with_real_features": pm.object_ba(np.column_stack([X, P]), y, groups, "ridge", classes)[0],
             "planted_alone": pm.object_ba(P, y, groups, "ridge", classes)[0]}
        res["planted_columns"]["by_scan_noise"][str(noise)] = r
        print(f"planted columns, scan noise {noise}: with the real features {r['with_real_features']:.3f}, alone {r['planted_alone']:.3f}")
    with open(os.path.join(args.out, "positive_control.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("features", "images", "e03", "e02", "e05", "data", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--draws", type=int, default=50)
    main(p.parse_args())
