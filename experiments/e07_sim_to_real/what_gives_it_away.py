"""E07, after the check: which single numbers still tell a simulated spot (fitted camera, kept-out scenes) from a real
one? No labels.

    python -P what_gives_it_away.py --cache ../../data/e07 --e06 ../../data/e06 --out ../../results/e07

For every column of the table the classifier of `sim2real.py check` gets (ring brightness, ring K^2, clipped radius,
room light) and for a few relations between them: the area under the curve of that one number alone (0.5 = it does not
separate; the side does not matter, so values below 0.5 are mirrored), and the medians on both sides.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim2real as s2r  # noqa: E402


def main(args):
    rows, arr = s2r.load_cache(args.cache)
    ft = json.load(open(os.path.join(args.out, "fit.json"), encoding="utf-8"))
    _, held = s2r.split(rows)
    room = np.array([r["room"] for r in rows])
    res = {}
    for ch, L in s2r.LASERS.items():
        Kr, Pr, Cr, Ar = s2r.real_features(args.e06, ch)
        K, P, C = s2r.simulate(rows, arr, ft["fitted"], ch, held)
        Xr, Xs = s2r.table(Kr, Pr, Cr, Ar), s2r.table(K, P, C, room[held])
        names = [f"brightness, ring {i + 1}" for i in range(s2r.NR)] + [f"K2, ring {i + 1}" for i in range(s2r.NR)] + ["clipped radius", "room light"]

        def extra(X):
            lp, lk = X[:, :s2r.NR], X[:, s2r.NR:2 * s2r.NR]
            return np.column_stack([np.isfinite(lp).sum(1),                      # how many rings have a value
                                    np.nanmean(lp, 1) - np.log10(np.clip(X[:, -1], 1e-3, None)),   # glow relative to room light
                                    lp[:, -1] - lp[:, -4],                        # fall over the last three rings
                                    np.nanmean(lk, 1) + 2 * np.nanmean(lp, 1)])   # K2 times brightness squared: the noise level
        Xr, Xs = np.column_stack([Xr, extra(Xr)]), np.column_stack([Xs, extra(Xs)])
        names += ["rings with a value", "glow over room light (log)", "fall over the last three rings (log)", "noise level (log K2 + 2 log brightness)"]
        out = []
        for j, n in enumerate(names):
            a, b = Xr[:, j], Xs[:, j]
            ok_a, ok_b = np.isfinite(a), np.isfinite(b)
            if ok_a.sum() < 10 or ok_b.sum() < 10:
                continue
            auc = roc_auc_score(np.r_[np.ones(ok_a.sum()), np.zeros(ok_b.sum())], np.r_[a[ok_a], b[ok_b]])
            out.append({"number": n, "auc": float(max(auc, 1 - auc)), "real_median": float(np.median(a[ok_a])),
                        "simulated_median": float(np.median(b[ok_b])), "real_with_value": float(ok_a.mean()),
                        "simulated_with_value": float(ok_b.mean())})
        out.sort(key=lambda d: -d["auc"])
        res[ch] = out
        print(L["name"])
        for d in out[:8]:
            print(f"   {d['number']:42s} AUC {d['auc']:.2f}   real {d['real_median']:+.2f}  simulated {d['simulated_median']:+.2f}   "
                  f"(with a value: real {d['real_with_value']:.2f}, simulated {d['simulated_with_value']:.2f})")
        # relation between room light and glow: real against simulated
        for nm, X in (("real", Xr), ("simulated", Xs)):
            lp = np.nanmean(X[:, :s2r.NR], 1)
            ok = np.isfinite(lp)
            r_ = np.corrcoef(lp[ok], X[ok, 2 * s2r.NR + 1])[0, 1]
            res.setdefault(ch + "_correlation_glow_with_room_light", {})[nm] = float(r_)
            print(f"   correlation of the mean ring brightness (log) with the room light, {nm}: {r_:+.2f}")
    with open(os.path.join(args.out, "what_gives_it_away.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--e06", required=True)
    p.add_argument("--out", required=True)
    main(p.parse_args())
