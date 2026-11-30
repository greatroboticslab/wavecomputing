"""Post hoc to E03 (lab notebook (t), (u)): do other readouts name the material on the existing 3DAI files?

    python -P posthoc_models.py --features <laser_features.csv> --images <3DAI images> --data ../../data/e03 \
        --e02 ../../data/e02/features_3dai.csv --out ../../results/e03

E03 scored every feature set with a linear readout (logistic regression). Dr. Zhang's second Gemini chat (26 November)
recommends, for data of this size, a ridge classifier and gradient-boosted trees on the ring features, and a sequence
model (Mamba) once there are thousands of spots. This script scores the same feature sets, the same objects and the
same leave-one-object-out split with a ridge classifier, gradient-boosted trees and a random forest. With 31 objects a
sequence model is not run.

Exploratory: twelve more tests on data already analysed. P values are given raw and with Holm's correction.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_e03  # noqa: E402
from common import PRIMARY  # noqa: E402

warnings.filterwarnings("ignore")
SETS = ["S", "SPK", "E02", "L"]            # scattering fit, speckle M, spot shape (E02), the lab's own laser features
MODELS = ["ridge", "boosted_trees", "random_forest"]
JOBS = 6                                   # folds in parallel


def make_model(kind):
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeClassifier(alpha=1.0, class_weight="balanced"))
    if kind == "boosted_trees":
        return BalancedBoostedTrees()
    if kind == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=0, n_jobs=1))
    raise ValueError(kind)


class BalancedBoostedTrees:
    """60 boosted trees of depth 2 on median-imputed features, classes weighted equally. (The histogram variant first
    tried took 2 s per fit on 75 scans, too slow to permute; this one was chosen before any of its results were seen.)"""

    def fit(self, X, y):
        self.imp = SimpleImputer(strategy="median").fit(X)
        self.m = GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=0)
        self.m.fit(self.imp.transform(X), y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.imp.transform(X))


def scores(m, X, classes):
    """class scores as columns of `classes` (probabilities, or the ridge decision values)"""
    S = np.full((len(X), len(classes)), -np.inf)
    v = m.predict_proba(X) if hasattr(m, "predict_proba") else np.atleast_2d(m.decision_function(X))
    if v.shape[1] == 1 or v.ndim == 1:          # two classes present in training
        v = np.column_stack([-v.ravel(), v.ravel()])
    S[:, [classes.index(c) for c in m.classes_]] = v
    return S


def _fold(kind, Xtr, ytr, Xte, classes):
    return scores(make_model(kind).fit(Xtr, ytr), Xte, classes)


def object_ba(X, y, groups, kind, classes):
    """leave one object out; an object's label is the class with the highest mean score over its scans"""
    P = np.zeros((len(y), len(classes)))
    folds = list(LeaveOneGroupOut().split(X, y, groups))
    out = Parallel(n_jobs=JOBS)(delayed(_fold)(kind, X[tr], y[tr], X[te], classes) for tr, te in folds)
    for (tr, te), s in zip(folds, out):
        P[te] = s
    P[~np.isfinite(P)] = P[np.isfinite(P)].min() - 1.0
    d = pd.DataFrame(P, columns=classes)
    d["g"], d["y"] = groups, y
    a = d.groupby("g")
    op, ot = a[classes].mean().idxmax(axis=1), a["y"].first()
    return float(balanced_accuracy_score(ot, op)), op, ot


def main(args):
    t0 = time.time()
    scans, sets, app, per_laser, rclip = run_e03.build(args)
    prim = scans[scans["material"].isin(PRIMARY) & scans["dir"].notna()]
    classes = sorted(prim["material"].unique())
    y, groups = prim["material"].to_numpy(), prim["object"].to_numpy()
    obj = pd.Series(y, index=groups).groupby(level=0).first()
    res = {"n_objects": int(obj.size), "classes": classes, "chance": 1.0 / len(classes), "results": []}
    rng = np.random.default_rng(0)
    for name in SETS:
        X = sets[name].loc[prim.index].to_numpy(float)
        X = X[:, np.mean(np.isnan(X), 0) <= 0.20]
        for kind in MODELS:
            ba, op, ot = object_ba(X, y, groups, kind, classes)
            n_perm = args.n_perm if kind != "random_forest" else max(20, args.n_perm // 5)
            null = []
            for _ in range(n_perm):
                lab = pd.Series(rng.permutation(obj.to_numpy()), index=obj.index)
                null.append(object_ba(X, np.array([lab[g] for g in groups]), groups, kind, classes)[0])
            null = np.array(null)
            r = {"features": name, "model": kind, "n_features": int(X.shape[1]), "object_balanced_accuracy": ba,
                 "ci95_objects": run_e03.boot_objects(op, ot), "null_mean": float(null.mean()),
                 "null_95th": float(np.percentile(null, 95)), "p_one_sided": float((1 + (null >= ba).sum()) / (1 + n_perm)),
                 "n_perm": int(n_perm), "recall": {c: float((op[ot == c] == c).mean()) for c in classes}}
            res["results"].append(r)
            print(f"{name:4s} {kind:14s} obj BA {ba:.3f} CI {np.round(r['ci95_objects'], 2).tolist()} shuffled {null.mean():.3f} "
                  f"P {r['p_one_sided']:.3f} ({n_perm} perms, {time.time() - t0:.0f} s)", flush=True)
    # Holm's correction over all tests of this script
    p = np.array([r["p_one_sided"] for r in res["results"]])
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    for r, a in zip(res["results"], adj):
        r["p_holm"] = float(a)
    with open(os.path.join(args.out, "posthoc_models.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    best = max(res["results"], key=lambda r: r["object_balanced_accuracy"])
    print(f"best: {best['features']} + {best['model']} {best['object_balanced_accuracy']:.3f}, P {best['p_one_sided']:.3f}, "
          f"Holm {best['p_holm']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--e02", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=100)
    main(ap.parse_args())
