"""E05 scoring, as planned in lab notebook (v).

    python -P run_e05.py --data ../../data/e05 --out ../../results/e05

Reads the feature files of make_synthetic.py and reports: the analysis against the known truth (prediction 1), the
readout under the standard camera setting and its controls (2), the looks test (3), speckle alone and with the
profile, and the single-frequency laser (4), and every camera setting (5). Leave one scene out throughout.
"""
import argparse
import glob
import json
import os
import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
CLASSES = ["metal", "strong", "strong glossy", "medium", "medium glossy", "weak"]


def load(data, pattern="features_part*.npz"):
    rows, arr = [], {}
    for p in sorted(glob.glob(os.path.join(data, pattern))):
        z = np.load(p)
        rows += json.loads(str(z["rows"]))
        for k in z.files:
            if "|" in k or k.startswith("truth_"):
                arr.setdefault(k, []).append(z[k])
        edges = z["edges_w"]
        conds = json.loads(str(z["conditions"]))
    return rows, {k: np.concatenate(v) for k, v in arr.items()}, edges, conds


def features(arr, cond, which):
    k2, pr = arr[f"k2|{cond}"], arr[f"profile|{cond}"]
    out = []
    if "P" in which:
        fin = np.isfinite(pr) & (pr > 0)
        ref = int(np.argmax(fin.mean(0) >= 0.9)) if (fin.mean(0) >= 0.9).any() else int(np.argmax(fin.mean(0)))
        with np.errstate(divide="ignore", invalid="ignore"):
            P = np.log10(np.where(fin, pr, np.nan) / np.where(fin[:, [ref]], pr[:, [ref]], np.nan))
        out.append(np.delete(P, ref, 1))
    if "M" in which:
        out.append(np.clip(k2, -1, 5))
    X = np.concatenate(out, 1)
    return X[:, np.isfinite(X).mean(0) >= 0.2]


def model(kind):
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeClassifier(alpha=1.0, class_weight="balanced"))
    return make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=0))


def loso(X, y, scene, kind="ridge", train_mask=None):
    pred = np.empty(len(y), dtype=object)
    for s in np.unique(scene):
        te = scene == s
        tr = ~te if train_mask is None else (~te & train_mask)
        m = model(kind)
        if kind == "ridge":
            m.fit(X[tr], y[tr])
        else:
            m.fit(X[tr], y[tr], gradientboostingclassifier__sample_weight=compute_sample_weight("balanced", y[tr]))
        pred[te] = m.predict(X[te])
    return pred


def score(y, pred, sel=None, n_boot=2000, seed=0):
    idx = np.arange(len(y)) if sel is None else np.nonzero(sel)[0]
    ba = float(balanced_accuracy_score(y[idx], pred[idx]))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx))
        bs.append(balanced_accuracy_score(y[s], pred[s]))
    return {"balanced_accuracy": ba, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(idx))}


def small_sample(X, y, scene, per_class=5, n_rep=200, seed=0):
    """the same test (ridge, leave one scene out) on random subsets as small as the existing 3DAI set: 30 objects"""
    rng = np.random.default_rng(seed)
    ba = []
    for _ in range(n_rep):
        idx = np.concatenate([rng.choice(np.nonzero(y == c)[0], per_class, replace=False) for c in CLASSES])
        ba.append(balanced_accuracy_score(y[idx], loso(X[idx], y[idx], scene[idx])))
    return {"objects": per_class * len(CLASSES), "repeats": n_rep, "median": float(np.median(ba)),
            "p05": float(np.percentile(ba, 5)), "p95": float(np.percentile(ba, 95))}


def extra(args, pattern="features_extra_part*.npz", name="summary_posthoc.json"):
    """post hoc settings (lab notebook (x); with --measured the as-measured settings of (aa)): the same readouts, and
    the same test on 30 objects"""
    rows, arr, edges, conds = load(args.data, pattern)
    y = np.array([r["class"] for r in rows])
    scene = np.array([r["scene"] for r in rows])
    res = {"objects": len(rows), "settings": {}}
    rows0, arr0, _, _ = load(args.data)
    y0, scene0 = np.array([r["class"] for r in rows0]), np.array([r["scene"] for r in rows0])
    res["standard_30_objects"] = small_sample(features(arr0, "standard", "PM"), y0, scene0)
    print("standard setting on 30 objects:", res["standard_30_objects"], flush=True)
    for cond in conds:
        res["settings"][cond] = {w: score(y, loso(features(arr, cond, w), y, scene)) for w in ("PM", "P", "M")}
        res["settings"][cond]["PM_boosted_trees"] = score(y, loso(features(arr, cond, "PM"), y, scene, "trees"))
        res["settings"][cond]["finite_share_k2"] = float(np.isfinite(arr[f"k2|{cond}"]).mean())
        res["settings"][cond]["PM_30_objects"] = small_sample(features(arr, cond, "PM"), y, scene)
        s = res["settings"][cond]
        print(f"{cond:28s} P+M {s['PM']['balanced_accuracy']:.3f} {np.round(s['PM']['ci95'], 2).tolist()}  P {s['P']['balanced_accuracy']:.3f}  "
              f"M {s['M']['balanced_accuracy']:.3f}  trees {s['PM_boosted_trees']['balanced_accuracy']:.3f}  "
              f"30 objects {s['PM_30_objects']['median']:.3f} ({s['PM_30_objects']['p05']:.2f} to {s['PM_30_objects']['p95']:.2f})", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def main(args):
    rows, arr, edges, conds = load(args.data)
    mid = 0.5 * (edges[1:] + edges[:-1])
    y = np.array([r["class"] for r in rows])
    scene = np.array([r["scene"] for r in rows])
    res = {"objects": len(rows), "per_class": {c: int((y == c).sum()) for c in CLASSES}, "scenes": int(len(np.unique(scene))),
           "chance": 1 / len(CLASSES), "ring_mid_w": mid.tolist()}
    print("objects", len(rows), res["per_class"], "scenes", res["scenes"])

    # 1. analysis against the truth (standard setting)
    k2, pr = arr["k2|standard"], arr["profile|standard"]
    tk, tp = arr["truth_k2"], arr["truth_profile"]
    metal = y == "metal"
    ref = float(np.nanmedian(k2[metal][:, mid <= 1.5]))
    has = np.isfinite(tk).any(1)
    ratio = (k2 / ref) / tk
    prof_ratio = (pr / pr[:, [0]]) / (tp / tp[:, [0]])
    scored = has[:, None] & np.isfinite(ratio)
    res["analysis_vs_truth"] = {
        "objects_with_truth": int(has.sum()), "metal_reference_k2": ref,
        "median_abs_rel_dev_k2": float(np.median(np.abs(ratio[scored] - 1))),
        "median_abs_rel_dev_k2_by_class": {c: float(np.median(np.abs(ratio[scored & (y == c)[:, None]] - 1))) for c in CLASSES},
        "median_rel_bias_k2": float(np.median(ratio[scored] - 1)),
        "median_abs_rel_dev_profile": float(np.nanmedian(np.abs(prof_ratio[has][:, 1:] - 1))),
        "k2_truth_by_class": {c: np.nanmedian(tk[has & (y == c)], 0).tolist() for c in CLASSES},
        "k2_measured_by_class": {c: (np.nanmedian(k2[has & (y == c)], 0) / ref).tolist() for c in CLASSES}}
    a = res["analysis_vs_truth"]
    a["pass"] = bool(a["median_abs_rel_dev_k2"] <= 0.15 and a["median_abs_rel_dev_profile"] <= 0.10)
    print(f"1. analysis vs truth: K2 median |dev| {a['median_abs_rel_dev_k2']:.3f} (bias {a['median_rel_bias_k2']:+.3f}), "
          f"profile {a['median_abs_rel_dev_profile']:.3f}; metal reference {ref:.3f}")

    # 2-5. readouts
    def run(cond, which, kind="ridge", train_mask=None, sel=None):
        return loso(features(arr, cond, which), y, scene, kind, train_mask), sel

    res["settings"] = {}
    for cond in conds:
        res["settings"][cond] = {}
        for which in ("PM", "P", "M"):
            pred = loso(features(arr, cond, which), y, scene)
            res["settings"][cond][which] = score(y, pred)
        if cond == "standard":
            pred_std = loso(features(arr, cond, "PM"), y, scene)
            res["confusion_standard"] = confusion_matrix(y, pred_std, labels=CLASSES).tolist()
            res["settings"][cond]["PM_boosted_trees"] = score(y, loso(features(arr, cond, "PM"), y, scene, "trees"))
        s = res["settings"][cond]
        print(f"{cond:28s} P+M {s['PM']['balanced_accuracy']:.3f} {np.round(s['PM']['ci95'], 2).tolist()}  "
              f"P {s['P']['balanced_accuracy']:.3f}  M {s['M']['balanced_accuracy']:.3f}", flush=True)

    # controls: total brightness and measured print contrast (standard setting)
    C = np.column_stack([np.log10(np.maximum([r["total_est"] for r in rows], 1e-12)), [r["texture_est"] for r in rows]])
    res["controls"] = score(y, loso(C, y, scene))
    print(f"controls (brightness, print): {res['controls']['balanced_accuracy']:.3f}")

    # 3. looks: train on bright, unprinted objects; test on the dim or printed ones
    bright = np.array([r["bright"] for r in rows])
    printed = np.array([r["print_contrast"] > 0 for r in rows])
    plain = (~printed) & (bright >= np.median(bright))
    Xs = features(arr, "standard", "PM")
    pred_plain = loso(Xs, y, scene, train_mask=plain)
    res["looks"] = {"train_objects": int(plain.sum()), "test_dim_or_printed": score(y, pred_plain, ~plain),
                    "same_objects_trained_on_all": score(y, pred_std, ~plain)}
    print(f"3. looks: trained on {plain.sum()} bright unprinted objects, tested on the rest: "
          f"{res['looks']['test_dim_or_printed']['balanced_accuracy']:.3f}; same objects, trained on all: "
          f"{res['looks']['same_objects_trained_on_all']['balanced_accuracy']:.3f}")
    # looks leakage: within class, how much of each feature the looks explain
    L = np.column_stack([bright, np.log10([r["stray"] for r in rows]), [r["print_contrast"] for r in rows],
                         np.log10([r["print_grain_mm"] for r in rows])])
    r2 = []
    Ximp = SimpleImputer(strategy="median").fit_transform(Xs)
    for c in CLASSES:
        m = y == c
        A = np.column_stack([np.ones(m.sum()), L[m]])
        for j in range(Ximp.shape[1]):
            v = Ximp[m, j]
            if v.std() < 1e-12:
                continue
            fit = A @ np.linalg.lstsq(A, v, rcond=None)[0]
            r2.append(1 - ((v - fit) ** 2).sum() / ((v - v.mean()) ** 2).sum())
    n_look = L.shape[1]
    res["looks"]["feature_r2_on_looks_within_class"] = {"median": float(np.median(r2)), "p90": float(np.percentile(r2, 90)),
                                                        "expected_by_chance": float(n_look / (40 - 1))}

    # verdicts of the plan
    S = res["settings"]
    std = S["standard"]["PM"]["balanced_accuracy"]
    res["predictions"] = {
        "1_analysis": a["pass"],
        "2_standard_at_least_0.80": bool(std >= 0.80), "2_controls_at_most_0.30": bool(res["controls"]["balanced_accuracy"] <= 0.30),
        "3_looks_within_0.10": bool(abs(res["looks"]["test_dim_or_printed"]["balanced_accuracy"] - std) <= 0.10),
        "4_M_alone_at_least_0.50": bool(S["standard"]["M"]["balanced_accuracy"] >= 0.50),
        "4_adding_M_does_not_lower": bool(std >= S["standard"]["P"]["balanced_accuracy"] - 1e-9),
        "4_single_frequency_M_lower_by_0.15": bool(S["single-frequency laser"]["M"]["balanced_accuracy"] <= S["standard"]["M"]["balanced_accuracy"] - 0.15),
        "5_kinect_like_at_most_0.40": bool(S["Kinect-like"]["PM"]["balanced_accuracy"] <= 0.40),
        "5_overexposed_0.15_below": bool(S["one exposure, 40x over"]["PM"]["balanced_accuracy"] <= std - 0.15),
        "5_radius_2.5px_0.20_below": bool(S["spot radius 2.5 px"]["PM"]["balanced_accuracy"] <= std - 0.20),
        "5_one_frame_within_0.05": bool(abs(S["one frame"]["PM"]["balanced_accuracy"] - std) <= 0.05),
        "5_jpeg_M_0.15_below": bool(S["JPEG quality 90"]["M"]["balanced_accuracy"] <= S["standard"]["M"]["balanced_accuracy"] - 0.15)}
    print(json.dumps(res["predictions"], indent=1))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="store_true", help="score the post hoc settings instead")
    ap.add_argument("--measured", action="store_true", help="score the as-measured settings of lab notebook (aa) instead")
    a_ = ap.parse_args()
    if a_.measured:
        extra(a_, "features_measured_part*.npz", "summary_simulation_as_measured.json")
    elif a_.extra:
        extra(a_)
    else:
        main(a_)
