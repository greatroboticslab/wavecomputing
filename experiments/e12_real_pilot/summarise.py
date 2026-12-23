r"""E12: tables and a figure from first_look.json (numbers only, no photo is read here).

    python -P summarise.py --results ../../results/e12

Writes summary.json and figs/fig1_glow_profiles.png, and prints the tables of the lab notebook entry.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

RED, GREEN = ("1", "2"), ("4",)


def rng(v, pct=True, nd=0):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "-"
    k = 100.0 if pct else 1.0
    lo, hi = min(v) * k, max(v) * k
    f = "%%.%df" % nd
    return (f % lo) if round(lo, nd) == round(hi, nd) else (f + " to " + f) % (lo, hi)


def kval(L, key="k2_photo"):
    """speckle contrast of one spot: all usable exposures pooled by pixel count. Single photos, or the pair product."""
    num = den = 0.0
    for q in L["speckle"]:
        if q["share_clipped"] > 0.03:
            continue
        k2 = 0.5 * (q["k2_photo1"] + q["k2_photo2"]) if key == "k2_photo" else q["k2_pair"]
        num += k2 * q["pixels"]
        den += q["pixels"]
    return float(np.sqrt(max(num / den, 0.0))) if den else None


def main(a):
    with open(os.path.join(a.results, "first_look.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    caps = d["captures"]
    out = {"pieces": [], "checks": {}}

    # ------------------------------------------------------------------ checks of the capture
    sc = defaultdict(lambda: defaultdict(list))
    for r in d["scale_check"]:
        for k in ("ratio", "reverse"):
            if k in r:
                sc[r["pair"]][k].append(r[k])
        # the region test where it is clean: few pixels at black in the shorter exposure, hardly any clipped in the longer
        if "region" in r and r["region_at_black"] <= 0.15 and r["region_clipped"] <= 0.01:
            sc[r["pair"]]["region"].append(r["region"])
        elif "region" in r:
            sc[r["pair"]]["region_not_clean"].append(r["region"])
    ck = out["checks"]
    ck["captures"] = len(caps)
    ck["photos_per_capture"] = sorted({c["files"]["photos"] for c in caps})
    ck["sizes"] = sorted({s for c in caps for s in c["files"]["sizes"]})
    ck["colour_planes"] = {k: sorted({tuple(c["files"]["red_minus_green_and_blue_minus_green_min_max"][k]) for c in caps})
                           for k in ("YUY2", "MJPG")}
    ck["lasers_off_max_level_above_black"] = max(x["max_above_black"] for c in caps for x in c["dark"])
    pr = [c["pairs"][ch] for c in caps for ch in c["pairs"]]
    ck["spot_place"] = {
        "spots_with_a_usable_pair": sum(q["largest_jump_in_a_pair_px"] is not None for q in pr), "spots": len(pr),
        "largest_jump_in_a_pair_px": max(q["largest_jump_in_a_pair_px"] for q in pr if q["largest_jump_in_a_pair_px"] is not None),
        "largest_distance_from_the_median_place_px": max(q["largest_distance_from_the_median_place_px"] for q in pr
                                                         if q["largest_distance_from_the_median_place_px"] is not None),
        "smallest_distance_between_two_lasers_px": min(
            float(np.hypot(c["pairs"][p]["x"] - c["pairs"][q]["x"], c["pairs"][p]["y"] - c["pairs"][q]["y"]))
            for c in caps for p in c["pairs"] for q in c["pairs"] if p < q and None not in (c["pairs"][p]["x"], c["pairs"][q]["x"]))}
    ck["clipped_pixels_shortest_exposure"] = {c["id"] + " laser " + ch: L["clipped_shortest"] for c in caps for ch, L in c["lasers"].items()
                                              if L["clipped_shortest"] > 0}
    def stat(v):
        return {"spots": len(v), "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))} if len(v) else {"spots": 0}
    ck["exposure_scale"] = {pair: {"region_clean": stat(v["region"]), "region_not_clean": stat(v["region_not_clean"]),
                                   "picked": stat(v["ratio"]), "reverse": stat(v["reverse"])} for pair, v in sorted(sc.items())}
    print("checks:", json.dumps(ck, indent=1))

    # ------------------------------------------------------------------ what the lens does by itself
    # The lens's own spread is in every photo, so every spot bounds it: the lens cannot put more light beyond 40 px
    # than a spot shows there plus what that photo could hide below the camera's threshold. The smallest such sum in
    # a group and colour is the bound; the steel's measured share is the estimate.
    lens = {}
    for g in (1, 2):
        for name, chs in (("red", RED), ("green", GREEN)):
            rows = [(c["lasers"][ch]["share_beyond"]["40"] + c["lasers"][ch]["hidden_at_most"] / c["lasers"][ch]["total"], c["id"], ch)
                    for c in caps if c["group"] == g for ch in chs]
            st = [c["lasers"][ch]["share_beyond"]["40"] for c in caps if c["group"] == g and c["material"] == "metal" for ch in chs]
            lens["g%d %s" % (g, name)] = {"at_most": min(rows)[0], "from": "%s laser %s" % min(rows)[1:], "measured_on_steel": st}
    out["lens_share_beyond_40"] = lens
    print("\nthe lens's own share beyond 40 px:", json.dumps(lens, indent=1))

    # ------------------------------------------------------------------ per piece
    groups = defaultdict(list)
    for c in caps:
        groups[(c["group"], c["object"])].append(c)
    print("\n%-26s %2s  %-14s %-14s %-12s %-12s  %-13s %-13s  %-12s %-12s  %s" % (
        "piece", "g", "beyond40 red", "beyond40 green", "hidden red", "hidden green", "K red", "K green", "match red", "match green",
        "share / lens bound (red, green)"))
    for (g, obj), cs in sorted(groups.items(), key=lambda kv: kv[1][0]["started"]):
        rec = {"object": obj, "group": g, "material": cs[0]["material"], "poses": len(cs)}
        for name, chs in (("red", RED), ("green", GREEN)):
            Ls = [c["lasers"][ch] for c in cs for ch in chs]
            ks, kp = [kval(L) for L in Ls], [kval(L, "pair") for L in Ls]
            rec[name] = {"share_beyond_40": [L["share_beyond"]["40"] for L in Ls],
                         "share_beyond_40_median_ring": [L["median_share_beyond"]["40"] for L in Ls],
                         "hidden_at_most_share": [L["hidden_at_most"] / L["total"] for L in Ls],
                         "total": [L["total"] for L in Ls], "K_single": ks, "K_pair": kp,
                         "match": [(p / s) ** 2 if (p is not None and s) else None for p, s in zip(kp, ks)],
                         "smallest_share_over_lens_bound": min(L["share_beyond"]["40"] for L in Ls) / lens["g%d %s" % (g, name)]["at_most"]}
        out["pieces"].append(rec)
        print("%-26s %2d  %-14s %-14s %-12s %-12s  %-13s %-13s  %-12s %-12s  %.1f, %.1f" % (
            obj, g, rng(rec["red"]["share_beyond_40"]), rng(rec["green"]["share_beyond_40"]),
            rng(rec["red"]["hidden_at_most_share"]), rng(rec["green"]["hidden_at_most_share"]),
            rng(rec["red"]["K_single"], False, 2), rng(rec["green"]["K_single"], False, 2),
            rng(rec["red"]["match"], False, 2), rng(rec["green"]["match"], False, 2),
            rec["red"]["smallest_share_over_lens_bound"], rec["green"]["smallest_share_over_lens_bound"]))

    # ------------------------------------------------------------------ the pilot's questions
    def ratio(x, y):
        return float(max(x, y) / max(min(x, y), 1e-9))
    q1, q1k, q2, q2k = [], [], [], []
    for c in caps:
        a1, a2 = c["lasers"]["1"], c["lasers"]["2"]
        q1.append((ratio(a1["share_beyond"]["40"], a2["share_beyond"]["40"]), c["id"]))
        k1, k2 = kval(a1), kval(a2)
        if k1 and k2:
            q1k.append((abs(k1 - k2), c["id"]))
    for (g, obj), cs in groups.items():
        if len(cs) == 2:
            for ch in ("1", "2", "4"):
                q2.append((ratio(cs[0]["lasers"][ch]["share_beyond"]["40"], cs[1]["lasers"][ch]["share_beyond"]["40"]), obj, ch))
                k1, k2 = kval(cs[0]["lasers"][ch]), kval(cs[1]["lasers"][ch])
                if k1 and k2:
                    q2k.append((abs(k1 - k2), obj, ch))
    out["questions"] = {
        "two_red_lasers_share_beyond_40_ratio": {"median": float(np.median([x[0] for x in q1])), "worst": max(q1)},
        "two_red_lasers_K_difference": {"median": float(np.median([x[0] for x in q1k])), "worst": max(q1k)},
        "two_poses_share_beyond_40_ratio": {"median": float(np.median([x[0] for x in q2])), "worst": max(q2)},
        "two_poses_K_difference": {"median": float(np.median([x[0] for x in q2k])), "worst": max(q2k)}}
    print("\nquestions:", json.dumps(out["questions"], indent=1))
    with open(os.path.join(a.results, "summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    figure(d, os.path.join(a.results, "figs"))


def figure(d, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(folder, exist_ok=True)
    edges = np.array(d["ring_edges_px"])
    mid = 0.5 * (edges[:-1] + edges[1:])
    col = {"bare stainless steel 01": "#3d3d3d", "cardboard 01": "#9c5a1e", "dead leaf 01": "#c9a227", "green leaf 01": "#1baf7a",
           "white plastic 02": "#2a78d6", "white plastic 01": "#7a5cc7"}
    lab = {"bare stainless steel 01": "bare steel", "cardboard 01": "cardboard", "dead leaf 01": "dead leaf", "green leaf 01": "green leaf",
           "white plastic 02": "white plastic, solid", "white plastic 01": "white plastic, hollow"}
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
    for ax, ch, title in ((axes[0], "1", "Red laser (635 nm)"), (axes[1], "4", "Green laser (530 nm)")):
        thr = []
        for c in d["captures"]:
            if c["group"] != 1:
                continue
            L = c["lasers"][ch]
            p = np.array(L["rings"]["mean"], float) / L["total"]
            steel = c["material"] == "metal"
            ax.plot(mid, np.where(p > 0, p, np.nan), color=col[c["object"]], lw=2.2 if steel else 1.5,
                    ls="-" if c["pose"] == 1 else (0, (4, 2)), zorder=4 if steel else 3)
            if steel:
                thr.append(L["floor_per_pixel"] / L["total"])
        t = float(np.mean(thr))
        ax.axhline(t, color="#888888", lw=0.9, ls=":", zorder=2)
        ax.text(247, 1.3e-3, "dotted line: below it a pixel\nof the steel photo reads zero", fontsize=7.5, color="#666666", ha="right", va="top")
        ax.set_yscale("log")
        ax.set_ylim(2e-8, 4e-3)
        ax.set_xlim(0, 250)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(True, which="major", color="#eeeeee", lw=0.6, zorder=0)
    axes[0].set_ylabel("light in one pixel / all the light of the spot")
    fig.supxlabel("distance from the centre of the spot (pixels; about 31 pixels to 1 mm)", fontsize=9.5, y=0.215)
    handles = [plt.Line2D([], [], color=col[k], lw=2, label=lab[k]) for k in col]
    handles += [plt.Line2D([], [], color="#777777", lw=1.5, ls="-", label="pose 1"),
                plt.Line2D([], [], color="#777777", lw=1.5, ls=(0, (4, 2)), label="pose 2")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(os.path.join(folder, "fig1_glow_profiles.png"), dpi=200)
    print("figure:", os.path.join(folder, "fig1_glow_profiles.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="../../results/e12")
    main(p.parse_args())
