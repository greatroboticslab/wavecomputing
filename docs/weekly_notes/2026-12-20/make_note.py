"""Fill the weekly note of 20 December from the result files of E09, E10 and E11, and copy its figures.

    python -P make_figs.py        (first: draws weekly_note_figs/fig_same_place.png)
    python -P make_note.py        (run in this folder; writes weekly_note.tex and copies the other figures)

Every number in the note comes from results/e09, results/e10 and results/e11 (the number of real spots from
results/e08). Statements the note makes in words are checked against the numbers they rest on.
"""
import json
import os
import re
import shutil

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..", "..", "..")
J = lambda *p: json.load(open(os.path.join(root, "results", *p), encoding="utf-8"))
T10, TS, CT, CP = J("e10", "test.json"), J("e11", "tissues.json"), J("e11", "camera_test.json"), J("e11", "camera_paired.json")
F9, VL, M8 = J("e09", "summary_fruits.json"), J("e09", "vegetable_look.json"), J("e08", "measurements.json")
f2 = lambda x: f"{x:.2f}"
pct = lambda x: f"{100 * x:.0f}"
CH = ("ch1", "ch2")
MIN_PLACES = 20
v = {}

# 1. the white centre (E10)
for k, ch in enumerate(CH, 1):
    t = T10[ch]
    real, a3, a5 = t["real_white_over_red_radius"], t["A3"], t["A5"]
    w3, w5 = a3["white_over_red_radius"], a5["white_over_red_radius"]
    v[f"wr_{k}"], v[f"w3_{k}"], v[f"w5_{k}"] = f2(real["median"]), f2(w3["median"]), f2(w5["median"])
    v[f"wrd_{k}"], v[f"w3d_{k}"], v[f"w5d_{k}"] = f2(real["darker_half"]), f2(w3["darker_half"]), f2(w5["darker_half"])
    v[f"nr_{k}"], v[f"n3_{k}"], v[f"n5_{k}"] = pct(real["no_white_centre"]), pct(w3["no_white_centre"]), pct(w5["no_white_centre"])
    v[f"ks3_{k}"], v[f"ks5_{k}"] = f2(w3["ks_distance_to_real"]), f2(w5["ks_distance_to_real"])
    v[f"a3_{k}"], v[f"a5_{k}"] = f2(a3["rings"]), f2(a5["rings"])
    v[f"x3_{k}"], v[f"x5_{k}"] = f2(a3["rings_and_ten_more"]), f2(a5["rings_and_ten_more"])
    assert w3["darker_half"] == 0.0                                   # "on the darker half ... the white centre was missing altogether"
    assert abs(w5["median"] - real["median"]) <= 0.10 and abs(w5["darker_half"] - real["darker_half"]) <= 0.15   # "of the real size, on dark and on bright"
    assert w5["ks_distance_to_real"] < w3["ks_distance_to_real"]
    assert 0.65 < a5["rings"] <= a3["rings"] and a5["rings_and_ten_more"] < a3["rings_and_ten_more"]              # "closer again, not identical"

# 2. the tissues (E11, step 1)
KEYS = {"ff": "fruit flesh, firm", "fs": "fruit flesh, soft (watery)", "fb": "fruit flesh, browned", "lg": "leaf, green",
        "ly": "leaf, yellowed (chlorotic)", "lw": "leaf, water-soaked", "ld": "leaf, dead and brown"}
assert set(KEYS.values()) == set(TS)
for s, name in KEYS.items():
    t = TS[name]
    v[f"mua_{s}"], v[f"mus_{s}"] = f"{t['mu_a']:g}", f"{t['mu_s_reduced']:g}"
    v[f"dl_{s}"], v[f"rd_{s}"] = f"{t['decay_length_mm']:.2g}", f2(t["diffuse_reflectance"])
    leaf = name.startswith("leaf")
    assert (t["decay_length_mm"] < 0.15) if leaf else (t["decay_length_mm"] > 0.9)       # hundredths of a millimetre against millimetres
    if leaf:
        assert t["radius_at_1_percent_mm"]["beam 1 mm"] < 2.0                              # "on every leaf the spot is the beam itself"
        assert t["decay_length_mm"] <= TS["leaf, yellowed (chlorotic)"]["decay_length_mm"]  # "at most ... for the changed ones"
assert "measured" in TS["fruit flesh, firm"]["source"] and all("assumed" in TS[n]["source"] for n in TS if n not in ("fruit flesh, firm",))

# 3. the tissues through the camera (E11, steps 2 and 3)
PAIR = {"fs": "fruit flesh, firm | fruit flesh, soft (watery)", "fb": "fruit flesh, firm | fruit flesh, browned",
        "ly": "leaf, green | leaf, yellowed (chlorotic)", "lw": "leaf, green | leaf, water-soaked"}
assert M8["spots"]["ch1"] == M8["spots"]["ch2"]
v["n_spots"] = str(M8["spots"]["ch1"])
v["n_frames"] = f"{len(TS) * 2 * M8['spots']['ch1']:,}"
for k, ch in enumerate(CH, 1):
    for s, key in PAIR.items():
        r = CT[ch][key]
        v[f"t_{s}_{k}"] = f2(r["ring_table"])
        assert (r["ring_table"] <= 0.60) if s.startswith("l") else (r["ring_table"] < 0.80)   # leaves at chance; fruit under the predicted 0.80
    b, so = CP[ch][PAIR["fb"]], CP[ch][PAIR["fs"]]
    v[f"pb_dim_{k}"] = pct(1 - 10 ** (-b["median_gap_log10"]))
    v[f"pb_share_{k}"] = pct(b["share_of_places_where_the_first_is_brighter"])
    v[f"ps_bright_{k}"] = pct(10 ** (-so["median_gap_log10"]) - 1)
    assert b["median_gap_log10"] > 0 and so["median_gap_log10"] < 0                           # browned dimmer, soft brighter than firm
    pr = b["per_ring"]
    ok = [i for i, n in enumerate(pr["places"]) if n >= MIN_PLACES]
    spread = [pr["spread_of_the_first_over_places_log10"][i] for i in ok]
    gap = [pr["median_gap_log10"][i] for i in ok]
    assert all(s_ >= g_ for s_, g_ in zip(spread, gap))                                       # "as much as the browning changes them, or more"
    if k == 1:
        v["sp_lo_1"], v["sp_hi_1"] = f"{10 ** min(spread):.1f}", f"{10 ** max(spread):.1f}"
        assert b["share_of_places_where_the_first_is_brighter"] > 0.9
    for s in ("ly", "lw"):
        assert abs(CP[ch][PAIR[s]]["median_gap_log10"]) < 0.01

# 4. the photos of the data hub (E09 and the look at the vegetables)
v["f_photos"], v["f_samples"], v["f_decay"] = str(F9["photos"]), str(F9["samples"]), str(F9["decay_measured"])
v["f_decay_pct"] = pct(F9["decay_measured"] / F9["photos"])
v["f_icc"] = f2(F9["repeatability_within_a_fruit"]["decay length (pixels)"]["icc"])
leaf, bulky = VL["kinds"]["leaf"], VL["kinds"]["bulky"]
v["v_photos"], v["v_samples"] = str(VL["photos_in_the_category"]), str(VL["samples"])
v["v_leaf"], v["v_bulky"] = str(leaf["samples"]), str(bulky["samples"])
v["v_leaf_lo"], v["v_leaf_hi"] = f"{leaf['red_excess_px']['min']:.0f}", f"{leaf['red_excess_px']['max']:.0f}"
v["v_bulky_lo"], v["v_bulky_hi"] = f"{bulky['red_excess_px']['min']:.0f}", f"{bulky['red_excess_px']['max']:.0f}"
h = leaf["health_scores"]
v["v_leaf_low"], v["v_leaf_high"] = str(h.get("1", 0) + h.get("2", 0)), str(h.get("4", 0) + h.get("5", 0))
v["v_bulky_5"] = str(bulky["health_scores"].get("5", 0))
assert leaf["red_excess_px"]["max"] * 5 < bulky["red_excess_px"]["min"]                        # a small dot against a wide glow
assert F9["decay_measured"] / F9["photos"] < 0.70

t = open(os.path.join(here, "weekly_note_template.tex"), encoding="utf-8").read()
used = set(re.findall(r"<<(\w+)>>", t))
missing, unused = used - set(v), set(v) - used
assert not missing, missing
for k in used:
    t = t.replace(f"<<{k}>>", v[k])
assert "<<" not in t
with open(os.path.join(here, "weekly_note.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(t)
figs = os.path.join(here, "weekly_note_figs")
os.makedirs(figs, exist_ok=True)
for exp, name in (("e10", "fig1_real_and_simulated_spots.png"), ("e11", "fig1_tissue_spots_before_the_camera.png"),
                  ("e11", "fig2_tissue_spots_through_the_camera.png")):
    shutil.copyfile(os.path.join(root, "results", exp, "figs", name), os.path.join(figs, f"{exp}_{name}"))
assert os.path.exists(os.path.join(figs, "fig_same_place.png")), "run make_figs.py first"
print("filled", len(used), "numbers; not used:", sorted(unused))
print({k: v[k] for k in sorted(used)})
