"""Fill the Methods and Results sections of the paper draft from the result files, and copy their figures.

    python -P make_sections.py      (run in this folder; writes methods_results.tex and paper_figs/)

Every number in the two sections comes from a result file under results/ (E01 to E11). The few values taken from a
report or from the lab notebook are marked "report" or "notebook" below. Statements the text makes in words are
checked against the numbers they rest on. The expressions are the ones the weekly notes use
(docs/weekly_notes/*/make_note.py), so the paper and the notes cannot drift apart.
"""
import json
import os
import re
import shutil
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..", "..")
J = lambda *p: json.load(open(os.path.join(root, "results", *p), encoding="utf-8"))
f2 = lambda x: f"{x:.2f}"
pct = lambda x: f"{100 * x:.0f}"
mth = lambda x: f"${x:.2f}$"                                     # in math mode, so that a minus sign is a minus sign
CH = ("ch1", "ch2")
v = {"chance6": "0.17"}

# E01: laser readings and a plain photo, unseen objects
e01, e01p = J("e01", "summary.json"), J("e01", "permutation_null.json")
L, A2 = e01["leak_free"]["L/logreg"], e01["leak_free"]["A2/logreg"]
v["n_scans_laser"], v["e01_objects"] = str(e01["n_scans_laser"]), str(L["n_objects"])
v["e01_laser"], v["e01_photo"], v["e01_p"] = f2(L["balanced_accuracy"]), f2(A2["balanced_accuracy"]), f2(e01p["L"]["p_one_sided"])
v["e01_leaky_laser"], v["e01_leaky_photo"] = f2(e01["leaky"]["L/logreg"][0]), f2(e01["leaky"]["A2/logreg"][0])
assert abs(e01p["L"]["observed"] - L["balanced_accuracy"]) < 1e-6
assert 0.20 < L["balanced_accuracy"] < 0.30 and e01p["L"]["p_one_sided"] > 0.05      # "only a little better than chance"
assert e01["leaky"]["L/logreg"][0] > L["balanced_accuracy"] + 0.15                  # the random split flatters

# E02: trained on the scanner's spots, tested on the arm's photos
e02 = J("e02", "summary.json")
p4, pm = e02["primary_4class_per_rig"], e02["plastic_metal_per_rig"]
v["e02_4"], v["e02_pm"] = f2(p4["unit_balanced_acc"]), f2(pm["unit_balanced_acc"])
v["e02_scanner"], v["e02_arm"], v["e02_units"] = str(e02["n"]["3dai_samples"]), f"{e02['n']['arm_boxes']:,}", str(p4["n_units"])
assert p4["chance"] == 0.25 and p4["unit_balanced_acc"] < p4["null_95th"]            # "at chance"
assert abs(pm["unit_balanced_acc"] - 0.5) < 0.05

# E03: the set of the material tests; E04: the exact wave solution
pr = J("e03", "summary.json")["primary"]
v["n_scans"], v["n_objects"] = str(pr["n_scans"]), str(pr["n_objects"])
for m in ("plastic", "metal", "paper", "cardboard", "foam"):
    v[f"n_{m}"] = str(pr["objects_per_material"][m])
assert sum(pr["objects_per_material"].values()) == pr["n_objects"] == L["n_objects"]
v["clip_n"], v["clip_of"] = "227", "229"                         # report: results/e03/report.md
fw = J("e04", "fullwave.json")
v["fw_n"] = f"{fw['n_scatterers']:,}"
fw_d = max(fw["spectral"]["max_abs_diff"], fw["tilt"]["max_abs_diff"])
v["fw_diff"] = f2(fw_d)
assert fw_d < 0.10                                               # the plan allowed 0.10

# E05 to E07 (as in the note of 29 November)
e05 = J("e05_corrected_centre", "summary.json")
e06, e06c = J("e06", "summary.json"), J("e06", "summary_corrected_radii.json")
asm = J("e06", "summary_simulation_as_measured.json")["settings"]
halo, fit, chk = J("e06", "halo_diagnosis.json"), J("e07", "fit.json"), J("e07", "check.json")
ro, tg = J("e07", "readout.json")["cases"], J("e07", "targets.json")
ba = lambda r: f2(r["object_balanced_accuracy"])
case = lambda name, ch: f2(ro[name][ch]["PM"]["balanced_accuracy"])
p = fit["fitted"]
held_fit = sum(x["loss"]["total"] for x in chk["cameras"]["fitted"].values())
held_ng = sum(x["loss"]["total"] for x in chk["cameras"]["fitted without a glow"].values())
v.update({
    "e05_std": f2(e05["settings"]["standard"]["PM"]["balanced_accuracy"]),
    "e05_trees": f2(e05["settings"]["standard"]["PM_boosted_trees"]["balanced_accuracy"]),
    "e06_r1": ba(e06["primary"][0]), "e06_r2": ba(e06["primary"][1]), "e06_all": ba(e06["primary"][2]),
    "e06_s1": f2(e06["primary"][0]["shuffled_mean"]), "e06_s2": f2(e06["primary"][1]["shuffled_mean"]),
    "e06_s3": f2(e06["primary"][2]["shuffled_mean"]),
    "twin0_r1": f2(e06["primary"][0]["twin"]["median"]), "twin0_r2": f2(e06["primary"][1]["twin"]["median"]),
    "w1": f"{e06c['beam_radius_px']['ch1']:.1f}", "w2": f"{e06c['beam_radius_px']['ch2']:.0f}",
    "w1_old": f"{e06['beam_radius_px']['ch1']:.1f}", "w2_old": f"{e06['beam_radius_px']['ch2']:.1f}",
    "room1": f2(tg["ch1"]["room_light"][1]), "room2": f2(tg["ch2"]["room_light"][1]),
    "snr1": f"{halo['ch1']['outer_ring_over_far_spread'][1]:.1f}", "snr2": f"{halo['ch2']['outer_ring_over_far_spread'][1]:.1f}",
    "asm_dark1": f2(asm["as measured, radius 3.3 px, dark room"]["PM"]["balanced_accuracy"]),
    "asm_dark2": f2(asm["as measured, radius 5 px, dark room"]["PM"]["balanced_accuracy"]),
    "asm_room1": f2(asm["as measured, radius 3.3 px, room light"]["PM"]["balanced_accuracy"]),
    "asm_room2": f2(asm["as measured, radius 5 px, room light"]["PM"]["balanced_accuracy"]),
    "g_pct": f"{100 * p['g']:.0f}",
    "exp_lo": f"{min(p['lo1'], p['lo2']):.0f}", "exp_hi": f"{round(max(p['lo1'] * p['hi1'], p['lo2'] * p['hi2']), -2):,.0f}",
    "noglow_ratio": f"{held_ng / held_fit:.1f}",
    "twin_fit": f2(0.5 * (ro["fitted camera"]["ch1"]["twin"]["median"] + ro["fitted camera"]["ch2"]["twin"]["median"])),
    "c_fit1": case("fitted camera", "ch1"), "c_fit2": case("fitted camera", "ch2"),
    "c_dark1": case("room light off", "ch1"), "c_dark2": case("room light off", "ch2"),
    "c_br1": case("exposures bracketed (nothing clips)", "ch1"), "c_br2": case("exposures bracketed (nothing clips)", "ch2"),
    "c_both1": case("room light off, bracketed", "ch1"), "c_both2": case("room light off, bracketed", "ch2"),
    "c_two1": case("room light off, bracketed, two frames, no JPEG", "ch1"),
    "c_two2": case("room light off, bracketed, two frames, no JPEG", "ch2"),
    "c_quiet1": case("room light off, bracketed, two frames, no JPEG, quiet sensor", "ch1"),
    "c_quiet2": case("room light off, bracketed, two frames, no JPEG, quiet sensor", "ch2"),
})
assert abs(float(v["twin0_r1"]) - 0.5) < 0.06 and abs(float(v["twin0_r2"]) - 0.5) < 0.06        # "had promised about 0.5"
assert max(e06["primary"][k]["twin"]["share_of_twin_draws_at_or_below_real"] for k in (0, 1)) < 0.01   # "fewer than 1%"
assert all(e06["primary"][k]["object_balanced_accuracy"] < 0.25 for k in (0, 1, 2))            # at chance (0.20)
assert 5.5 < sum(x["loss"]["total"] for x in chk["cameras"]["as measured"].values()) / held_fit < 9     # "about a seventh"
assert float(v["snr1"]) < float(v["snr2"])
assert float(v["asm_room1"]) < float(v["asm_dark1"]) and float(v["asm_room2"]) < float(v["asm_dark2"])
for k in ("1", "2"):                                              # every step of the capture table helps
    assert float(v["c_both" + k]) > max(float(v["c_dark" + k]), float(v["c_br" + k])) > float(v["c_fit" + k]) - 0.001

# E08 (as in the note of 6 December) and E10
T, M8, R, PB = J("e08", "tell_apart.json")["lasers"], J("e08", "measurements.json"), J("e08", "readout.json"), J("e08", "pattern_by_distance.json")
T10 = J("e10", "test.json")
assert M8["spots"]["ch1"] == M8["spots"]["ch2"]
v["n_spots"] = str(M8["spots"]["ch1"])
for k, ch in enumerate(CH, 1):
    g = T[ch]["generated"]
    for name in ("A0", "A1", "A2", "A3"):
        v[f"{name.lower()}_{k}"] = f2(g[name]["rings"])
    v[f"vr_{k}"] = f"{g['A3']['variance_in_a_ring_real_over_generated']['median_over_rings']:.1f}"
    v[f"fl_{k}"] = f2(T[ch]["floor_real_half_against_real_half"]["rings"]["mean"])
    v[f"tw_{k}"] = f2(R["generators"]["A3"][ch]["twin"]["median"])
    v[f"ro_{k}"] = f2(R["generators"]["A3"][ch]["PM"]["balanced_accuracy"])
    v[f"real_{k}"] = f2(R["real_values"][ch])
    v[f"hv_{k}"] = f2(M8["stack"][ch]["halves_rms_log10_1_to_6_w"])
    v[f"fall_{k}"] = f"{M8['stack'][ch]['fall_1p5_to_3p4_w']:.1f}"
    for b, key in zip("abc", ("1.5-3.5", "3.5-6.0", "6.0-9.0")):
        d = PB["lasers"][ch]
        real, lens, obj = d["real"][key], d["hybrid_lens"][key]["slope"], d["hybrid_object"][key]["slope"]
        v[f"m{k}{b}"], v[f"m{k}{b}_lo"], v[f"m{k}{b}_hi"] = mth(real["slope"]), mth(real["ci95"][0]), mth(real["ci95"][1])
        v[f"l{k}{b}"], v[f"o{k}{b}"] = mth(lens), mth(obj)
        assert real["ci95"][0] - 0.005 <= lens <= real["ci95"][1] + 0.005, (ch, key)          # the lens value fits the real spots
        assert obj > real["ci95"][1], (ch, key)                                               # the on-object value does not
    tw = R["generators"]["A3"][ch]["twin"]
    assert tw["p05"] <= R["real_values"][ch] <= tw["p95"]                                     # "inside the range of those sets"
    assert abs(R["real_values"][ch] - e06c["primary"][k - 1]["object_balanced_accuracy"]) < 0.006
    t = T10[ch]
    realw, a3, a5 = t["real_white_over_red_radius"], t["A3"], t["A5"]
    w3, w5 = a3["white_over_red_radius"], a5["white_over_red_radius"]
    assert abs(a3["rings"] - g["A3"]["rings"]) < 0.006                                        # E10 starts where E08 ended
    v[f"a5_{k}"], v[f"x3_{k}"], v[f"x5_{k}"] = f2(a5["rings"]), f2(a3["rings_and_ten_more"]), f2(a5["rings_and_ten_more"])
    v[f"wr_{k}"], v[f"w3_{k}"], v[f"w5_{k}"] = f2(realw["median"]), f2(w3["median"]), f2(w5["median"])
    v[f"wrd_{k}"], v[f"w5d_{k}"] = f2(realw["darker_half"]), f2(w5["darker_half"])
    v[f"ks3_{k}"], v[f"ks5_{k}"] = f2(w3["ks_distance_to_real"]), f2(w5["ks_distance_to_real"])
    assert w3["darker_half"] == 0.0                                                           # "no white centre at all"
    assert w5["ks_distance_to_real"] < w3["ks_distance_to_real"]
    floor = T[ch]["floor_real_half_against_real_half"]["rings"]["mean"]
    assert floor + 0.1 < a5["rings"] < g["A0"]["rings"] - 0.05                                # "closer ..., not identical"
    assert a5["rings_and_ten_more"] < a3["rings_and_ten_more"]

try:                                                             # the simulated materials' fall-off, from E07's cache
    sys.path.insert(0, os.path.join(root, "experiments", "e08_hybrid_frames"))
    import figures_e08 as fg  # noqa: E402
    falls = [float(np.interp(1.5, m, q) / np.interp(3.4, m, q)) for ch in CH for m, q in fg.sim_profiles(os.path.join(root, "data", "e07"), ch).values()]
    v["sim_lo"], v["sim_hi"] = f"{min(falls):.0f}", f"{round(max(falls), -1):.0f}"
except Exception as err:                                         # the cache is not in the repository
    print("simulated fall-off: cache not read (" + type(err).__name__ + "); using the notebook's values (ag)")
    v["sim_lo"], v["sim_hi"] = "8", "150"                        # notebook (ag)
assert float(v["sim_lo"]) > max(float(v["fall_1"]), float(v["fall_2"]))                       # every simulated material falls faster

# E11 and E09 (as in the note of 20 December)
TS, CT, CP = J("e11", "tissues.json"), J("e11", "camera_test.json"), J("e11", "camera_paired.json")
F9, VL = J("e09", "summary_fruits.json"), J("e09", "vegetable_look.json")
KEYS = {"ff": "fruit flesh, firm", "fs": "fruit flesh, soft (watery)", "fb": "fruit flesh, browned", "lg": "leaf, green",
        "ly": "leaf, yellowed (chlorotic)", "lw": "leaf, water-soaked", "ld": "leaf, dead and brown"}
assert set(KEYS.values()) == set(TS)
for s, name in KEYS.items():
    t = TS[name]
    v[f"mua_{s}"], v[f"mus_{s}"] = f"{t['mu_a']:g}", f"{t['mu_s_reduced']:g}"
    v[f"dl_{s}"], v[f"rd_{s}"] = f"{t['decay_length_mm']:.2g}", f2(t["diffuse_reflectance"])
    leaf = name.startswith("leaf")
    assert (t["decay_length_mm"] < 0.15) if leaf else (t["decay_length_mm"] > 0.9)            # hundredths of a mm against mm
    if leaf:
        assert t["radius_at_1_percent_mm"]["beam 1 mm"] < 2.0                                 # "the spot is the beam itself"
        assert t["decay_length_mm"] <= TS["leaf, yellowed (chlorotic)"]["decay_length_mm"]    # "at most ... in the changed leaves"
assert "measured" in TS["fruit flesh, firm"]["source"] and all("assumed" in TS[n]["source"] for n in TS if n != "fruit flesh, firm")
PAIR = {"fs": "fruit flesh, firm | fruit flesh, soft (watery)", "fb": "fruit flesh, firm | fruit flesh, browned",
        "ly": "leaf, green | leaf, yellowed (chlorotic)", "lw": "leaf, green | leaf, water-soaked"}
v["n_frames"] = f"{len(TS) * 2 * M8['spots']['ch1']:,}"
MIN_PLACES = 20
for k, ch in enumerate(CH, 1):
    for s, key in PAIR.items():
        r = CT[ch][key]
        v[f"t_{s}_{k}"] = f2(r["ring_table"])
        assert (r["ring_table"] <= 0.60) if s.startswith("l") else (r["ring_table"] < 0.80)   # leaves at chance; fruit under 0.80
    b, so = CP[ch][PAIR["fb"]], CP[ch][PAIR["fs"]]
    v[f"pb_dim_{k}"] = pct(1 - 10 ** (-b["median_gap_log10"]))
    v[f"pb_share_{k}"] = pct(b["share_of_places_where_the_first_is_brighter"])
    v[f"ps_bright_{k}"] = pct(10 ** (-so["median_gap_log10"]) - 1)
    assert b["median_gap_log10"] > 0 and so["median_gap_log10"] < 0                           # browned dimmer, soft brighter
    per = b["per_ring"]
    ok = [i for i, n in enumerate(per["places"]) if n >= MIN_PLACES]
    spread = [per["spread_of_the_first_over_places_log10"][i] for i in ok]
    gap = [per["median_gap_log10"][i] for i in ok]
    assert all(s_ >= g_ for s_, g_ in zip(spread, gap))                                       # "as much as the browning ... or more"
    if k == 1:
        v["sp_lo_1"], v["sp_hi_1"] = f"{10 ** min(spread):.1f}", f"{10 ** max(spread):.1f}"
        assert b["share_of_places_where_the_first_is_brighter"] > 0.9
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
assert F9["decay_measured"] / F9["photos"] < 0.70                                              # the expectation that missed

t = open(os.path.join(here, "methods_results_template.tex"), encoding="utf-8").read()
used = set(re.findall(r"<<(\w+)>>", t))
missing, unused = used - set(v), set(v) - used
assert not missing, sorted(missing)
for k in used:
    t = t.replace(f"<<{k}>>", v[k])
assert "<<" not in t
with open(os.path.join(here, "methods_results.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(t)
figs = os.path.join(here, "paper_figs")
os.makedirs(figs, exist_ok=True)
notes = os.path.join(root, "docs", "weekly_notes")
for date, name in (("2026-11-29", "fig_method.png"), ("2026-11-29", "e06_fig1_real_against_twin.png"),
                   ("2026-12-06", "e08_fig2_measured_spot_shape.png"), ("2026-12-20", "e10_fig1_real_and_simulated_spots.png"),
                   ("2026-12-20", "e11_fig1_tissue_spots_before_the_camera.png"), ("2026-12-20", "fig_same_place.png")):
    shutil.copyfile(os.path.join(notes, date, "weekly_note_figs", name), os.path.join(figs, name))
print("filled", len(used), "numbers; not used:", sorted(unused))
print({k: v[k] for k in sorted(used)})
