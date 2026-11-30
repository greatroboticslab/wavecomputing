"""Fill the weekly note of 29 November (rewritten 30 November) from the result files.

    python -P make_note.py        (run in this folder; writes weekly_note.tex)

Every number in the note comes from a result file of E05, E06 or E07, except the few marked "notebook" below, which
were measured by a one-off script and are recorded in the lab notebook entry named next to them.
"""
import json
import os
import re

here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, "..", "..", "..", "results")
J = lambda *p: json.load(open(os.path.join(res, *p), encoding="utf-8"))
e05 = J("e05_corrected_centre", "summary.json")
e06 = J("e06", "summary.json")
e06c = J("e06", "summary_corrected_radii.json")
tw = J("e06", "twin.json")["settings"]
asm = J("e06", "summary_simulation_as_measured.json")["settings"]
halo = J("e06", "halo_diagnosis.json")
fit = J("e07", "fit.json")
chk = J("e07", "check.json")
ro = J("e07", "readout.json")["cases"]
tg = J("e07", "targets.json")

f2 = lambda v: f"{v:.2f}"
ba = lambda r: f2(r["object_balanced_accuracy"])
case = lambda name, ch: f2(ro[name][ch]["PM"]["balanced_accuracy"])
p = fit["fitted"]
held_fit = sum(v["loss"]["total"] for v in chk["cameras"]["fitted"].values())
held_ng = sum(v["loss"]["total"] for v in chk["cameras"]["fitted without a glow"].values())
v = {
    "chance6": "0.17",
    "e05_std": f2(e05["settings"]["standard"]["PM"]["balanced_accuracy"]),
    "e05_trees": f2(e05["settings"]["standard"]["PM_boosted_trees"]["balanced_accuracy"]),
    "n_scans": str(e06["n_scans"]),
    "e06_r1": ba(e06["primary"][0]), "e06_r2": ba(e06["primary"][1]), "e06_all": ba(e06["primary"][2]),
    "e06_s1": f2(e06["primary"][0]["shuffled_mean"]), "e06_s2": f2(e06["primary"][1]["shuffled_mean"]),
    "e06_s3": f2(e06["primary"][2]["shuffled_mean"]),
    "twin0_r1": f2(e06["primary"][0]["twin"]["median"]), "twin0_r2": f2(e06["primary"][1]["twin"]["median"]),
    "twin0": "0.5",
    "e06c_r1": ba(e06c["primary"][0]), "e06c_r2": ba(e06c["primary"][1]),
    "w1": f"{e06c['beam_radius_px']['ch1']:.1f}", "w2": f"{e06c['beam_radius_px']['ch2']:.0f}",
    "w1_old": f"{e06['beam_radius_px']['ch1']:.1f}", "w2_old": f"{e06['beam_radius_px']['ch2']:.1f}",
    "room1": f2(tg["ch1"]["room_light"][1]), "room2": f2(tg["ch2"]["room_light"][1]),
    "snr1": f"{halo['ch1']['outer_ring_over_far_spread'][1]:.1f}", "snr2": f"{halo['ch2']['outer_ring_over_far_spread'][1]:.1f}",
    # notebook (ac): the fall of the brightness between two rings, real spots against the as-measured simulation
    "fall_from": "1.5", "fall_to": "3.4", "fall_real": "4", "fall_sim1": "23", "fall_sim2": "87",
    "asm_dark1": f2(asm["as measured, radius 3.3 px, dark room"]["PM"]["balanced_accuracy"]),
    "asm_dark2": f2(asm["as measured, radius 5 px, dark room"]["PM"]["balanced_accuracy"]),
    "asm_room1": f2(asm["as measured, radius 3.3 px, room light"]["PM"]["balanced_accuracy"]),
    "asm_room2": f2(asm["as measured, radius 5 px, room light"]["PM"]["balanced_accuracy"]),
    "g_pct": f"{100 * p['g']:.0f}",
    "exp_lo": f"{min(p['lo1'], p['lo2']):.0f}", "exp_hi": f"{round(max(p['lo1'] * p['hi1'], p['lo2'] * p['hi2']), -2):,.0f}",
    "noglow_ratio": f"{held_ng / held_fit:.1f}",
    "auc_before": f2(min(x["auc_real_against_simulated"] for x in chk["cameras"]["as measured"].values())),
    "auc_after1": f2(chk["cameras"]["fitted"]["ch1"]["auc_real_against_simulated"]),
    "auc_after2": f2(chk["cameras"]["fitted"]["ch2"]["auc_real_against_simulated"]),
    "twin_fit": f2(0.5 * (ro["fitted camera"]["ch1"]["twin"]["median"] + ro["fitted camera"]["ch2"]["twin"]["median"])),
    "c_fit1": case("fitted camera", "ch1"), "c_fit2": case("fitted camera", "ch2"),
    "c_dark1": case("room light off", "ch1"), "c_dark2": case("room light off", "ch2"),
    "c_br1": case("exposures bracketed (nothing clips)", "ch1"), "c_br2": case("exposures bracketed (nothing clips)", "ch2"),
    "c_both1": case("room light off, bracketed", "ch1"), "c_both2": case("room light off, bracketed", "ch2"),
    "c_two1": case("room light off, bracketed, two frames, no JPEG", "ch1"),
    "c_two2": case("room light off, bracketed, two frames, no JPEG", "ch2"),
    "c_quiet1": case("room light off, bracketed, two frames, no JPEG, quiet sensor", "ch1"),
    "c_quiet2": case("room light off, bracketed, two frames, no JPEG, quiet sensor", "ch2"),
}
v["fit_lo"] = "0.3"
v["fix_lo"] = f"{min(float(v['c_both1']), float(v['c_both2'])):.1f}"
v["fix_hi"] = f"{max(float(v['c_both1']), float(v['c_both2'])):.1f}"
# statements the note makes in words, checked against the numbers they rest on
assert abs(float(v["twin0_r1"]) - 0.5) < 0.06 and abs(float(v["twin0_r2"]) - 0.5) < 0.06
assert max(e06["primary"][0]["twin"]["share_of_twin_draws_at_or_below_real"],
           e06["primary"][1]["twin"]["share_of_twin_draws_at_or_below_real"]) < 0.01
assert 0.25 <= float(v["c_fit1"]) <= 0.35 and 0.2 <= float(v["c_fit2"]) <= 0.35
assert 5.5 < sum(x["loss"]["total"] for x in chk["cameras"]["as measured"].values()) / held_fit < 9      # "about a seventh"
t = open(os.path.join(here, "weekly_note_template.tex"), encoding="utf-8").read()
used = set(re.findall(r"<<(\w+)>>", t))
missing, unused = used - set(v), set(v) - used
assert not missing, missing
for k in used:
    t = t.replace(f"<<{k}>>", v[k])
assert "<<" not in t
with open(os.path.join(here, "weekly_note.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(t)
print("filled", len(used), "numbers;", "not used:", sorted(unused))
print({k: v[k] for k in sorted(used)})
