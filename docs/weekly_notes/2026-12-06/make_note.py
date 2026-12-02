"""Fill the weekly note of 6 December from the result files of E08, and copy its figures.

    python -P make_note.py        (run in this folder; writes weekly_note.tex and weekly_note_figs/)

Every number in the note comes from results/e08 (or, for the simulated materials' fall-off, from E07's cache of the
simulated objects through figures_e08.sim_profiles). Statements the note makes in words are checked against the numbers
they rest on.
"""
import json
import os
import re
import shutil
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..", "..", "..")
res = os.path.join(root, "results", "e08")
sys.path.insert(0, os.path.join(root, "experiments", "e08_hybrid_frames"))
import figures_e08 as fg  # noqa: E402

J = lambda name: json.load(open(os.path.join(res, name), encoding="utf-8"))
T, M, MK, R, PB = J("tell_apart.json")["lasers"], J("measurements.json"), J("make.json")["lasers"], J("readout.json"), J("pattern_by_distance.json")
f2 = lambda v: f"{v:.2f}"
mth = lambda v: f"${v:.2f}$"                                    # in math mode, so that a minus sign is a minus sign
CH = ("ch1", "ch2")
v = {"chance6": "0.17", "n_spots": str(M["spots"]["ch1"])}
assert M["spots"]["ch1"] == M["spots"]["ch2"]
for k, ch in enumerate(CH, 1):
    g = T[ch]["generated"]
    for name in ("A0", "A1", "A2", "A3"):
        v[f"{name.lower()}_{k}"] = f2(g[name]["rings"])
    v[f"x3_{k}"] = f2(g["A3"]["rings_and_ten_more"])
    v[f"pb_{k}"] = f2(g["A3"]["alone"]["ring brightness"])
    v[f"vr_{k}"] = f"{g['A3']['variance_in_a_ring_real_over_generated']['median_over_rings']:.1f}"
    v[f"fl_{k}"] = f2(T[ch]["floor_real_half_against_real_half"]["rings"]["mean"])
    v[f"tw_{k}"] = f2(R["generators"]["A3"][ch]["twin"]["median"])
    v[f"ro_{k}"] = f2(R["generators"]["A3"][ch]["PM"]["balanced_accuracy"])
    v[f"hv_{k}"] = f2(M["stack"][ch]["halves_rms_log10_1_to_6_w"])
    v[f"fall_{k}"] = f"{M['stack'][ch]['fall_1p5_to_3p4_w']:.1f}"
    for b, key in zip("abc", ("1.5-3.5", "3.5-6.0", "6.0-9.0")):
        d = PB["lasers"][ch]
        real, lens, obj = d["real"][key], d["hybrid_lens"][key]["slope"], d["hybrid_object"][key]["slope"]
        v[f"m{k}{b}"], v[f"m{k}{b}_lo"], v[f"m{k}{b}_hi"] = mth(real["slope"]), mth(real["ci95"][0]), mth(real["ci95"][1])
        v[f"l{k}{b}"], v[f"o{k}{b}"] = mth(lens), mth(obj)
        # "the real spots give what hybrids with a glow made in the lens give, and the value of a glow on the object
        # lies outside the real interval"
        assert real["ci95"][0] - 0.005 <= lens <= real["ci95"][1] + 0.005, (ch, key)
        assert obj > real["ci95"][1], (ch, key)
    # "closer, not almost identical"; the real results inside the range of the simulated sets
    assert g["A3"]["rings"] < g["A0"]["rings"] - 0.05 and g["A3"]["rings"] > 0.65
    assert g["A1"]["rings"] < g["A0"]["rings"] and g["A2"]["rings"] < g["A1"]["rings"] and g["A3"]["rings"] > g["A2"]["rings"] - 0.01
    tw = R["generators"]["A3"][ch]["twin"]
    assert tw["p05"] <= R["real_values"][ch] <= tw["p95"]
ex = [MK[ch]["A1"]["exposure_times_over_quartiles"] for ch in CH]
v["e_lo"] = f"{min(e[0] for e in ex):.0f}"
v["e_hi"] = f"{round(max(e[4] for e in ex), -2):,.0f}"
v["sb_1"] = f"{np.mean([M['colour'][ch]['all']['blue_slope'] for ch in CH]):.1f}"
assert all(abs(M["colour"][ch]["all"]["green_slope"]) < 0.05 for ch in CH)             # "the green one hardly at all"
falls = [float(np.interp(1.5, m, p) / np.interp(3.4, m, p)) for ch in CH for m, p in fg.sim_profiles(os.path.join(root, "data", "e07"), ch).values()]
v["sim_lo"], v["sim_hi"] = f"{min(falls):.0f}", f"{round(max(falls), -1):.0f}"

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
for name in ("fig1_real_and_hybrid_spots.png", "fig2_measured_spot_shape.png", "fig3_real_against_generated.png", "fig4_readout_on_hybrids.png"):
    shutil.copyfile(os.path.join(res, "figs", name), os.path.join(figs, "e08_" + name))
print("filled", len(used), "numbers; not used:", sorted(unused))
print({k: v[k] for k in sorted(used)})
