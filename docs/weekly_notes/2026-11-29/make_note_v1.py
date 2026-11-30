"""First version of the weekly note of 29 November (kept for the record; make_note.py builds the rewritten one).
Fills its table from the result files (no number typed by hand).

    python -P make_note.py        (run in this folder)
"""
import json
import os

here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, "..", "..", "..", "results", "e03")
e03 = json.load(open(os.path.join(res, "summary.json"), encoding="utf-8"))
post = json.load(open(os.path.join(res, "posthoc_models.json"), encoding="utf-8"))
names = {"S": "scattering fit (method 2)", "SPK": "speckle $M$ (method 1)", "E02": "spot shape (E02)",
         "L": "the scanner's own laser features"}
cell = lambda acc, null: f"{acc:.2f} ({null:.2f})"
rows = []
for k, label in names.items():
    c = [label, cell(e03[k]["object_balanced_accuracy"], e03[k]["null_mean"])]
    for model in ("ridge", "boosted_trees", "random_forest"):
        r = next(x for x in post["results"] if x["features"] == k and x["model"] == model)
        c.append(cell(r["object_balanced_accuracy"], r["null_mean"]))
    rows.append(" & ".join(c) + r" \\")
best = max(post["results"], key=lambda x: x["object_balanced_accuracy"])
n_holm = sum(x["p_holm"] < 0.05 for x in post["results"])
table = ("\\begin{center}\n\\begin{tabular}{lcccc}\n\\toprule\n"
         "Features & logistic (20 Nov) & ridge & boosted trees & random forest\\\\\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}\\\\[3pt]\n{\\small balanced accuracy per object (same test with shuffled labels); "
         f"chance 0.20; {post['n_objects']} objects}}\n\\end{{center}}\n\n"
         f"\\noindent Of the {len(post['results'])} new tests, {n_holm} pass{'es' if n_holm == 1 else ''} a correction for "
         f"multiple testing; the best is {names[best['features']]} with {best['model'].replace('_', ' ')} at "
         f"{best['object_balanced_accuracy']:.2f} (shuffled {best['null_mean']:.2f}, $P={best['p_one_sided']:.2f}$ before "
         f"the correction, {best['p_holm']:.2f} after).\n")
t = open(os.path.join(here, "weekly_note_template_v1.tex"), encoding="utf-8").read()
assert "%%TABLE%%" in t
with open(os.path.join(here, "weekly_note_v1.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(t.replace("%%TABLE%%", table))
print(table)
