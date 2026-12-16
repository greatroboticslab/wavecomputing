# The paper's Methods and Results

The draft lives in the lab's Overleaf project for the paper (file `paperv1.tex`, Scientific Reports class). This
folder builds that file and its figures from the result files of the experiments, so the paper, the weekly notes and
the lab notebook cannot drift apart.

| File | What it is |
|---|---|
| `methods_results_template.tex` | the text, with a placeholder for every number |
| `make_sections.py` | fills the numbers from `results/e01` to `results/e11` and checks the statements made in words; writes `methods_results.tex` |
| `paperv1_head.tex`, `make_overleaf.py` | the head of the Overleaf file (class, title, authors) and the script that joins it with the sections; writes `overleaf/paperv1.tex` |
| `make_paper_figs.py` | the seven figures at their printed size (7 inches wide, type of 9 to 10.5 points); writes `paper_figs/` |
| `paper_draft.tex` | a plain wrapper to compile the sections on their own |

```bash
python -P make_sections.py
python -P make_overleaf.py
python -P make_paper_figs.py            # needs the caches in data/e06, data/e07, data/e08 and data/e10
```

To change the text, edit the template (or the head), run the first two scripts and put `overleaf/paperv1.tex` into
the Overleaf project. Nothing is measured in this folder.

## The example photographs in two figures

In the paper, the tissue figure (`fig6_tissue_spots`) and the same-place figure (`fig7_same_place`) carry small
example photographs: a red laser pointer on a zucchini leaf, on an orange and on a sweet potato. They come from the
lab's private data hub and are examples only; no curve is fitted to them. Those photographs are not in this
repository, and the two figures here are drawn without them. The version with photographs is made with

```bash
python -P make_paper_figs.py --insets <private list of photographs> --hub <the data hub's folder> --out <a folder outside this repository>
```

The script refuses to write such figures into the repository.
