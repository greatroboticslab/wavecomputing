"""Build the file for the paper's Overleaf project (Scientific Reports class, wlscirep): paperv1_head.tex, then the
filled Methods and Results with unnumbered headings, then the end of the document.

    python -P make_sections.py      (first: fills methods_results.tex)
    python -P make_overleaf.py      (writes overleaf/paperv1.tex; its figures are the files of paper_figs/, which
                                     sit in the folder figures/ of the Overleaf project)
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
head = open(os.path.join(here, "paperv1_head.tex"), encoding="utf-8").read()
body = open(os.path.join(here, "methods_results.tex"), encoding="utf-8").read()
body = "\n".join(line for line in body.split("\n") if not line.startswith("%"))     # the body's own header comments
body = body.replace("\\section{", "\\section*{").replace("\\subsection{", "\\subsection*{")
assert body.count("\\section*{") == 2 and "\\section{" not in body and "\\subsection{" not in body
out = head.rstrip("\n") + "\n\n" + body.strip("\n") + "\n\n% \\section*{Discussion}\n\n\\end{document}\n"
assert all(ord(c) < 128 for c in out)
os.makedirs(os.path.join(here, "overleaf"), exist_ok=True)
with open(os.path.join(here, "overleaf", "paperv1.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(out)
print(len(out), "characters,", out.count("\n"), "lines,", body.count("\\subsection*{"), "subsections")
