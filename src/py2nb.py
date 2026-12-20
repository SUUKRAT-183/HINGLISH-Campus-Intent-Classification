"""Convert a '# %%' percent-format script into an .ipynb (so notebooks are written as plain text, then executed)."""
import sys, nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

src, dst = sys.argv[1], sys.argv[2]
cells, cur, kind = [], [], None
def flush():
    if kind is None: return
    text = "\n".join(cur).strip("\n")
    if not text: return
    if kind == "md":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n"))
        cells.append(new_markdown_cell(text))
    else:
        cells.append(new_code_cell(text))
for line in open(src, encoding="utf-8").read().split("\n"):
    if line.startswith("# %%"):
        flush(); cur = []; kind = "md" if "[markdown]" in line else "code"
    else:
        cur.append(line)
flush()
nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbformat.write(nb, dst)
print(dst, len(cells), "cells")
