"""Convert a '# %%' percent-format script into an .ipynb (notebooks are written as plain text, then executed).
A line '# %% [include] path' is replaced by the contents of that file (relative to the script), which carries its own '# %%' markers;
used so the DNN notebook contains the scratch implementation (src/dnn.py, src/optimizers.py) verbatim."""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def expand(path):
    lines = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if line.startswith("# %% [include]"):
            lines += expand(Path(path).parent / line.split("]", 1)[1].strip())
        else:
            lines.append(line)
    return lines


def chunks(path):
    """List of (kind, text) cells of a percent-format file (include lines expanded)."""
    out, cur, kind = [], [], None

    def flush():
        if kind is None:
            return
        text = "\n".join(cur).strip("\n")
        if not text:
            return
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n"))
        out.append((kind, text))

    for line in expand(path):
        if line.startswith("# %%"):
            flush(); cur = []; kind = "md" if "[markdown]" in line else "code"
        else:
            cur.append(line)
    flush()
    return out


def convert(src, dst):
    cells = [new_markdown_cell(t) if k == "md" else new_code_cell(t) for k, t in chunks(src)]
    nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbformat.write(nb, dst)
    return len(cells)


if __name__ == "__main__":
    print(sys.argv[2], convert(sys.argv[1], sys.argv[2]), "cells")
