"""Assemble notebook.ipynb from notebook_src/ .md and .py files.

File naming: NN_slug.md → markdown cell, NN_slug.py → code cell.
Sorted by filename. Run from repo root:
    uv run python lesson-3/tools/build_notebook.py
"""
import sys
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
LESSON = HERE.parent
SRC = LESSON / "notebook_src"
sys.path.insert(0, str(LESSON))

cells = []
for f in sorted(SRC.iterdir()):
    if f.suffix == ".md":
        cells.append(nbf.v4.new_markdown_cell(f.read_text()))
    elif f.suffix == ".py":
        cells.append(nbf.v4.new_code_cell(f.read_text()))

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
out = LESSON / "notebook.ipynb"
nbf.write(nb, out)
print(f"wrote {out}  ({len(cells)} cells)")
