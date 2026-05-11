"""§4 — Graphviz trajectory visualization.

Loads pickled trajectories from s03 and renders them as Digraphs. Writes two
SVGs (success + failure) to artifacts/figures/. The same `visualize_trajectory`
function is what the notebook will call to display inline.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import graphviz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scripts.common import ARTIFACTS, FIGURES, ensure_dirs  # noqa: E402

KIND_STYLE: dict[str, dict[str, str]] = {
    "user_q":      {"fillcolor": "#cfe2ff", "shape": "box",    "style": "filled,bold"},
    "thought":     {"fillcolor": "#f2f2f2", "shape": "note",   "style": "filled"},
    "action":      {"fillcolor": "#ffe5b4", "shape": "cds",    "style": "filled"},
    "observation": {"fillcolor": "#cdeccf", "shape": "folder", "style": "filled"},
    "final":       {"fillcolor": "#222222", "shape": "box",    "style": "filled,bold",
                    "fontcolor": "white"},
}


def _truncate(text: str, n: int = 70) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def visualize_trajectory(trajectory: list[dict], title: str = "") -> graphviz.Digraph:
    g = graphviz.Digraph(format="svg")
    g.attr(rankdir="TB", bgcolor="white", fontname="Helvetica")
    g.attr("node", fontname="Helvetica", fontsize="10")
    g.attr("edge", fontname="Helvetica", fontsize="9", color="#888888")
    if title:
        g.attr(label=title, labelloc="t", fontsize="12")

    for i, node in enumerate(trajectory):
        kind = node["kind"]
        content = _truncate(node["content"])
        label = f"{kind.upper()}\\n{content}"
        style = KIND_STYLE.get(kind, {})
        g.node(f"n{i}", label=label, **style)
        if i > 0:
            g.edge(f"n{i-1}", f"n{i}", label=f"step {node.get('step', '')}")
    return g


def main(model=None, tok=None):
    ensure_dirs()
    traj_path = ARTIFACTS / "trajectories.pkl"
    if not traj_path.exists():
        raise SystemExit("Run scripts.s03_chatagent first to populate trajectories.pkl")
    with open(traj_path, "rb") as f:
        d = pickle.load(f)

    success, failure = d["success"], d["failure"]
    renders = [
        (success, FIGURES / "s04_trajectory_success", "Successful 2-hop trajectory"),
        (failure, FIGURES / "s04_trajectory_failure", "A failing trajectory"),
    ]
    for record, out_base, title in renders:
        if record is None:
            print(f"  (skipping {out_base.name}: no record)")
            continue
        full_title = f"{title}\\nQ: {_truncate(record['q'], 80)}\\ngold={record['gold']!r}, pred={_truncate(record['pred'], 40)!r}"
        g = visualize_trajectory(record["trajectory"], title=full_title)
        g.render(str(out_base), cleanup=True)
        print(f"  rendered → {out_base}.svg ({len(record['trajectory'])} nodes)")


if __name__ == "__main__":
    main()
