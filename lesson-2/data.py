"""Corpus paths + eval question loaders.

Source-of-truth question file: `lesson-2/questions.txt`. It contains two fenced
markdown blocks (`# open.txt`, `# closed.txt`); each entry is a `**N. ...**`
line followed by `**Answer:** ...`. Closed answers are deterministic strings
(numbers, percentages, exact terms); open answers are paragraph-form and judged
by an LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

LESSON_DIR = Path(__file__).resolve().parent
PDFS_DIR = LESSON_DIR / "pdfs"
QUESTIONS_FILE = LESSON_DIR / "questions.txt"

MCP_PDFS: list[Path] = [
    PDFS_DIR / "MCP-landscape-security-threats.pdf",
    PDFS_DIR / "State-of-MCP-in-Software-2026_FINAL.pdf",
    PDFS_DIR / "The-Complete-Guide-to-Building-Skill-for-Claude.pdf",
]


@dataclass
class Question:
    n: int
    kind: str        # "closed" | "open"
    question: str
    answer: str      # gold answer (strict for closed, reference paragraph for open)


_BLOCK_RE = re.compile(r"```text\s*\n(.*?)\n```", re.S)
_ITEM_RE = re.compile(
    r"\*\*(\d+)\.\s*(.+?)\*\*\s*\n\*\*Answer:\*\*\s*(.+?)(?=\n\*\*\d+\.|\Z)",
    re.S,
)


def _parse_block(text: str, kind: str) -> list[Question]:
    items: list[Question] = []
    for m in _ITEM_RE.finditer(text):
        n = int(m.group(1))
        q = m.group(2).strip()
        a = m.group(3).strip()
        items.append(Question(n=n, kind=kind, question=q, answer=a))
    return items


def load_questions(path: Path = QUESTIONS_FILE) -> tuple[list[Question], list[Question]]:
    """Returns (closed, open). Closed = APE train; open = APE test."""
    raw = path.read_text()
    blocks = _BLOCK_RE.findall(raw)
    if len(blocks) < 2:
        raise ValueError(f"expected 2 fenced ```text blocks in {path}, got {len(blocks)}")
    open_block, closed_block = None, None
    for b in blocks:
        head = b.lstrip().splitlines()[0].lower()
        if "open" in head:
            open_block = b
        elif "closed" in head:
            closed_block = b
    if open_block is None or closed_block is None:
        raise ValueError("missing 'open' or 'closed' header in questions.txt")
    return _parse_block(closed_block, "closed"), _parse_block(open_block, "open")


CLOSED, OPEN = load_questions() if QUESTIONS_FILE.exists() else ([], [])


if __name__ == "__main__":
    closed, open_ = load_questions()
    print(f"closed: {len(closed)}  open: {len(open_)}")
    for q in closed[:2]:
        print(f"  [closed {q.n}] {q.question[:60]}... -> {q.answer[:40]}")
    for q in open_[:2]:
        print(f"  [open   {q.n}] {q.question[:60]}... -> {q.answer[:40]}")
    print(f"PDFs exist: {[p.exists() for p in MCP_PDFS]}")
