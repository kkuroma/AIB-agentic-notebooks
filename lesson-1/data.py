"""Acme Corp knowledge base + evaluation questions for Lesson 1.

Single source of truth for FACTS and EVAL_QUESTIONS. Scripts import from here;
the final notebook inlines this module's contents into one cell.

Design notes
------------
- ~15 prose facts about a fictional company "Acme Corp" and its people/products.
- People are deliberately silly food-pun names ("John Pork", "Chris P. Bacon",
  …). Beyond engagement, this also tests whether the 1B model's retrieval and
  reasoning are sensitive to tokenization weirdness on uncommon names.
- Mixed fictional people/products and real institutions (MIT, University of
  Tokyo, Royal College of Art, Barcelona). The *linking* relationships are
  fictional, so the 1B model cannot solve the multi-hop questions from
  parametric memory alone.
- Two people share first name "Chris" — a deliberate retrieval ambiguity so
  k > 1 lookups matter.
- 3 distractor facts that are plausible but not the answer to any eval
  question (Acme's tagline, founding year, coffee sourcing).

EVAL_QUESTIONS
--------------
10 questions: 2 one-hop, 5 two-hop, 3 three-hop. Each has a `gold` substring
that must appear in the agent's final answer for a hit.
"""
from __future__ import annotations

FACTS: list[str] = [
    # --- Acme Corp core (distractors + anchors) ---
    "Acme Corp is a software company founded in 2014, headquartered in Cambridge, Massachusetts.",
    "Acme Corp's official tagline is 'Bricks for the modern web'.",
    "Acme Corp has three main products: BrewBot, LedgerLite, and Pixelrain.",

    # --- People (two Chrises — ambiguity) ---
    "The CEO of Acme Corp is Patty Melt, who has led the company since 2019.",
    "Patty Melt earned her PhD in computer science from MIT in 2011.",
    "The CTO of Acme Corp is John Pork, who previously worked at a robotics lab in Tokyo.",
    "John Pork graduated from the University of Tokyo in 2008.",
    "The head of design at Acme Corp is Chris P. Bacon, based in the Barcelona office.",
    "Chris P. Bacon studied industrial design at the Royal College of Art in London.",

    # --- Products → people ---
    "BrewBot is a coffee-ordering assistant and its product lead is Steve Beef.",
    "LedgerLite is a small-business accounting tool and its product lead is Frank Furter.",
    "Pixelrain is an image-generation toolkit and its product lead is Patty Melt herself.",

    # --- Distractor / soft links (Chris Spinach gives us the second 'Chris') ---
    "Steve Beef joined Acme Corp in 2020 after five years at a fintech startup in Mumbai.",
    "Frank Furter previously founded a bookkeeping app called LedgerZero in 2016.",
    "Acme Corp's office snacks are organised by Chris Spinach, who runs the Cambridge pantry.",
]

EVAL_QUESTIONS: list[dict] = [
    # --- 1-hop ---
    {
        "q": "Who is the CEO of Acme Corp?",
        "gold": "Patty Melt",
        "hops": 1,
    },
    {
        "q": "What year was Acme Corp founded?",
        "gold": "2014",
        "hops": 1,
    },
    # --- 2-hop ---
    {
        "q": "Where did the CEO of Acme Corp get her PhD?",
        "gold": "MIT",
        "hops": 2,
    },
    {
        "q": "Which city was the CTO of Acme Corp working in before joining the company?",
        "gold": "Tokyo",
        "hops": 2,
    },
    {
        "q": "Who leads the product that handles coffee orders at Acme Corp?",
        "gold": "Steve Beef",
        "hops": 2,
    },
    {
        "q": "In what city is the head of design at Acme Corp based?",
        "gold": "Barcelona",
        "hops": 2,
    },
    {
        "q": "What university did the CTO of Acme Corp attend?",
        "gold": "University of Tokyo",
        "hops": 2,
    },
    # --- 3-hop ---
    {
        "q": "What is the name of the image-generation toolkit led by the person who got her PhD from MIT?",
        "gold": "Pixelrain",
        "hops": 3,
    },
    {
        "q": "What first name is shared by the head of design at Acme Corp and the person who runs the Cambridge pantry?",
        "gold": "Chris",
        "hops": 3,
    },
    {
        "q": "What is the alma mater of the product lead who is also the CEO of Acme Corp?",
        "gold": "MIT",
        "hops": 3,
    },
]


def summary() -> str:
    hops = [q["hops"] for q in EVAL_QUESTIONS]
    return (
        f"FACTS: {len(FACTS)} prose sentences\n"
        f"EVAL_QUESTIONS: {len(EVAL_QUESTIONS)} total "
        f"({hops.count(1)} 1-hop, {hops.count(2)} 2-hop, {hops.count(3)} 3-hop)"
    )


if __name__ == "__main__":
    print(summary())
    print()
    for i, f in enumerate(FACTS):
        print(f"  [{i:2d}] {f}")
    print()
    for q in EVAL_QUESTIONS:
        print(f"  {q['hops']}-hop: {q['q']}\n         gold: {q['gold']}")
