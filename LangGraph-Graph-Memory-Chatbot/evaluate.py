"""Check retrieval quality against the starter articles. Uses no model API requests.

Run after changing chunking, models or thresholds:  python evaluate.py
"""

import sys

from config import load_settings
from memory import GraphMemory
from rag import Library

# (question, part of the URL that should be found, or None if nothing should be)
CASES = [
    ("What are the types of agent memory?", "agent"),
    ("How does an agent break a large task into subgoals?", "agent"),
    ("What is ReAct?", "agent"),
    ("How does chain-of-thought prompting work?", "prompt-engineering"),
    ("What is self-consistency sampling?", "prompt-engineering"),
    ("few-shot example selection", "prompt-engineering"),
    ("What is a jailbreak attack on LLMs?", "adv-attack"),
    ("How do token manipulation attacks work?", "adv-attack"),
    ("Universal adversarial triggers", "adv-attack"),
    ("who is Shah Rukh Khan?", None),
    ("best recipe for biryani", None),
    ("thanks, bye", None),
]


def main() -> int:
    s = load_settings()
    memory = GraphMemory(s.neo4j_uri, s.neo4j_username, s.neo4j_password, s.neo4j_database)
    library = Library(memory.driver, memory.database)
    ranks, rejected = [], []
    for question, expected in CASES:
        hits = library.search(question)
        best = f"{hits[0]['score']:6.2f}" if hits else "  none"
        if expected is None:
            rejected.append(not hits)
            ok = not hits
        else:
            rank = next((i + 1 for i, h in enumerate(hits) if expected in h["url"]), None)
            ranks.append(rank)
            ok = rank is not None
        print(f"{'pass' if ok else 'FAIL'}  best={best}  {question}")
    memory.close()

    hit_rate = sum(r is not None for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    rejection = sum(rejected) / len(rejected)
    print(f"\nhit rate={hit_rate:.2f}  mean reciprocal rank={mrr:.2f}  off-topic rejected={rejection:.2f}")
    return 0 if hit_rate >= 0.8 and rejection >= 0.8 else 1


if __name__ == "__main__":
    sys.exit(main())
