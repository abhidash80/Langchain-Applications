"""Run one scenario per feature so there is something to inspect in LangSmith.

    python trace_tests.py

Uses real services (about 25 model requests) and a throwaway profile, which is deleted at the
end. The traces stay in LangSmith, tagged "trace-test". Each run gets an "expected_actor" score.
"""

import sys
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langsmith import Client

import observability
from agent import build_graph, turn_input
from config import PREFERRED_MODELS, load_settings
from memory import GraphMemory
from rag import Library

USER = "_trace_test"
# (name, chat, message, node that should run)
SCENARIOS = [
    ("memory", "a", "I live in Pune and I am learning LangGraph.", "save_memory"),
    ("library_rag", "b", "According to my library, what are the types of agent memory?", "librarian"),
    ("research_with_approval", "c", "Search the web for the latest LangGraph release.", "researcher"),
    ("planner", "d", "Plan a three step schedule to learn Cypher.", "planner"),
    ("react_coach", "e", "Quiz me on LLM agents.", "coach"),
]


def approve(request: dict[str, Any]) -> dict[str, Any]:
    if request["kind"] == "research":
        return {"approve": True, "task": request["task"]}
    return {"keep": list(range(len(request["facts"])))}


def main() -> int:
    settings = load_settings()
    if not observability.enabled():
        print("Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env first.", file=sys.stderr)
        return 1
    memory = GraphMemory(
        settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password, settings.neo4j_database
    )
    graph = build_graph(
        settings, memory, InMemorySaver(), Library(memory.driver, memory.database),
        PREFERRED_MODELS[0], temperature=0.3, research=True,
    )
    failures = 0
    try:
        for name, chat, message, expected in SCENARIOS:
            ran: list[str] = []
            payload: Any = turn_input(USER, message, review_research=True, review_memory=True)
            run_ids = []
            try:
                while payload is not None:
                    config = observability.run_config(USER, chat, name, tags=["trace-test"])
                    run_ids.append(config["run_id"])
                    for update in graph.stream(payload, config):
                        ran += [node for node in update if node != "__interrupt__"]
                    paused = graph.get_state(config).interrupts
                    payload = Command(resume=approve(paused[0].value)) if paused else None
                passed = expected in ran
                print(f"{'pass' if passed else 'FAIL'}  {name}: {' > '.join(ran)}")
            except Exception as error:
                passed = False
                print(f"FAIL  {name}: {error}")
            failures += not passed
            observability.send_feedback(run_ids[-1], "expected_actor", float(passed), expected)
    finally:
        memory.forget_user(USER)
        memory.close()
        client = Client()
        client.flush()
    print(f"\nOpen the '{observability.project()}' project in LangSmith and filter by tag trace-test.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
