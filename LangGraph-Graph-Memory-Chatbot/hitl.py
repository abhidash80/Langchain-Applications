"""Human-in-the-loop gates.

`interrupt(payload)` pauses the graph and saves it in the checkpointer. Running the graph again
with `Command(resume=answer)` restarts the *same node from its first line*, and this time
`interrupt` returns the answer. So a gate must not do anything with side effects, or call a
model, before it interrupts. Never wrap `interrupt` in try/except: it pauses by raising.
"""

from typing import Any

from langgraph.types import interrupt


def approve_research(state: dict[str, Any]) -> dict[str, Any]:
    """Ask before anything is sent to outside search services."""
    if not state["review_research"]:
        return {"next_actor": "researcher"}

    answer = interrupt({"kind": "research", "task": state["task"]})

    if answer["approve"]:
        task = answer.get("task", "").strip() or state["task"]
        return {"next_actor": "researcher", "task": task}
    declined = {
        "actor": "researcher",
        "task": state["task"],
        "result": "The user declined research. Answer from what you know and say it was not looked up.",
    }
    # Recording it as the researcher's turn stops the supervisor asking again.
    return {"next_actor": "supervisor", "trace": [*state["trace"], declined]}


def save_memory(state: dict[str, Any], memory) -> dict[str, Any]:
    """Save the curator's proposed facts, after the user has chosen which ones."""
    facts = state["proposed"]
    if not facts:
        return {}
    if state["review_memory"]:
        answer = interrupt({"kind": "memory", "facts": facts})
        keep = set(answer["keep"])
        facts = [fact for position, fact in enumerate(facts) if position in keep]
    try:
        memory.remember(state["user_id"], facts)
    except Exception as error:
        return {"memory_error": str(error)}
    return {"learned": facts}
