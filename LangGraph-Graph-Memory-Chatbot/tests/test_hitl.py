"""Pause and resume, using a small graph, an in-memory checkpointer and no model."""

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from typing_extensions import TypedDict

from hitl import approve_research, save_memory

FACTS = [{"object": "Pune"}, {"object": "tea"}]


class State(TypedDict):
    user_id: str
    task: str
    next_actor: str
    trace: list
    proposed: list
    learned: list
    review_research: bool
    review_memory: bool
    memory_error: str


class FakeMemory:
    def __init__(self):
        self.saved: list[Any] = []

    def remember(self, user_id, facts):
        self.saved.append(facts)


def run(node, **values):
    builder = StateGraph(State)
    builder.add_node("gate", node)
    builder.add_edge(START, "gate")
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    state = {"user_id": "u", "task": "find x", "trace": [], "proposed": FACTS,
             "review_research": True, "review_memory": True, **values}
    graph.invoke(state, config)
    return graph, config


def test_memory_is_not_written_until_the_user_answers():
    memory = FakeMemory()
    graph, config = run(lambda s: save_memory(s, memory))
    assert graph.get_state(config).interrupts[0].value["kind"] == "memory"
    assert memory.saved == []

    result = graph.invoke(Command(resume={"keep": [1]}), config)
    assert memory.saved == [[FACTS[1]]]
    assert result["learned"] == [FACTS[1]]


def test_no_pause_when_review_is_off():
    memory = FakeMemory()
    graph, config = run(lambda s: save_memory(s, memory), review_memory=False)
    assert not graph.get_state(config).interrupts
    assert memory.saved == [FACTS]


def test_research_can_be_reworded():
    graph, config = run(approve_research)
    result = graph.invoke(Command(resume={"approve": True, "task": "find y"}), config)
    assert (result["next_actor"], result["task"]) == ("researcher", "find y")


def test_research_can_be_skipped():
    graph, config = run(approve_research)
    result = graph.invoke(Command(resume={"approve": False}), config)
    assert result["next_actor"] == "supervisor"
    assert result["trace"][-1]["actor"] == "researcher"
