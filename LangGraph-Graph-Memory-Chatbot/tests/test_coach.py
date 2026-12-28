"""The ReAct loop and the coach's tools, with a scripted model and an in-memory store."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from coach import build_react_agent, describe_steps, study_tools


class FakeMemory:
    def __init__(self):
        self.answers = []

    def record_answer(self, user_id, topic, correct):
        self.answers.append((user_id, topic, correct))

    def study_progress(self, user_id):
        return []


def call(name, args, call_id):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def scripted(*replies):
    remaining = list(replies)
    return RunnableLambda(lambda _: remaining.pop(0))


def test_agent_alternates_reason_and_act_until_it_answers():
    memory = FakeMemory()
    model = scripted(
        call("get_progress", {}, "1"),
        call("record_answer", {"topic": "agents", "correct": True}, "2"),
        AIMessage("Correct!"),
    )
    agent = build_react_agent(model, study_tools(memory, None, "u1"))
    messages = agent.invoke({"messages": [HumanMessage("my answer")]})["messages"]

    assert messages[-1].text == "Correct!"
    assert memory.answers == [("u1", "agents", True)]
    log = describe_steps(messages)
    assert "Action 1: get_progress()" in log and "Action 2: record_answer" in log


def test_an_answer_is_recorded_only_once_per_turn():
    memory = FakeMemory()
    record = study_tools(memory, None, "u1")[-1]
    record.invoke({"topic": "a", "correct": True})
    record.invoke({"topic": "a", "correct": True})
    assert len(memory.answers) == 1


def test_model_cannot_choose_the_user():
    for tool in study_tools(FakeMemory(), None, "u1"):
        assert "user_id" not in tool.args
