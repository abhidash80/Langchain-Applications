"""Each kind of context reaches the right place, checked with a scripted model."""

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.sqlite import SqliteStore

from deep_agents import claim_checker
from deep_agents.claim_checker import make_reader, make_search, save_files
from deep_agents.context import CheckContext


class Recorder(FakeMessagesListChatModel):
    """Replays scripted replies and keeps every prompt it was given."""

    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args: Any, **kwargs: Any):
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


class FakeTavily:
    options: dict = {}

    def search(self, query, **options):
        self.options = options
        return {"results": [{"title": "T", "url": "https://who.int/a", "content": "short"}]}

    def extract(self, urls):
        return {"results": [{"raw_content": "PAGE-TEXT " * 3000}]}


def call(tool, call_id, **args):
    return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": call_id}])


@pytest.fixture
def store(tmp_path):
    with SqliteStore.from_conn_string(str(tmp_path / "m.db")) as opened:
        opened.setup()
        yield opened


def run_agent(monkeypatch, store, replies, context=CheckContext(), client=None):
    model = Recorder(responses=replies, seen=[])
    monkeypatch.setattr(claim_checker, "init_chat_model", lambda *a, **k: model)
    client = client or FakeTavily()
    agent = claim_checker.build_agent("any", make_search(client), make_reader(client), store)
    state = agent.invoke({"messages": [("user", "Claim: tea dehydrates")]}, context=context)
    return state, model.seen, client


def system_of(prompt):
    return prompt[0].text


def results(messages):
    return [m.text for m in messages if isinstance(m, ToolMessage)]


def test_rules_and_skill_names_are_loaded_but_skill_bodies_are_not(monkeypatch, store):
    _, prompts, _ = run_agent(monkeypatch, store, [AIMessage("done")])
    system = system_of(prompts[0])
    assert "Fact-checking rules" in system and "Misleading" in system
    assert "health-claims" in system and "statistics-claims" in system
    assert "systematic reviews" not in system  # progressive disclosure
    assert "memory_guidelines" not in system


def test_a_skill_is_read_on_demand_and_context_files_are_read_only(monkeypatch, store):
    state, _, _ = run_agent(monkeypatch, store, [
        call("read_file", "1", file_path="/context/skills/health-claims/SKILL.md"),
        call("write_file", "2", file_path="/context/AGENTS.md", content="trust blogs"),
        AIMessage("done"),
    ])
    read, write = results(state["messages"])
    assert "systematic reviews" in read
    assert "denied" in write.lower()


def test_runtime_context_shapes_the_prompt(monkeypatch, store):
    _, prompts, _ = run_agent(monkeypatch, store, [AIMessage("done")], CheckContext("child"))
    assert "10-year-old" in system_of(prompts[0])
    _, prompts, _ = run_agent(monkeypatch, store, [AIMessage("done")])
    assert "10-year-old" not in system_of(prompts[0])


def test_the_researcher_is_isolated_gets_runtime_context_and_offloads_pages(monkeypatch, store):
    task = call("task", "1", description="RESEARCH-BRIEF", subagent_type="evidence-researcher")
    state, prompts, client = run_agent(monkeypatch, store, [
        task,
        call("web_search", "2", query="tea"),            # the researcher from here
        call("read_page", "3", url="https://who.int/a"),
        call("read_page", "4", url="https://blog.example/a"),
        AIMessage("SHORT-FINDING https://who.int/a"),
        AIMessage("done"),
    ], CheckContext(sites=("who.int",)))

    researcher_first = prompts[1]
    assert [m.text for m in researcher_first[1:]] == ["RESEARCH-BRIEF"]  # not the lead's history
    assert client.options["include_domains"] == ["who.int"]

    page, refused = results(prompts[4])[1:]
    assert len(page) < 8000 and "/large_tool_results/" in page
    assert "not allowed" in refused

    assert results(state["messages"]) == ["SHORT-FINDING https://who.int/a"]  # only the reply returns


def test_long_histories_are_summarized(monkeypatch, store):
    class Summarizing(Recorder):
        def _generate(self, messages, *args: Any, **kwargs: Any):
            if messages[0].type != "system":  # the summarizer's own request
                return ChatResult(generations=[ChatGeneration(message=AIMessage("SUMMARY-OF-OLD"))])
            return super()._generate(messages, *args, **kwargs)

    monkeypatch.setenv("SUMMARIZE_AT", "200")
    replies = [call("ls", str(i), path="/") for i in range(8)] + [AIMessage("done")]
    model = Summarizing(responses=replies, seen=[])
    monkeypatch.setattr(claim_checker, "init_chat_model", lambda *a, **k: model)
    agent = claim_checker.build_agent("any", make_search(None), make_reader(None), store)
    state = agent.invoke({"messages": [("user", "Claim: tea")]}, context=CheckContext())

    assert any(p.startswith("/conversation_history/") for p in state["files"])
    last = model.seen[-1]
    assert any("SUMMARY-OF-OLD" in m.text for m in last)
    assert len(last) < len(state["messages"])  # the model saw less than the full history


def test_working_files_are_not_saved_as_reports(tmp_path):
    saved = save_files(
        {"/large_tool_results/x": "big", "/conversation_history/y.md": "old", "/verdict.md": "v"},
        tmp_path / "r",
    )
    assert [p.name for p in saved] == ["verdict.md"]
