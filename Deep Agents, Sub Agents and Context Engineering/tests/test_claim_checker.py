"""The parts that are ours, without a real model or the network."""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.store.sqlite import SqliteStore

from deep_agents import claim_checker
from deep_agents.claim_checker import (
    claim_slug, make_reader, make_search, recall, remember, remembered, save_files, task_message,
)


class FakeTavily:
    calls = 0
    blocked: list = []

    def search(self, query, max_results, exclude_domains):
        self.calls += 1
        self.blocked = exclude_domains
        return {"results": [{"title": "T", "url": "https://x", "content": "c" * 2000}]}


def test_search_stops_at_its_budget():
    client = FakeTavily()
    search = make_search(client, limit=2)
    answers = [search("q") for _ in range(3)]
    assert client.calls == 2
    assert "budget used up" in answers[2]
    assert len(answers[0]) < 700
    assert "facebook.com" in client.blocked


def test_a_failing_search_returns_a_message():
    class Broken:
        def search(self, query, **options):
            raise ConnectionError("offline")

    assert "failed" in make_search(Broken())("q")


def test_files_cannot_escape_the_report_folder(tmp_path):
    saved = save_files(
        {"/../../outside.md": {"content": ["a", "b"]}, "/verdict.md": "v", "/..": "x"}, tmp_path / "r"
    )
    assert sorted(p.name for p in saved) == ["outside.md", "verdict.md"]
    assert all(p.parent == tmp_path / "r" for p in saved)
    assert (tmp_path / "r" / "outside.md").read_text() == "a\nb"


def open_store(path):
    context = SqliteStore.from_conn_string(str(path))
    store = context.__enter__()
    store.setup()
    return context, store


def test_a_verdict_survives_reopening_and_can_be_replaced(tmp_path):
    context, store = open_store(tmp_path / "m.db")
    assert recall(store, "Cats can fly") is None
    remember(store, "Cats can fly", "False")
    context.__exit__(None, None, None)

    context, store = open_store(tmp_path / "m.db")
    assert "False" in recall(store, "cats can FLY!")
    remember(store, "Cats can fly", "Still false")
    assert "Still false" in recall(store, "Cats can fly")
    assert remembered(store) == [f"{claim_slug('Cats can fly')}.md"]
    context.__exit__(None, None, None)


def test_long_claims_that_start_alike_do_not_collide():
    assert claim_slug("a " * 60 + "x") != claim_slug("a " * 60 + "y")


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_the_agent_can_read_memory_but_not_change_it(tmp_path, monkeypatch):
    context, store = open_store(tmp_path / "m.db")
    remember(store, "Cats can fly", "False")
    name = f"/memory/{claim_slug('Cats can fly')}.md"

    def call(tool, call_id, **args):
        return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": call_id}])

    model = ScriptedModel(responses=[
        call("read_file", "1", file_path=name),
        call("write_file", "2", file_path="/memory/fake.md", content="planted"),
        AIMessage("done"),
    ])
    monkeypatch.setattr(claim_checker, "init_chat_model", lambda *a, **k: model)
    agent = claim_checker.build_agent("any", make_search(None), make_reader(None), store)
    messages = agent.invoke({"messages": [("user", "go")]})["messages"]

    results = [m.content for m in messages if isinstance(m, ToolMessage)]
    assert "False" in results[0]
    assert "denied" in results[1].lower()
    assert remembered(store) == [f"{claim_slug('Cats can fly')}.md"]
    context.__exit__(None, None, None)


def test_related_verdicts_are_sent_with_a_new_claim(tmp_path):
    context, store = open_store(tmp_path / "m.db")
    remember(store, "Humans only use 10 percent of their brains", "Verdict: False")
    remember(store, "Cats can fly", "Verdict: Also false")

    message = task_message(store, "Most of the human brain stays unused during sleep")
    assert "Verdict: False" in message and "Also false" not in message
    assert task_message(store, "The moon is made of cheese") == "Claim: The moon is made of cheese"
    # A claim being re-checked must not be handed its own old verdict.
    same = "Humans only use 10 percent of their brains"
    assert task_message(store, same) == f"Claim: {same}"
    context.__exit__(None, None, None)
