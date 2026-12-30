"""A deep agent that fact-checks a claim.

    uv run deep-agents "We only use 10% of our brains"    # answered from memory if seen before
    uv run deep-agents --fresh "..."                       # check it again
    uv run deep-agents --audience child "..."              # child or expert wording
    uv run deep-agents --sites who.int,nih.gov "..."       # search only these sites
    uv run deep-agents --list                              # claims remembered

The lead agent plans and judges. A researcher sub-agent does the searching. context.py sets up
what each of them sees. Only this code writes to memory; the agents may only read it.
"""

import argparse
import datetime as dt
import hashlib
import itertools
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from deepagents import FilesystemPermission, create_deep_agent
from dotenv import load_dotenv
from langchain.agents.middleware import TodoListMiddleware
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from tavily import TavilyClient

from deep_agents.context import (
    AUDIENCES, RULES, SKILLS, CheckContext, build_backend, compression, memory_backend, reader_context,
    researcher, rules_middleware,
)

PROJECT = Path(__file__).parents[2]
MEMORY_DB = PROJECT / "memory" / "claims.db"
# A deep agent's built-in tools alone take about 3,000 tokens a request, which does not fit
# Groq's free tier (about 7,000 input tokens a minute). Set MODEL in .env to use another model.
MODEL = "openai:gpt-4.1-mini"
MAX_SEARCHES = 6
MAX_PAGES = 3
WORKING_FOLDERS = ("/large_tool_results/", "/conversation_history/")
# User-posted content, which is not evidence.
BLOCKED_SITES = ["facebook.com", "reddit.com", "quora.com", "brainly.com", "x.com", "tiktok.com",
                 "instagram.com", "pinterest.com", "medium.com"]

INSTRUCTIONS = """You are the lead fact checker. Judge the claim the user gives you.

The message may include earlier verdicts on related claims. Treat them as leads to re-check, not
as proof. /memory/ holds all earlier verdicts.

1. Your first action is always write_todos, to plan the steps. Update it as you finish them.
2. Before researching, read every skill whose description matches the claim. Claims about
   health, numbers, quotes or history always have one.
3. You cannot search. Call task twice in the same turn with evidence-researcher: one for
   supporting evidence, one for contradicting evidence. It sees only your description, so include
   the claim, the side, and the guidance from the skill.
4. Save their findings with source URLs to /evidence_for.md and /evidence_against.md.
5. Write /verdict.md as the rules describe.
6. Reply with a short summary of the verdict.

Rely only on what the researcher returns. Never invent a source."""


def site_of(url: str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.")


def within(url: str, sites: tuple[str, ...] | list[str]) -> bool:
    host = site_of(url)
    return any(host == site or host.endswith(f".{site}") for site in sites)


def make_search(client: Any, limit: int = MAX_SEARCHES):
    """A web search tool that stops after `limit` calls in all, to protect quotas."""
    calls = itertools.count()  # safe when two researchers search at once

    def web_search(query: str, runtime: ToolRuntime = None) -> str:
        """Search the web. Returns titles, URLs and short extracts."""
        if next(calls) >= limit:
            return "Search budget used up. Report the evidence you have."
        run = runtime.context if runtime else None
        options = {"include_domains": list(run.sites)} if run and run.sites else {}
        try:
            results = client.search(
                query, max_results=4, exclude_domains=BLOCKED_SITES, **options
            )["results"]
        except Exception as error:
            return f"Search failed: {error}"
        return "\n\n".join(
            f"{r['title']}\n{r['url']}\n{r['content'][:600]}" for r in results
        ) or "No results."

    return web_search


def make_reader(client: Any, limit: int = MAX_PAGES):
    """A page reader. Its results are large, so they show context offloading."""
    calls = itertools.count()

    def read_page(url: str, runtime: ToolRuntime = None) -> str:
        """Read the full text of one web page from the search results."""
        run = runtime.context if runtime else None
        if within(url, BLOCKED_SITES) or (run and run.sites and not within(url, run.sites)):
            return "That site is not allowed."
        if next(calls) >= limit:
            return "Page budget used up. Use the search extracts."
        try:
            results = client.extract(urls=[url])["results"]
        except Exception as error:
            return f"Reading failed: {error}"
        return results[0]["raw_content"][:40_000] if results else "The page could not be read."

    return read_page


def claim_slug(claim: str) -> str:
    """A readable file name that is the same for the same claim, ignoring case and punctuation."""
    words = " ".join(re.findall(r"\w+", claim.lower()))
    return f"{words.replace(' ', '-')[:50]}-{hashlib.sha256(words.encode()).hexdigest()[:8]}"


def recall(store: BaseStore, claim: str) -> str | None:
    found = memory_backend(store).read(f"/{claim_slug(claim)}.md")
    return None if found.error else file_text(found.file_data)


def remember(store: BaseStore, claim: str, verdict: str) -> None:
    """Save a verdict, replacing an earlier one for the same claim."""
    memory, path = memory_backend(store), f"/{claim_slug(claim)}.md"
    if recall(store, claim) is not None:
        memory.delete(path)
    checked = f"Claim checked: {claim}\nDate: {dt.date.today().isoformat()}\n\n{verdict}"
    if error := memory.write(path, checked).error:
        raise RuntimeError(error)


def remembered(store: BaseStore) -> list[str]:
    return [entry["path"].lstrip("/") for entry in memory_backend(store).ls("/").entries or []]


# Words too common to show that two claims are about the same thing.
COMMON_WORDS = {"the", "and", "for", "are", "but", "not", "only", "you", "your", "their", "its",
                "that", "this", "with", "from", "have", "has", "most", "all", "was", "were", "than",
                "every", "during", "stays", "good", "bad", "can", "does", "per"}


def key_words(text: str) -> set[str]:
    words = (w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in COMMON_WORDS)
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words}  # brains -> brain


def related(store: BaseStore, claim: str, limit: int = 2) -> list[str]:
    """Earlier verdicts on other claims that share at least two key words with this one."""
    own, words = f"{claim_slug(claim)}.md", key_words(claim)
    scored = []
    for name in remembered(store):
        if name == own:
            continue
        text = file_text(memory_backend(store).read(f"/{name}").file_data)
        shared = len(words & key_words(text.partition("\n")[0].removeprefix("Claim checked:")))
        if shared >= 2:
            scored.append((shared, text[:1200]))
    return [text for _, text in sorted(scored, reverse=True)[:limit]]


def task_message(store: BaseStore, claim: str) -> str:
    """The claim, with related earlier verdicts. Models often skip looking for themselves."""
    earlier = related(store, claim)
    if not earlier:
        return f"Claim: {claim}"
    notes = "\n\n---\n\n".join(earlier)
    return f"Claim: {claim}\n\nEarlier verdicts on related claims (leads to re-check, not proof):\n\n{notes}"


def build_agent(model: str, search: Any, read_page: Any, store: BaseStore):
    llm = init_chat_model(model, temperature=0.1, max_retries=4)
    backend = build_backend(store)
    read_only = FilesystemPermission(
        operations=["write"], paths=["/memory/**", "/context/**"], mode="deny"
    )
    return create_deep_agent(
        model=llm,
        subagents=[researcher(llm, backend, [search, read_page])],  # isolation
        memory=[RULES],  # input context: always loaded
        skills=[SKILLS],  # input context: loaded when relevant
        context_schema=CheckContext,  # runtime context
        store=store,
        backend=backend,
        permissions=[read_only],
        system_prompt=INSTRUCTIONS,
        middleware=[
            TodoListMiddleware(),  # adds the write_todos planning tool
            reader_context,
            rules_middleware(backend),
            *compression(llm, backend),
        ],
    )


def file_text(data: Any) -> str:
    content = data["content"] if isinstance(data, dict) else data
    return "\n".join(content) if isinstance(content, list) else str(content)


def save_files(files: dict[str, Any], folder: Path) -> list[Path]:
    """Copy the agent's virtual files into `folder`. Only the file name is used, never its path.

    Offloaded tool results and summarized history are working files, so they are left out.
    """
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for virtual_path, data in files.items():
        if virtual_path.startswith(WORKING_FOLDERS):
            continue
        name = re.sub(r"[^\w.\-]", "_", virtual_path.replace("\\", "/").rsplit("/", 1)[-1])
        if not name.strip("._"):
            continue
        target = folder / name
        target.write_text(file_text(data), encoding="utf-8")
        saved.append(target)
    return saved


def describe(call: dict[str, Any]) -> str:
    args = call["args"]
    if call["name"] == "write_todos":
        return "\n  ".join(["plan:", *(f"[{t['status']}] {t['content']}" for t in args["todos"])])
    detail = args.get("query") or args.get("url") or args.get("file_path") or args.get("description", "")
    return f"{call['name']}: {str(detail)[:100]}"


def check(claim: str, store: BaseStore, run_context: CheckContext) -> tuple[str, dict[str, Any], int]:
    """Run the agent, printing each action. Returns the reply, its files and tokens used."""
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    agent = build_agent(
        os.getenv("MODEL") or MODEL, make_search(client), make_reader(client), store
    )
    usage = UsageMetadataCallbackHandler()  # counts sub-agents and summaries too
    state: dict[str, Any] = {}
    seen: set[str] = set()
    for namespace, values in agent.stream(
        {"messages": [{"role": "user", "content": task_message(store, claim)}]},
        {"recursion_limit": 60, "callbacks": [usage]},
        context=run_context,
        stream_mode="values",
        subgraphs=True,
    ):
        if not namespace:
            state = values
        for call in getattr(values["messages"][-1], "tool_calls", []):
            if call["id"] not in seen:
                seen.add(call["id"])
                print(("    researcher> " if namespace else "") + describe(call))
    tokens = sum(model["total_tokens"] for model in usage.usage_metadata.values())
    return state["messages"][-1].text, state.get("files", {}), tokens


def run(claim: str, store: BaseStore, fresh: bool, run_context: CheckContext) -> None:
    # A verdict worded or researched for special settings must not be replayed to everyone.
    standard = run_context == CheckContext()
    if standard and not fresh and (saved_verdict := recall(store, claim)):
        print(f"From memory (use --fresh to check again):\n\n{saved_verdict}")
        return

    load_dotenv(PROJECT / ".env", override=True)
    model = os.getenv("MODEL") or MODEL
    key = "GROQ_API_KEY" if model.startswith("groq:") else "OPENAI_API_KEY"
    missing = [k for k in (key, "TAVILY_API_KEY") if not os.getenv(k)]
    if missing:
        sys.exit(f"Add {', '.join(missing)} to {PROJECT / '.env'}")
    try:
        reply, files, tokens = check(claim, store, run_context)
    except Exception as error:
        sys.exit(f"The check failed: {str(error)[:400]}")

    saved = save_files(files, PROJECT / "reports" / claim_slug(claim))
    print(f"\n{reply}\n")
    for path in saved:
        print("saved", path.relative_to(PROJECT))
    if offloaded := sum(p.startswith(WORKING_FOLDERS[0]) for p in files):
        print(f"offloaded {offloaded} large tool result(s) out of the context")
    if any(p.startswith(WORKING_FOLDERS[1]) for p in files):
        print("the lead agent's older messages were summarized")
    verdict = next((p for p in saved if p.name == "verdict.md"), None)
    if not verdict:
        print("no verdict.md was written, so nothing was remembered")
    elif standard:
        remember(store, claim, verdict.read_text(encoding="utf-8"))
        print("remembered for next time")
    else:
        print("not remembered: this run used its own audience or sites")
    print(f"tokens used: {tokens:,}")


def read_arguments(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="deep-agents", description="Fact-check a claim.")
    parser.add_argument("claim", nargs="*", help="the claim to check")
    parser.add_argument("--fresh", action="store_true", help="check again, ignoring memory")
    parser.add_argument("--list", action="store_true", help="list remembered claims")
    parser.add_argument("--audience", choices=list(AUDIENCES), default="general")
    parser.add_argument("--sites", default="", help="comma-separated sites to search, e.g. who.int")
    return parser.parse_args(arguments)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # LangGraph warns when it serializes a sub-agent's runtime context. It is harmless.
    warnings.filterwarnings("ignore", message=r"(?s).*field_name='context'", category=UserWarning)
    args = read_arguments(sys.argv[1:])
    sites = tuple(s.strip().lower().removeprefix("www.") for s in args.sites.split(",") if s.strip())

    MEMORY_DB.parent.mkdir(exist_ok=True)
    with SqliteStore.from_conn_string(str(MEMORY_DB)) as store:
        store.setup()
        if args.list:
            print("\n".join(remembered(store)) or "Nothing remembered yet.")
            return
        claim = " ".join(args.claim).strip() or input("Claim to check: ").strip()
        if not claim:
            sys.exit("No claim given.")
        run(claim, store, args.fresh, CheckContext(args.audience, sites))
