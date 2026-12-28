"""Streamlit chat UI for the stateful multi-actor LangGraph chatbot."""

import logging
import uuid
from typing import Any

import streamlit as st
from groq import Groq
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.neo4j import Neo4jSaver

from agent import build_graph, turn_input
from config import PREFERRED_MODELS, Settings, load_settings
from memory import GraphMemory
from rag import STARTER_URLS, Library

logging.basicConfig(format="%(asctime)s %(name)s %(message)s")
logging.getLogger("rag").setLevel(logging.INFO)  # ingestion and search timings

st.set_page_config(page_title="Graph memory chatbot", page_icon=":material/hub:", layout="wide")


@st.cache_resource(show_spinner="Connecting to Neo4j")
def get_memory(_settings: Settings) -> GraphMemory:
    return GraphMemory(
        _settings.neo4j_uri,
        _settings.neo4j_username,
        _settings.neo4j_password,
        _settings.neo4j_database,
    )


@st.cache_resource(show_spinner=False)
def get_checkpointer(_memory: GraphMemory) -> Neo4jSaver:
    saver = Neo4jSaver(_memory.driver)
    saver.setup()
    return saver


@st.cache_resource(show_spinner="Loading the embedding model")
def get_library(_memory: GraphMemory) -> Library:
    return Library(_memory.driver, _memory.database)


def thread_config(user_id: str, chat_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"{user_id}:{chat_id}"}}


@st.cache_data(ttl=300, show_spinner=False)
def available_models(_api_key: str) -> list[str]:
    try:
        live = {model.id for model in Groq(api_key=_api_key).models.list().data}
    except Exception:
        return PREFERRED_MODELS
    return [model for model in PREFERRED_MODELS if model in live] or PREFERRED_MODELS


def open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def new_chat() -> None:
    st.session_state.chat_id = uuid.uuid4().hex


def show_step(step: dict[str, str]) -> None:
    with st.status(f"{step['actor'].title()}: {step['task']}", state="complete", type="compact"):
        if step["actor"] == "librarian":
            st.text(step["result"])  # raw page text, so it is not rendered as Markdown
        else:
            st.markdown(step["result"])


def show_memory_graph(facts: list[dict[str, str]]) -> None:
    if not facts:
        st.info("Nothing remembered yet. Tell the bot something about yourself in the chat.")
        return

    def quote(text: str) -> str:
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'

    edges = "\n".join(
        f"{quote(f['subject'])} -> {quote(f['object'])} [label={quote(f['relation'])}];"
        for f in facts
    )
    st.graphviz_chart(
        "digraph { rankdir=LR; node [shape=box, style=rounded]; " + edges + " }",
        width="stretch",
        alt="Knowledge graph of remembered facts, listed in the table below",
    )
    st.dataframe(facts, hide_index=True, alt="Remembered facts")


def show_library(library: Library) -> None:
    st.caption("Web pages the librarian can search. The library is shared by all profiles.")
    with st.form("add_page", clear_on_submit=True):
        url = st.text_input("Web page address", placeholder="https://")
        add = st.form_submit_button("Add page", icon=":material/add:")
    urls = [url] if add and url.strip() else []

    documents = library.documents()
    if not documents and st.button("Add the three starter articles on LLM agents and prompting"):
        urls = STARTER_URLS
    if urls:
        try:
            with st.spinner("Reading and indexing"):
                written = [library.add_url(address) for address in urls]
        except Exception as error:
            st.error(f"Could not add the page: {error}", icon=":material/error:")
        else:
            if not any(written):
                st.info("That page is already up to date.")
            else:
                st.rerun()

    for document in documents:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"[{document['title']}]({document['url']}) · {document['chunks']} chunks")
            st.button(
                "Remove",
                key=f"remove_{document['url']}",
                type="tertiary",
                on_click=library.remove,
                args=(document["url"],),
            )


def run_turn(graph, state: dict[str, Any], config: dict[str, Any], steps, outcome: dict[str, Any]):
    """Yield the writer's text as it streams; show the other actors as they finish."""
    for mode, data in graph.stream(state, config, stream_mode=["messages", "updates"]):
        if mode == "messages":
            chunk, metadata = data
            if metadata["langgraph_node"] == "writer" and isinstance(chunk, AIMessageChunk):
                if chunk.text:
                    yield chunk.text
            continue
        for node, update in data.items():
            if node in ("librarian", "researcher", "planner"):
                with steps:
                    show_step(update["trace"][-1])
            elif node in ("supervisor", "curator"):
                outcome.update(update or {})


try:
    settings = load_settings()
    memory = get_memory(settings)
    checkpointer = get_checkpointer(memory)
    library = get_library(memory)
except Exception as error:
    st.error(
        "Could not start. Check the .env file, and that the Aura instance is running.",
        icon=":material/error:",
    )
    st.caption(str(error))
    st.stop()

st.session_state.setdefault("chat_id", uuid.uuid4().hex)

with st.sidebar:
    user_id = (
        st.text_input(
            "Profile",
            value="default",
            on_change=new_chat,
            help="Each profile has its own chats and memory. This is not a login.",
        ).strip()
        or "default"
    )
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)

    recent = memory.chats(user_id)
    if recent:
        st.caption("Recent")
        with st.container(gap=None):
            for chat in recent:
                label = chat["title"].replace("\n", " ")
                st.button(
                    f"**{label}**" if chat["id"] == st.session_state.chat_id else label,
                    key=f"chat_{chat['id']}",
                    type="tertiary",
                    wrap=False,
                    on_click=open_chat,
                    args=(chat["id"],),
                )

    st.divider()
    model = st.selectbox("Model", available_models(settings.groq_api_key))
    temperature = st.slider("Creativity", 0.0, 1.0, 0.3, 0.1)
    research = st.toggle(
        "Research tools",
        value=True,
        help="Lets the researcher use Wikipedia, ArXiv and, with a Tavily key, web search.",
    )
    with st.popover("Forget me", icon=":material/delete:"):
        st.write(f"Permanently deletes all chats and memory for profile **{user_id}**.")
        if st.button("Delete permanently", type="primary"):
            for chat in memory.chats(user_id, limit=10_000):
                checkpointer.delete_thread(thread_config(user_id, chat["id"])["configurable"]["thread_id"])
            memory.forget_user(user_id)
            new_chat()
            st.rerun()

st.title("Graph memory chatbot")
view = st.segmented_control(
    "View", ["Chat", "Library", "Memory graph", "Agents and state"], default="Chat", label_visibility="collapsed"
)

if view == "Library":
    show_library(library)
    st.stop()

if view == "Memory graph":
    show_memory_graph(memory.facts(user_id, limit=100))
    st.stop()

chat_id = st.session_state.chat_id
config = thread_config(user_id, chat_id)
graph = build_graph(settings, memory, checkpointer, library, model, temperature, research)
snapshot = graph.get_state(config)
history = snapshot.values.get("messages", [])

if view == "Agents and state":
    st.markdown(f"```mermaid\n{graph.get_graph().draw_mermaid()}\n```")
    st.subheader("State of this chat")
    if not history:
        st.info("This chat has no saved state yet.")
    else:
        st.json(
            {
                "thread_id": config["configurable"]["thread_id"],
                "messages": len(history),
                "last_facts_recalled": snapshot.values.get("facts", []),
                "last_specialists": [t["actor"] for t in snapshot.values.get("trace", [])],
                "checkpoints": len(list(graph.get_state_history(config))),
            }
        )
    st.stop()

for message in history:
    with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
        for step in message.additional_kwargs.get("trace", []):
            show_step(step)
        st.markdown(message.text)
        if used := message.additional_kwargs.get("model"):
            st.caption(f"Model: {used}")

if notice := st.session_state.pop("notice", None):
    st.caption(notice)

if question := st.chat_input("Message the chatbot", submit_mode="disable"):
    with st.chat_message("user"):
        st.markdown(question)

    outcome: dict[str, Any] = {}
    with st.chat_message("assistant"):
        steps = st.container()
        try:
            memory.touch_chat(user_id, chat_id, question)
            state = turn_input(user_id, question)
            st.write_stream(run_turn(graph, state, config, steps, outcome))
        except Exception as error:
            st.error("The reply failed. Try again or pick another model.", icon=":material/error:")
            st.caption(str(error))
            st.stop()

    if outcome.get("route_error"):
        st.session_state.notice = f"Routing failed, so no specialist ran: {outcome['route_error'][:200]}"
    elif outcome.get("memory_error"):
        st.session_state.notice = f"Could not update memory: {outcome['memory_error']}"
    elif outcome.get("learned"):
        learned = "; ".join(
            f"{f['subject']} {f['relation']} {f['object']}" for f in outcome["learned"]
        )
        st.session_state.notice = f":material/bookmark_added: Remembered: {learned}"
    st.rerun()
