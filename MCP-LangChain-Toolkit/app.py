"""Streamlit travel and research assistant that reaches all its tools through MCP."""

import asyncio
import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent import HTTP_URL, MODELS, build_agent, discover

load_dotenv(Path(__file__).with_name(".env"), override=True)
st.set_page_config(page_title="MCP assistant", page_icon=":material/hub:", layout="wide")

SUGGESTIONS = [
    "What is new in the Model Context Protocol?",
    "Weather and air quality in Tokyo, and 50000 INR in yen",
    "Latest news about MSFT",
    "Research on sleep and memory, plus a video",
]


@st.cache_resource
def get_checkpointer() -> InMemorySaver:
    return InMemorySaver()  # conversations last until the app restarts


@st.cache_data(ttl=60, show_spinner="Asking the MCP server for its tools")
def tool_catalogue(transport: str) -> list[dict[str, str]]:
    return [{"tool": t.name, "description": t.description} for t in asyncio.run(discover(transport))]


def root_cause(error: BaseException) -> str:
    """MCP errors arrive wrapped in exception groups; show the one that matters."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return str(error)


def show_call(name: str, arguments: dict, result: str) -> None:
    with st.status(f"MCP tool: {name}", state="complete", type="compact"):
        st.json(arguments)
        st.text(result[:2000])


def show_message(message, results: dict[str, str]) -> None:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.text)
    elif isinstance(message, AIMessage) and (message.text or message.tool_calls):
        with st.chat_message("assistant"):
            for call in message.tool_calls:
                show_call(call["name"], call["args"], results.get(call["id"], ""))
            if message.text:
                st.markdown(message.text)


async def answer(question: str, transport: str, model: str, config: dict):
    """Yield the reply as it streams. Tool calls are drawn from the saved state afterwards."""
    tools = await discover(transport)
    agent = build_agent(tools, model, os.environ["GROQ_API_KEY"], get_checkpointer())
    async for chunk, _ in agent.astream(
        {"messages": [HumanMessage(question)]}, config, stream_mode="messages"
    ):
        if isinstance(chunk, AIMessageChunk) and chunk.text:
            yield chunk.text
        elif isinstance(chunk, ToolMessage):
            yield f"\n\n:gray[:material/build: used {chunk.name}]\n\n"


if not os.getenv("GROQ_API_KEY"):
    st.error("Add GROQ_API_KEY to the .env file in this folder.", icon=":material/error:")
    st.stop()

st.session_state.setdefault("thread_id", uuid.uuid4().hex)

with st.sidebar:
    if st.button("New chat", icon=":material/edit_square:", width="stretch"):
        st.session_state.thread_id = uuid.uuid4().hex
    transport = st.segmented_control(
        "MCP transport", ["stdio", "http"], default="stdio",
        help=f"http needs `python server.py --http` running, at {HTTP_URL}",
    ) or "stdio"
    model = st.selectbox("Model", MODELS)
    st.subheader("Tools from the server")
    try:
        for entry in tool_catalogue(transport):
            with st.expander(entry["tool"]):
                st.caption(entry["description"])
        connected = True
    except Exception as error:
        connected = False
        st.error(f"Could not reach the MCP server: {root_cause(error)}", icon=":material/error:")

st.title("MCP travel and research assistant")
st.caption("Every tool here is provided by the toolkit MCP server: some written by us, some from LangChain.")

config = {"configurable": {"thread_id": st.session_state.thread_id}}
checkpoint = get_checkpointer().get_tuple(config)
history = checkpoint.checkpoint["channel_values"].get("messages", []) if checkpoint else []
results = {m.tool_call_id: m.text for m in history if isinstance(m, ToolMessage)}
for message in history:
    show_message(message, results)

suggested = None
if not history:
    suggested = st.pills("Try asking", SUGGESTIONS, key=f"suggest_{st.session_state.thread_id}")

typed = st.chat_input("Ask about a trip or a topic", disabled=not connected, submit_mode="disable")
if (question := typed or suggested) and connected:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            st.write_stream(answer(question, transport, model, config))
        except Exception as error:
            st.error(f"The reply failed: {root_cause(error)}", icon=":material/error:")
            st.stop()
    st.rerun()
