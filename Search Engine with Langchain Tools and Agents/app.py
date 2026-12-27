"""Streamlit research search app powered by LangChain and Groq-hosted open models."""

from __future__ import annotations

import os
import uuid
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_groq import ChatGroq

load_dotenv()

st.set_page_config(
    page_title="Research Search | ArXiv + Wikipedia",
    page_icon="⌕",
    layout="wide",
    initial_sidebar_state="expanded",
)

OPEN_MODEL_MARKERS = (
    "llama",
    "qwen",
    "deepseek",
    "gpt-oss",
    "gemma",
    "mistral",
    "mixtral",
    "kimi",
    "phi",
)
EXCLUDED_MODEL_MARKERS = (
    "whisper",
    "embed",
    "guard",
    "moderation",
    "audio",
    "speech",
    "compound",
    "playai",
)
FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
]


@st.cache_data(ttl=300, show_spinner=False)
def get_open_models(api_key: str) -> list[str]:
    """Fetch currently available open-weight chat models from the Groq API."""
    client = Groq(api_key=api_key)
    response = client.models.list()
    models: list[tuple[int, str]] = []

    for model in response.data:
        model_id = model.id
        normalized_id = model_id.lower()
        if any(marker in normalized_id for marker in EXCLUDED_MODEL_MARKERS):
            continue
        if not any(marker in normalized_id for marker in OPEN_MODEL_MARKERS):
            continue
        models.append((getattr(model, "created", 0) or 0, model_id))

    return [model_id for _, model_id in sorted(models, reverse=True)]


def build_research_tools() -> list[Any]:
    """Create LangChain tools backed by the ArXiv and Wikipedia API wrappers."""
    arxiv_api = ArxivAPIWrapper(
        top_k_results=4,
        doc_content_chars_max=5000,
        load_max_docs=4,
    )
    wikipedia_api = WikipediaAPIWrapper(
        top_k_results=3,
        doc_content_chars_max=4000,
        lang="en",
    )
    return [
        ArxivQueryRun(
            name="arxiv_search",
            description=(
                "Search the ArXiv research paper API for scientific papers, abstracts, "
                "authors, and publication details. Use for scholarly or technical research."
            ),
            api_wrapper=arxiv_api,
        ),
        WikipediaQueryRun(
            name="wikipedia_search",
            description=(
                "Search the Wikipedia API for general background and encyclopedia "
                "articles. Use for definitions, context, and broad factual overviews."
            ),
            api_wrapper=wikipedia_api,
        ),
    ]


def build_agent_executor(model_id: str, api_key: str, temperature: float) -> AgentExecutor:
    llm = ChatGroq(
        model=model_id,
        api_key=api_key,
        temperature=temperature,
    )
    tools = build_research_tools()
    prompt = PromptTemplate.from_template(
        """You are a careful research assistant. Answer the user's question using the available search tools.
Use the tool selection instruction below and cite source titles, URLs, or ArXiv identifiers from tool results.
If a tool does not return useful information, say so rather than inventing sources.

Tool selection instruction: {tool_guidance}

You have access to these tools:
{tools}

Use this exact format:
Question: the user's question
Thought: brief reasoning about which source to consult
Action: one of [{tool_names}]
Action Input: a useful search query
Observation: the tool result
... (repeat as needed)
Thought: I have enough information to answer
Final Answer: a concise, sourced response

Previous conversation:
{chat_history}

Question: {input}
{agent_scratchpad}"""
    )
    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
        verbose=False,
    )


def render_tool_activity(steps: list[dict[str, str]]) -> None:
    if not steps:
        st.caption("No search tools were called for this response.")
        return

    with st.status(
        f"Consulted {len(steps)} source{'s' if len(steps) != 1 else ''}",
        state="complete",
        type="compact",
    ):
        for step in steps:
            with st.status(step["label"], state="complete", type="step"):
                st.caption(f"Query: {step['query']}")
                st.markdown(step["result"])


def start_new_chat() -> None:
    chats = st.session_state["chats"]
    chat_id = uuid.uuid4().hex
    chats[chat_id] = []
    st.session_state["active_chat_id"] = chat_id


def select_chat(chat_id: str) -> None:
    st.session_state["active_chat_id"] = chat_id


def queue_suggestion(question: str) -> None:
    st.session_state["pending_question"] = question


def format_chat_history(messages: list[dict[str, Any]]) -> str:
    recent_messages = messages[-8:]
    if not recent_messages:
        return "No previous conversation."
    return "\n".join(
        f"{'Researcher' if message['role'] == 'user' else 'Assistant'}: {message['content']}"
        for message in recent_messages
    )


st.session_state.setdefault("chats", {})
if "active_chat_id" not in st.session_state:
    st.session_state["active_chat_id"] = uuid.uuid4().hex
st.session_state["chats"].setdefault(st.session_state["active_chat_id"], [])

api_key = os.getenv("GROQ_API_KEY", "").strip()
configured_model = os.getenv("GROQ_MODEL", "").strip()
chats = st.session_state["chats"]
active_chat_id = st.session_state["active_chat_id"]
messages = chats[active_chat_id]

with st.sidebar:
    st.button(
        "New conversation",
        icon=":material/edit_square:",
        width="stretch",
        on_click=start_new_chat,
    )
    st.subheader("Recent conversations")
    recent_chats = [
        (chat_id, history)
        for chat_id, history in reversed(list(chats.items()))
        if history
    ]
    if not recent_chats:
        st.caption("Your conversations will appear here.")
    for chat_id, history in recent_chats:
        first_question = next(
            (message["content"] for message in history if message["role"] == "user"),
            "Research conversation",
        )
        label = first_question[:38] + ("…" if len(first_question) > 38 else "")
        st.button(
            label,
            key=f"open_chat_{chat_id}",
            type="tertiary",
            width="stretch",
            on_click=select_chat,
            args=(chat_id,),
        )

    st.subheader("Research settings")
    st.caption("The open-weight model list is fetched live from your Groq account.")
    if not api_key:
        st.warning("Add GROQ_API_KEY to your .env file to enable search.")
        model_options = FALLBACK_MODELS.copy()
    else:
        try:
            model_options = get_open_models(api_key)
        except Exception:
            model_options = []
            st.warning("The live model list is unavailable. Check the Groq key and connection.")

        if configured_model and configured_model not in model_options:
            model_options.insert(0, configured_model)
        if not model_options:
            model_options = FALLBACK_MODELS.copy()
            st.caption("Fallback model IDs are shown; availability depends on your account.")

    model_index = model_options.index(configured_model) if configured_model in model_options else 0
    selected_model = st.selectbox("Open-weight model", model_options, index=model_index)
    temperature = st.slider("Creativity", min_value=0.0, max_value=1.0, value=0.1, step=0.1)
    source_choice = st.segmented_control(
        "Search sources",
        ["Auto", "ArXiv", "Wikipedia", "Both"],
        default="Auto",
        help="Choose which API-backed tools the agent may use.",
    )
    st.caption("ArXiv and Wikipedia are queried through their official API wrappers.")

st.title("Research search", icon=":material/travel_explore:")
st.caption("Explore papers and background knowledge with a tool-using research assistant.")

for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_tool_activity(message.get("steps", []))
            st.markdown(message["content"])
            st.caption(f"Model: {message.get('model', 'unknown')}")
            st.feedback("thumbs", key=f"feedback_{message['id']}", persist_state="session")
        else:
            st.markdown(message["content"])

pending_question = st.session_state.pop("pending_question", None)
if not messages:
    st.subheader("Start with a question")
    suggestions = [
        "What are recent research directions in retrieval-augmented generation?",
        "Explain transformer attention and point me to foundational papers.",
        "Compare the main approaches to AI alignment research.",
    ]
    suggestion_columns = st.columns(len(suggestions))
    for index, suggestion in enumerate(suggestions):
        suggestion_columns[index].button(
            suggestion,
            key=f"suggestion_{active_chat_id}_{index}",
            on_click=queue_suggestion,
            args=(suggestion,),
            width="stretch",
            disabled=not bool(api_key),
        )

typed_question = st.chat_input(
    "Ask a research question or follow up…",
    disabled=not bool(api_key),
    submit_mode="disable",
    key=f"chat_input_{active_chat_id}",
)
question = (typed_question or pending_question or "").strip()

if question:
    chat_history = format_chat_history(messages)
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    guidance = {
        "Auto": "Choose the most relevant source and use at least one search tool.",
        "ArXiv": "You MUST use arxiv_search and MUST NOT use wikipedia_search.",
        "Wikipedia": "You MUST use wikipedia_search and MUST NOT use arxiv_search.",
        "Both": "You MUST use both arxiv_search and wikipedia_search before answering.",
    }[source_choice or "Auto"]
    assistant_id = uuid.uuid4().hex

    with st.chat_message("assistant"):
        try:
            executor = build_agent_executor(selected_model, api_key, temperature)
            with st.status(
                f":material/search: Searching with {selected_model}",
                type="compact",
            ) as search_status:
                result = executor.invoke(
                    {
                        "input": question.strip(),
                        "tool_guidance": guidance,
                        "chat_history": chat_history,
                    }
                )
                steps = [
                    {
                        "label": getattr(action, "tool", "search_tool")
                        .replace("_", " ")
                        .title(),
                        "query": str(getattr(action, "tool_input", "")),
                        "result": str(observation),
                    }
                    for action, observation in result.get("intermediate_steps", [])
                ]
                answer = result.get("output", "No answer was returned.")
                search_status.update(
                    label=f"Research complete · {len(steps)} tool call(s)",
                    state="complete",
                    expanded=False,
                )
            render_tool_activity(steps)
            st.markdown(answer)
            st.caption(f"Model: {selected_model}")
            st.feedback("thumbs", key=f"feedback_{assistant_id}", persist_state="session")
            messages.append(
                {
                    "id": assistant_id,
                    "role": "assistant",
                    "content": answer,
                    "steps": steps,
                    "model": selected_model,
                }
            )
        except Exception as error:
            st.error(
                "Search failed. Verify the selected model, GROQ_API_KEY, and network connection."
            )
            st.caption(str(error))
            messages.append(
                {
                    "id": assistant_id,
                    "role": "assistant",
                    "content": "I couldn't complete that search. Please check the settings and try again.",
                    "steps": [],
                    "model": selected_model,
                }
            )

st.caption("Research aid, not a substitute for checking the cited papers and source articles.")
