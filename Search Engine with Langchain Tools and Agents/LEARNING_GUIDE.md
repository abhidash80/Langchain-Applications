# Learning guide: building a tool-using research assistant

This note explains the engineering fundamentals behind the ArXiv/Wikipedia search assistant. It focuses on configuration, API adapters, tools, model selection, agent orchestration, context, and verification—not on the Streamlit interface.

## 1. Start with responsibilities and contracts

Before coding, divide the system into components and define what each component receives and returns:

| Component | Responsibility | Input → output |
|---|---|---|
| Configuration | Load provider credentials and optional model preference without hard-coding secrets | Environment → settings |
| Model catalog | Ask the provider which models are available; filter to open-weight chat models | API key → model IDs |
| Chat model adapter | Present the selected provider model through a common LangChain interface | Prompt/messages → model response |
| API wrappers | Hide the details of querying ArXiv and Wikipedia | Search text → normalized source text |
| LangChain tools | Give each API capability a name, description, and callable interface | Tool input → observation |
| Agent | Choose tools and decide when it has enough information | Question + context + tools → actions/final answer |
| Agent executor | Run the agent/tool loop, enforce iteration limits, and collect intermediate steps | Agent + tools + input → final output + steps |
| Conversation state | Retain prior user/assistant turns for follow-up questions | Current conversation → recent history |
| Response renderer | Present the answer and evidence gathered by tools | Output + steps → readable response |

Clear component contracts make it possible to replace a provider or source without rewriting the whole application.

## 2. Load configuration safely

The app loads `.env` values into the process environment. The Groq API key is used by the model catalog and the chat model adapter. An optional `GROQ_MODEL` setting pins a model; otherwise the app discovers models dynamically.

Fundamentals:

- Never hard-code API keys or commit `.env`.
- Keep configuration separate from business logic.
- Fail clearly when required credentials are missing.
- Prefer a configured model when supplied, but verify it against the provider's available models when possible.

Pseudocode:

```text
settings = load_environment()
api_key = settings.GROQ_API_KEY
preferred_model = settings.GROQ_MODEL  # optional

if api_key is missing:
    disable model-backed search and explain the required setup
```

## 3. Discover a usable model

A model ID is provider-specific configuration. Instead of assuming one hard-coded ID stays current, the app asks Groq for its model catalog, filters out non-chat/task models, keeps known open-weight families, and sorts the matches by provider creation time. The result is cached briefly so the catalog is not requested on every rerun.

```text
catalog = Groq(api_key).models.list()
chat_models = filter_open_weight_chat_models(catalog)
chat_models = sort_newest_first(chat_models)
selected_model = preferred_model if configured else chat_models[0]
```

The filter is a practical heuristic, not a universal definition of open source. For another provider, change the catalog API and the open-model filter while keeping the rest of the application contract stable.

## 4. Adapt external APIs into tools

The app uses two layers for each source:

1. An API wrapper (`ArxivAPIWrapper` or `WikipediaAPIWrapper`) performs the source-specific search and returns usable text. It also limits the number and size of returned results so the agent context stays manageable.
2. A query tool (`ArxivQueryRun` or `WikipediaQueryRun`) exposes that wrapper to LangChain with a stable tool name and a natural-language description.

The tool description matters: it teaches the model what the tool is for and when to select it. Good descriptions are specific, distinguish similar tools, and do not promise capabilities the wrapper lacks.

```text
arxiv_api = ArxivAPIWrapper(result_limit, content_limit)
wikipedia_api = WikipediaAPIWrapper(result_limit, content_limit, language)

tools = [
    Tool(name="arxiv_search", description="Find scholarly papers", callable=arxiv_api),
    Tool(name="wikipedia_search", description="Find general background", callable=wikipedia_api),
]
```

ArXiv and Wikipedia are external dependencies. Their availability, response quality, rate limits, and network latency are outside the LLM's control.

## 5. Build the model and agent contract

The selected model is wrapped with `ChatGroq`, which lets the rest of the code call it through LangChain's chat-model interface. The ReAct prompt describes the assistant's task, allowed tools, source-selection instruction, conversation history, current question, and the action/observation format expected by the agent parser.

ReAct is short for reasoning and acting: the model can request a tool, receive its observation, and then continue toward a final answer. The user-facing app shows source activity and results, not private internal reasoning.

```text
llm = ChatGroq(model=selected_model, api_key=api_key, temperature=temperature)
prompt = make_prompt(
    role_and_constraints,
    tool_descriptions,
    source_guidance,
    recent_chat_history,
    current_question,
    agent_scratchpad,
)
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=bounded_limit,
    handle_parsing_errors=true,
    return_intermediate_steps=true,
)
```

The iteration bound prevents a malformed or indecisive agent from calling tools forever. Parsing-error handling gives the executor a chance to recover from an imperfectly formatted model response.

## 6. Understand the agent-executor loop

The application calls `AgentExecutor.invoke(...)`; LangChain owns the loop. Conceptually it behaves like this:

```text
context = prompt(question, recent_history, tool_guidance)
repeat up to max_iterations:
    decision = model(context, available_tool_names_and_descriptions)

    if decision is a final answer:
        return final_answer, intermediate_steps

    tool = registered_tools[decision.tool_name]
    observation = tool.invoke(decision.tool_input)
    intermediate_steps.append(decision, observation)
    context = context + decision + observation

return a bounded fallback/result
```

Important boundaries:

- The model chooses only from tools registered with the executor; it does not directly call arbitrary APIs or execute arbitrary Python code.
- The executor dispatches the chosen tool and feeds its returned observation back to the model.
- Source-selection guidance is prompt input. The model can still fail to follow it, so validate tool calls if strict enforcement is required.
- `intermediate_steps` provide a trace of tool names, inputs, and observations; they are useful for transparency and troubleshooting.

## 7. Add conversation context deliberately

A follow-up such as “compare that with the second paper” needs prior turns. The app stores messages per conversation, converts a bounded recent window into `chat_history`, and passes it to the agent with the new question. Limiting the history window controls prompt size and cost.

```text
history = conversation.messages[-recent_turn_limit:]
agent_input = {
    "input": current_question,
    "chat_history": format(history),
    "tool_guidance": selected_source_mode,
}
result = executor.invoke(agent_input)
conversation.messages += [user_message, assistant_message]
```

For long-running or multi-user deployments, in-memory session state is temporary. Use a database or another durable store if conversations must survive browser sessions or server restarts, and define retention/privacy rules before storing them.

## 8. Return an answer with evidence

The executor returns a final `output` plus intermediate tool steps. The app stores both. It displays the answer and lets the user inspect which source was queried, what query was sent, and what the source API returned. The prompt asks for source titles, URLs, or ArXiv identifiers and tells the model not to invent sources.

```text
result = executor.invoke(agent_input)
answer = result.output
steps = result.intermediate_steps

show(answer)
for action, observation in steps:
    show(action.tool, action.tool_input, observation)
```

Treat generated answers as summaries, not ground truth. Users should be able to verify important claims against the linked source material.

## 9. Handle failures and verify each layer

Test components from the inside out:

1. Confirm required configuration is detected without printing secrets.
2. Construct wrappers and verify tool names/descriptions.
3. Construct the chat model, prompt, agent, and executor without making a paid inference request.
4. Test prompt formatting and conversation-history truncation.
5. Test the app shell with external calls disabled or mocked.
6. Make a controlled live request to the model and source APIs only when credentials, network access, and provider usage are available.

Handle missing credentials, model-catalog failures, unavailable model IDs, malformed model output, API errors, empty results, and iteration exhaustion. Keep user-facing errors useful without exposing credentials.

## Reusable prompt for future projects

Copy this prompt and replace the bracketed fields. It asks an assistant to ground the explanation in the actual project rather than inventing a generic architecture.

```text
Act as a senior software architect and patient technical educator.

Project: [PROJECT NAME OR GOAL]
Repository/workspace: [OPEN WORKSPACE, REPOSITORY URL, OR RELEVANT FILES]
My learning goal: understand the fundamentals well enough to reuse the approach in future projects.
Emphasis: [e.g. APIs, agents, data pipeline, authentication, persistence, deployment]
De-emphasize: [e.g. UI framework, styling, boilerplate]

First inspect the actual project files and dependencies. Do not modify code unless I explicitly ask. Base the explanation on what is implemented. Clearly label anything that is inferred, incomplete, or only recommended; do not claim a feature exists unless the code shows it.

Write a standalone, note-ready guide with:
1. A step-by-step build sequence, from requirements and component boundaries through implementation and verification.
2. A component table: each component's responsibility, inputs, outputs, and dependencies.
3. The core concepts/design patterns used, explained in plain language and connected to this project's actual code.
4. Language-agnostic pseudocode for the important components and the end-to-end request/data flow. Distinguish framework/library-managed behavior from logic the project implements itself.
5. A Mermaid architecture or sequence diagram showing the components and the direction of requests, responses, errors, and state.
6. Key design decisions, alternatives, trade-offs, security considerations, failure modes, and testing strategy.
7. A short reusable checklist I can follow when building a similar project.

Use concrete names from the repository and cite relevant files/symbols where possible. Explain why each step exists, not just what the code does. Avoid framework-specific UI details unless they affect the architecture. Keep the guide practical and structured; do not dump large source files or fabricate line references.
```