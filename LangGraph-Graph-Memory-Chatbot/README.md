# Graph memory and RAG chatbot with LangGraph and Neo4j

A Streamlit chatbot that remembers what you tell it, across chats and restarts, as a knowledge graph in Neo4j Aura. It also answers from your own library of web pages using retrieval-augmented generation (RAG).

## Flow

```mermaid
flowchart LR
    S([START]) --> R[recall] --> V{supervisor}
    V --> L[librarian] --> V
    V --> X[researcher] --> V
    V --> P[planner] --> V
    V --> K[coach: ReAct agent] --> E
    V --> W[writer] --> C[curator] --> E([END])
    R -.reads facts.- N[(Neo4j)]
    C -.writes facts.- N
```

## Actors

| Actor | Role |
|---|---|
| `recall` | Reads known facts from the graph (no model call) |
| `supervisor` | Decides who acts next and what they should do |
| `librarian` | Retrieves from your document library (RAG); no model call |
| `coach` | A ReAct agent that quizzes you on your library and replies to you directly |
| `researcher` | A sub-agent with its own tool loop: Wikipedia, ArXiv and Tavily web search |
| `planner` | Reasons through multi-step requests |
| `writer` | Writes the reply for every turn except study sessions; streams it |
| `curator` | Saves new facts from your message to the graph |

Each specialist acts at most once per turn, so the loop always ends.

## Document library (RAG)

RAG means the bot looks up relevant passages in your documents and writes its answer from them.
Full diagrams are in [PIPELINE.md](PIPELINE.md).

```mermaid
flowchart LR
    subgraph Ingestion
        U([Web page URL]) --> F[check and fetch] --> P[clean] --> H{changed?}
        H -->|yes| C[chunk] --> E[embed] --> N[(Neo4j)]
    end
    subgraph Retrieval
        Q([Question]) --> V[vector search] --> R[fuse and rerank] --> T[top passages]
        Q --> K[full-text search] --> R
    end
    N -.-> V
    N -.-> K
    T --> W[writer answers with sources]
```

### Use it

1. Open the **Library** view and add a web page, or the three starter articles on LLM agents,
   prompting and adversarial attacks.
2. In the chat, ask about it, for example "According to my library, what are the types of agent memory?"
3. A **Librarian** step shows the passages that were used.

The supervisor chooses the librarian when a document's title suggests it covers the question.
The library is shared by all profiles, and "Forget me" does not remove it.

### How it works

| Part | Choice |
|---|---|
| Fetching | Public `http`/`https` pages only, up to 5 MB |
| Chunking | 900 characters with 150 overlap |
| Embeddings | `all-MiniLM-L6-v2` (384 dimensions), run locally |
| Search | Neo4j vector and full-text indexes, combined by reciprocal rank fusion |
| Reranking | `ms-marco-MiniLM-L-6-v2` cross-encoder, run locally |
| Filtering | Passages below the relevance threshold are dropped; up to 4 are returned |
| Updates | An unchanged page is skipped; a changed one is replaced in one transaction |

Ingestion and retrieval make no language model API requests. The first use downloads the two
local models (about 90 MB each).

### Command line

Run from this folder, with `$py` set as under **Run**:

```powershell
& $py ingest.py                              # add the three starter articles
& $py ingest.py https://example.com/page     # add your own pages
& $py evaluate.py                            # check retrieval on the starter articles
& $py -m pip install -r requirements-dev.txt
& $py -m pytest                              # unit tests
```

`evaluate.py` reports hit rate, mean reciprocal rank and how many off-topic questions return
nothing. It has 12 easy cases, so add your own before relying on it for other documents.

## Study coach (ReAct agent)

A ReAct agent repeats **reason → act → observe** until it can answer: the model chooses a tool,
reads the result, then decides what to do next. The loop is written out in `coach.py`.

```mermaid
flowchart LR
    R[reason] -->|tool call| A[act] -->|observation| R
    R -->|answer| E([reply])
```

| Tool | Does |
|---|---|
| `list_topics` | Lists the documents in the library |
| `search_library` | Finds passages to base questions and grading on |
| `get_progress` | Reads your score per topic |
| `record_answer` | Saves whether an answer was right, at most once per turn |

Add a page in the **Library** view, then say "Quiz me on LLM agents", answer the question, and
ask "How am I doing?". Scores also appear under **Memory graph**. Grading is done by the model,
so check the linked source if a verdict looks wrong.

## Human-in-the-loop

The graph can pause and ask you before it acts. The switches are in the sidebar under
**Ask me before**, and both are on by default.

| Gate | When | You can |
|---|---|---|
| Researching | before search text is sent to outside services | approve it, reword it or skip it |
| Saving memory | before new facts are written to the graph | tick which facts to keep |

It uses LangGraph's `interrupt()`. The paused run is saved by the checkpointer, so you can answer
after a restart. The chat input is disabled until you do. The code is in `hitl.py`; the diagram is
in [PIPELINE.md](PIPELINE.md). The study coach is not gated.

## Debugging, monitoring and observability

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` in `.env`. Chat content
is then sent to LangSmith.

| Need | Where |
|---|---|
| See every step, prompt and tool call of a turn | LangSmith → your project → a `chat_turn` run |
| Follow one conversation | LangSmith → **Threads** (grouped by `thread_id`) |
| Latency, errors, tokens and ratings | **Monitoring** view in the app, or LangSmith's monitoring dashboards |
| Rate an answer | 👍 / 👎 under the reply (saved as `user_score`) |
| See what ran in a chat | **Agents and state** → checkpoint history |
| Step through and replay the graph | LangGraph Studio |

```powershell
& $py trace_tests.py     # one traced scenario per feature, about 25 model requests
```

For Studio, install the development requirements and run this from the folder:

```powershell
& $py -m pip install -r requirements-dev.txt
& "..\Search Engine with Langchain Tools and Agents\.venv\Scripts\langgraph.exe" dev
```

It prints a Studio address. Keep that terminal open while you use it.

## Feature checklist

- [x] Stateful multi-actor graph with a supervisor
- [x] Long-term memory as a knowledge graph
- [x] Saved state per chat (checkpointing)
- [x] Research tools: Wikipedia, ArXiv, web search
- [x] RAG over your own library, with retrieval checks
- [x] ReAct study coach
- [x] Human-in-the-loop approval before research and memory
- [x] Streaming replies
- [x] LangSmith tracing, feedback, monitoring and Studio
- [ ] Sign-in, deployment and alerting (not built)

## State and memory

- **Short-term (state):** a LangGraph checkpointer saves the shared state after every step, one
  thread per chat. Chats resume after a restart.
- **Long-term (knowledge graph):** facts about you, shared across all your chats.

The checkpointer, `langgraph-checkpoint-neo4j`, is an early (0.0.1) release, so its version is pinned.

## Files

| File | Contents |
|---|---|
| `agent.py` | State, actors, edges and prompts |
| `observability.py` | Run labels, feedback and monitoring summaries |
| `trace_tests.py`, `studio.py` | Traced scenarios and the Studio entry point |
| `hitl.py` | The two approval gates |
| `coach.py` | The ReAct study coach and its tools |
| `rag.py` | Ingestion, hybrid search and reranking |
| `ingest.py`, `evaluate.py` | Command-line ingestion and retrieval evaluation |
| `memory.py` | Chat list and knowledge graph queries |
| `config.py` | Loads this folder's `.env` |
| `app.py` | Streamlit interface |

## Run

From this folder, using the virtual environment of the search app next to it:

```powershell
$py = "..\Search Engine with Langchain Tools and Agents\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m streamlit run app.py
```

Copy `.env.example` to `.env` and fill it in if you don't have one yet.

## Good to know

- Profiles separate memory but are not a login. Don't expose the app publicly as it is.
- With LangSmith tracing on, chat content is sent to LangSmith. Set `LANGSMITH_TRACING=false` to stop.
- Research tools send the model's search queries to Wikipedia, ArXiv and Tavily.
- Groq limits requests per model per day (100 on this account's current tier) and one turn uses
  three or more. Actors fall back to the next model when one is used up.
- Aura Free pauses idle instances. Resume it in the Neo4j console if the app can't connect.
- Neo4j data uses only the `ChatUser`, `Chat`, `ChatEntity`, `StudyTopic`, `Checkpoint*`, `RagDocument` and `RagChunk` labels.
- Checkpoints accumulate with every turn; "Forget me" deletes them.
