# Graph memory chatbot with LangGraph and Neo4j

A Streamlit chatbot that remembers what you tell it, across chats and restarts, as a knowledge graph in Neo4j Aura.

## Flow

```mermaid
flowchart LR
    S([START]) --> R[recall] --> V{supervisor}
    V --> L[librarian] --> V
    V --> X[researcher] --> V
    V --> P[planner] --> V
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
| `researcher` | A sub-agent with its own tool loop: Wikipedia, ArXiv and Tavily web search |
| `planner` | Reasons through multi-step requests |
| `writer` | The only actor that talks to you; streams the reply |
| `curator` | Saves new facts from your message to the graph |

Each specialist acts at most once per turn, so the loop always ends.

## Document library (RAG)

Add web pages in the **Library** view, or from the command line. The pipeline is drawn in
[PIPELINE.md](PIPELINE.md).

```powershell
& $py ingest.py                        # three starter articles
& $py ingest.py https://example.com/page
& $py evaluate.py                      # retrieval quality on the starter articles
& $py -m pip install -r requirements-dev.txt
& $py -m pytest
```

`$py` is defined under **Run**. The first use downloads two small models (about 90 MB each).

## State and memory

- **Short-term (state):** a LangGraph checkpointer saves the shared state after every step, one
  thread per chat. Chats resume after a restart.
- **Long-term (knowledge graph):** facts about you, shared across all your chats.

The checkpointer, `langgraph-checkpoint-neo4j`, is an early (0.0.1) release, so its version is pinned.

## Files

| File | Contents |
|---|---|
| `agent.py` | State, actors, edges and prompts |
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
- Neo4j data uses only the `ChatUser`, `Chat`, `ChatEntity` and `Checkpoint*`, `RagDocument` and `RagChunk` labels.
- Checkpoints accumulate with every turn; "Forget me" deletes them.
