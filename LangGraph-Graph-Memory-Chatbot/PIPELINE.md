# RAG pipeline

Two pipelines share one Neo4j database: **ingestion** turns web pages into searchable chunks, and **query** answers a message with them. Each box names the component responsible and its file.

## 1. Ingestion pipeline

```mermaid
flowchart TD
    U(["URL from the Library view or ingest.py"]) --> G["URL guard<br/>public http/https only, every redirect<br/><i>rag.check_public_url</i>"]
    G --> F["Fetcher<br/>timeout, retry, size and type limits<br/><i>rag.fetch</i>"]
    F --> P["Parser and cleaner<br/>title and article text<br/><i>rag.parse_page</i>"]
    P --> H{"Change detector<br/>content and pipeline hash<br/><i>Library.add_url</i>"}
    H -->|unchanged| S(["Skipped"])
    H -->|new or changed| C["Chunker<br/>900 characters, 150 overlap<br/><i>rag.split_text</i>"]
    C --> E["Embedder<br/>all-MiniLM-L6-v2, runs locally<br/><i>fastembed</i>"]
    E --> W["Writer<br/>replaces a document in one transaction<br/><i>Library.add_url</i>"]
    W --> DB[("Neo4j<br/>RagDocument, RagChunk<br/>vector index and full-text index")]
```

## 2. Query pipeline

```mermaid
flowchart TD
    Q(["User message"]) --> R["Recall<br/>facts about the user<br/><i>agent.recall</i>"]
    R --> V{"Supervisor<br/>routes and writes a standalone task<br/><i>agent.supervisor</i>"}
    V -->|covered by the library| L["Librarian<br/><i>agent.librarian</i>"]
    V -->|current or general facts| X["Researcher<br/>Wikipedia, ArXiv, Tavily<br/><i>agent.researcher</i>"]
    V -->|multi-step work| N["Planner<br/><i>agent.planner</i>"]

    subgraph RET["Retrieval, rag.Library.search, no API requests"]
        direction TB
        VS["Vector search<br/>similar meaning"] --> FU["Rank fusion<br/><i>rag.fuse</i>"]
        KS["Full-text search<br/>exact words"] --> FU
        FU --> RR["Reranker<br/>cross-encoder reads question and chunk together"]
        RR --> TH{"Relevance threshold"}
    end

    L --> VS
    L --> KS
    DB[("Neo4j")] --> VS
    DB --> KS
    TH -->|relevant chunks with sources| NOTES["Team notes<br/>shared state"]
    TH -->|nothing relevant| NOTES
    X --> NOTES
    N --> NOTES
    NOTES --> V
    V -->|enough to answer| WR["Writer<br/>grounded answer with citations<br/><i>agent.writer</i>"]
    WR --> CU["Curator<br/>saves new facts<br/><i>agent.curator</i>"]
    CU --> A(["Reply"])
```

## 3. Components around the pipelines

```mermaid
flowchart LR
    CP["Checkpointer<br/>state per chat<br/><i>Neo4jSaver</i>"] --- APP["Application<br/><i>agent.py, app.py</i>"]
    FB["Model fallbacks<br/>for rate limits<br/><i>agent.build_graph</i>"] --- APP
    OB["Logging and tracing<br/>timings, hit counts, LangSmith<br/><i>rag.log</i>"] --- APP
    EV["Retrieval evaluation<br/>hit rate and rank<br/><i>evaluate.py</i>"] --- APP
    UT["Unit tests<br/><i>tests/test_rag.py</i>"] --- APP
```

## 4. Study coach (ReAct agent)

The supervisor hands study requests to the coach, which loops until it can answer, then replies
to the user directly.

```mermaid
flowchart TD
    V{"Supervisor<br/><i>agent.supervisor</i>"} -->|quiz, answer or progress| R
    subgraph COACH["Study coach, coach.build_react_agent"]
        direction TB
        R["Reason<br/>model picks the next action<br/><i>reason node</i>"] -->|tool call| A["Act<br/>runs the tool<br/><i>ToolNode</i>"]
        A -->|observation| R
    end
    R -->|no more tool calls| OUT(["Reply to the user"])
    A --> T1["list_topics<br/><i>rag.Library</i>"]
    A --> T2["search_library<br/><i>rag.Library</i>"]
    A --> T3["get_progress<br/><i>memory.GraphMemory</i>"]
    A --> T4["record_answer<br/>once per turn<br/><i>memory.GraphMemory</i>"]
    T3 --- DB[("Neo4j<br/>StudyTopic")]
    T4 --- DB
```

## 5. Human-in-the-loop

The graph pauses at two gates. The paused state is saved by the checkpointer, so you can answer
later, even after a restart.

```mermaid
flowchart TD
    V{"Supervisor<br/><i>agent.supervisor</i>"} -->|wants research| G1
    G1[/"Gate 1: approve research<br/>interrupt<br/><i>hitl.approve_research</i>"/]
    G1 -->|approve, task may be edited| X["Researcher<br/><i>agent.researcher</i>"]
    G1 -->|skip| V
    X --> V
    V --> W["Writer<br/><i>agent.writer</i>"]
    W --> C["Curator proposes facts<br/><i>agent.curator</i>"]
    C --> G2[/"Gate 2: choose facts to save<br/>interrupt<br/><i>hitl.save_memory</i>"/]
    G2 --> E([End])

    G1 <-.pause and resume.-> H(("You<br/><i>app.py</i>"))
    G2 <-.pause and resume.-> H
    G1 -.state.- CP[("Checkpointer<br/>Neo4j")]
    G2 -.state.- CP
    G2 --> KG[("Knowledge graph<br/><i>memory.py</i>")]
```

## 6. Debugging, monitoring and observability

```mermaid
flowchart LR
    subgraph APP["This machine"]
        UI["App<br/><i>app.py</i>"] -->|run name, thread id, tags| G["Graph<br/><i>agent.py</i>"]
        TT["Test scenarios<br/><i>trace_tests.py</i>"] --> G
        ST["Studio entry point<br/><i>studio.py, langgraph.json</i>"] --> G
        G --> RS["Library search<br/>traced retriever<br/><i>rag.Library.search</i>"]
    end
    G -->|traces| LS[("LangSmith project")]
    RS -->|traces| LS
    UI -->|thumbs up or down| LS
    LS -->|latency, errors, tokens, feedback| MV["Monitoring view<br/><i>observability.py</i>"]
    LS --> WEB["LangSmith website<br/>traces, threads, dashboards"]
    ST --> STU["LangGraph Studio<br/>step, inspect, replay"]
```

## Design choices

| Choice | Why |
|---|---|
| Vector and full-text search together | Meaning search misses exact names and codes; word search misses paraphrases |
| Reranking after search | More accurate than either search, and cheap on a few candidates |
| Local embedding and reranking | No request limits, and document text is not sent to an embedding service |
| Hash before re-indexing | Unchanged pages cost nothing, and changing the chunking or model forces a rebuild |
| Retrieval uses no model call | Saves the limited daily model requests |

## Needed before real production use (not built)

| Gap | What it would take |
|---|---|
| Sign-in and per-user libraries | An identity provider, and an owner on each document |
| Deployment | A container, a secrets manager and a paid model tier |
| Background ingestion | A job queue, so large pages don't block the interface |
| Scheduled refresh | A job that re-runs ingestion |
| Answer quality evaluation | Graded questions and answers, not only retrieval checks |
| Monitoring and alerts | Metrics collected outside the application |
