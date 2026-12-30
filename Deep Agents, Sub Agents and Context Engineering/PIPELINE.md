# Claim checker: architecture

```mermaid
flowchart TD
    U(["Claim + options"]) --> M["Command line<br/><i>claim_checker.main</i>"]
    M --> D["Lead agent: plans and judges<br/><i>claim_checker.build_agent</i>"]
    D --> P["write_todos<br/>plan"]
    D -->|"task: a short brief"| RS["evidence-researcher<br/>its own context window<br/><i>context.researcher</i>"]
    RS -->|"web_search, budget 6<br/><i>claim_checker.make_search</i>"| T[(Tavily)]
    RS -->|"read_page, budget 3<br/><i>claim_checker.make_reader</i>"| T
    RS -->|"reply of 150 words at most"| D
    D --> F["evidence_for.md<br/>evidence_against.md<br/>verdict.md"]
    F --> OUT["reports/<br/><i>claim_checker.save_files</i>"]
    OUT --> R(["Verdict with sources"])
```

## Context engineering

```mermaid
flowchart LR
    subgraph INPUT["Input context: set up at the start"]
        SP["System prompt<br/><i>INSTRUCTIONS</i>"]
        AG["AGENTS.md<br/>always loaded<br/><i>context.rules_middleware</i>"]
        SK["Skills<br/>names always, body on demand<br/><i>context/skills</i>"]
    end
    subgraph RUNTIME["Runtime context: given per run"]
        CC["CheckContext<br/>audience, sites"]
    end
    subgraph LT["Long-term memory: across runs"]
        DB[("Verdicts<br/>SqliteStore")]
    end

    INPUT --> W["What the model sees<br/>on this call"]
    CC -->|"reader_context adds wording"| W
    CC -->|"read by tools, unseen by the model"| TOOLS["web_search, read_page"]
    DB -->|"related verdicts in the request"| W
    TOOLS --> BIG{"Result over<br/>2,000 tokens?"}
    BIG -->|yes| OFF["Saved to /large_tool_results/<br/>preview and path kept"]
    BIG -->|no| W
    OFF --> W
    W --> LONG{"History over<br/>30,000 tokens?"}
    LONG -->|yes| SUM["Older messages summarized<br/>originals in /conversation_history/"]
    SUM --> W
```

Isolation is the researcher in the first diagram: its searches and pages never enter the lead
agent's messages.

## Memory of checked claims

```mermaid
flowchart TD
    U(["Claim"]) --> L{"Checked before?<br/><i>claim_checker.recall</i>"}
    L -->|yes, unless --fresh| SHOW(["Show the saved verdict<br/>no model or search calls"])
    L -->|no| RL["Add related verdicts<br/><i>claim_checker.task_message</i>"]
    RL --> D["Deep agent"]
    D --> CB{"CompositeBackend<br/><i>build_backend</i>"}
    CB -->|"/memory/ (read only)"| SB["StoreBackend"]
    CB -->|every other path| ST["StateBackend<br/>this run only"]
    SB --- DB[("SqliteStore<br/>memory/claims.db")]
    D --> R["verdict.md"]
    R --> RM["Save to memory<br/><i>claim_checker.remember</i>"]
    RM --> SB
```

| Component | Comes from | Responsibility |
|---|---|---|
| Planning, files, `task` | `deepagents`, LangChain | manage a multi-step task |
| `MemoryMiddleware`, `SkillsMiddleware` | `deepagents` | load rules and skills |
| `FilesystemMiddleware`, `SummarizationMiddleware` | `deepagents`, tuned here | compress context |
| `CompositeBackend` | `deepagents`, routes set here | decide where each path lives |
| `CheckContext`, `reader_context` | `context.py` | per-run settings |
| Researcher sub-agent | `context.py` | gather evidence in isolation |
| `web_search`, `read_page` | `claim_checker.py` | find evidence, within a budget |
| Memory of verdicts, saving reports | `claim_checker.py` | keep results |
