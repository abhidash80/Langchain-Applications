# Claim checker: a basic deep agent

Give it a claim and it investigates: it plans, sends a researcher to find evidence for and against,
keeps notes in files and writes a verdict with sources.

A **deep agent** is a tool-calling agent with extra abilities for longer tasks: a to-do list for
planning, a file system for keeping notes outside the conversation, and sub-agents to delegate to.
`create_deep_agent` provides these. The diagram is in [PIPELINE.md](PIPELINE.md).

## Run

```powershell
uv sync
uv run deep-agents "Drinking coffee every day is bad for your heart"
```

Copy `.env.example` to `.env` and add `OPENAI_API_KEY` and `TAVILY_API_KEY`.

The reply prints in the terminal. The notes and `verdict.md` are saved under `reports/`.

## Memory of checked claims

Verdicts are remembered across runs. The same claim, ignoring capitals and punctuation, is answered
from memory with no model or search calls.

```powershell
uv run deep-agents --list                 # claims remembered
uv run deep-agents --fresh "your claim"   # check again and replace the saved verdict
```

It uses a `CompositeBackend`: paths under `/memory/` go to a `StoreBackend` backed by SQLite
(`memory/claims.db`), and everything else stays in the run's state. Verdicts on related claims (two or
more key words in common) are added to the request as leads to re-check. Only our code can write
memory, so web content cannot plant a verdict. To forget everything, delete the `memory` folder.

A saved verdict can go out of date; use `--fresh` for anything that changes over time. A claim
worded differently counts as a new claim, and matching related claims by words can miss synonyms.

## Context engineering

Context engineering means giving the model the right information, in the right form, at the right
time.

| Kind | Here | Where |
|---|---|---|
| Input: system prompt | the fact checker's workflow | `claim_checker.py` |
| Input: memory | [context/AGENTS.md](context/AGENTS.md), verdict and source rules, always loaded | `context.py` |
| Input: skills | `context/skills/`: health, statistics, quotes and history, read when they match | `claim_checker.py` |
| Runtime | `--audience` and `--sites`, given per run | `context.py` |
| Compression: offloading | tool results over 2,000 tokens go to a file | `context.py` |
| Compression: summarizing | history over 30,000 tokens is summarized (`SUMMARIZE_AT`) | `context.py` |
| Isolation | a researcher sub-agent with its own context window | `context.py` |
| Long-term memory | verdicts from earlier runs | `claim_checker.py` |

```powershell
uv run deep-agents --audience child "Cracking your knuckles causes arthritis"
uv run deep-agents --sites who.int,nih.gov "Vitamin C prevents the common cold"
```

A run with `--audience` or `--sites` is always checked afresh and is not remembered, so that a
special answer is never replayed to everyone.

To change how it judges, edit `AGENTS.md`. To teach it a new kind of claim, add
`context/skills/<name>/SKILL.md` with a `name` matching the folder and a `description`.

## What is ours and what is built in

| Part | From |
|---|---|
| Planning (`write_todos`), files, sub-agents (`task`) | `deepagents` and LangChain |
| `web_search` and `read_page`, with budgets of 6 and 3 and blocked sites | `claim_checker.py` |
| Rules, skills, researcher, runtime and compression settings | `context.py`, `context/` |
| Fact-checking instructions | `claim_checker.py` |
| Saving reports to disk | `claim_checker.py` |

## Model

The default is `openai:gpt-4.1-mini`, which is billed to your OpenAI account. Test runs with the
researcher used about 48,000 to 49,000 tokens per claim, and 81,000 in one where summarizing was
forced early. The earlier single-agent version used 22,000 to 46,000: isolation keeps each context
clean, but costs more in total. Set `MODEL` in `.env` to change it.

Groq's free tier does not work here: the built-in tool descriptions alone take about 3,000 of its
roughly 7,000 input tokens a minute.

## Feature checklist

- [x] Deep agent with planning and a virtual file system
- [x] Custom web search tool with a budget and blocked sites
- [x] Verdict and evidence saved as files
- [x] Unit tests for our code
- [x] Checked claims remembered across runs (`StoreBackend`)
- [x] Rules in `AGENTS.md` and skills loaded on demand
- [x] Per-run settings through runtime context
- [x] Large results offloaded and long histories summarized
- [x] Researcher sub-agent for context isolation
- [ ] Web interface

## Limits

- Treat verdicts as a starting point. Source quality varies and can include blogs or sellers, so
  open the sources before relying on a verdict.
- The model may skip the to-do list for simple claims.
- The model may also skip a matching skill; it skipped one in a test run before the instruction
  was made firmer.
- The researcher shares the file system: isolation covers messages, not files.
