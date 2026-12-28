# MCP travel and research assistant

A chatbot whose tools all come from our own **MCP server**. The server publishes two kinds of tool:
five we wrote ourselves and five ready-made ones from LangChain.

MCP (Model Context Protocol) is a standard way for an application to offer tools and data to a
model. Write the server once, and any MCP client can use it. Diagrams are in
[PIPELINE.md](PIPELINE.md).

## Tools

| Tool | From | Data source |
|---|---|---|
| `find_place` | ours | Open-Meteo |
| `weather_forecast` | ours | Open-Meteo |
| `air_quality` | ours | Open-Meteo |
| `convert_currency` | ours | Frankfurter |
| `public_holidays` | ours | Nager.Date (no data for India) |
| `web_search` | LangChain | DuckDuckGo |
| `finance_news` | LangChain | Yahoo Finance |
| `medical_research` | LangChain | PubMed |
| `programming_qa` | LangChain | Stack Overflow |
| `youtube_videos` | LangChain | YouTube |

No tool needs an API key. The server also offers the resource `toolkit://about` and the prompt
`research_briefing`.

**Ours or LangChain's?** Use a ready-made tool when it already does the job. Write your own when
you need a particular source, structured results, or control over validation and errors.

## Files

| File | Contents |
|---|---|
| `server.py` | The MCP server (official MCP SDK, `FastMCP`) |
| `travel_api.py` | Logic of our own tools |
| `agent.py` | LangChain agent and MCP client |
| `app.py` | Streamlit web app |
| `client_demo.py` | MCP client with no model |

## Setup

This project has its own virtual environment, because the LangChain MCP adapter needs `mcp` 1.x
and the other projects use 2.x. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add `GROQ_API_KEY`.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app starts the server itself (**stdio**). To run the server separately (**streamable HTTP**),
start this in a second terminal and choose `http` in the sidebar:

```powershell
.\.venv\Scripts\python.exe server.py --http
```

To see the protocol without a model: `.\.venv\Scripts\python.exe client_demo.py`

To use the server from Claude Code, from this folder:

```powershell
claude mcp add toolkit -- "$PWD\.venv\Scripts\python.exe" "$PWD\server.py"
```

## Feature checklist

- [x] Own MCP server with our tools and LangChain tools
- [x] A resource and a prompt
- [x] stdio and streamable HTTP transports
- [x] LangChain agent as MCP client, with model fallbacks
- [x] Web app that lists the tools and shows each call
- [x] Unit tests without network access
- [ ] Authentication on the HTTP server (not built; it listens on this machine only)
- [ ] Deployment (not built)

## Good to know

- Conversations are kept in memory and are lost when the app restarts.
- DuckDuckGo, Yahoo Finance and YouTube are used through unofficial libraries, so they can stop
  working or rate-limit without notice.
- Don't expose the HTTP server to a network without adding authentication.
- With LangSmith tracing on, chat content is sent to LangSmith.
