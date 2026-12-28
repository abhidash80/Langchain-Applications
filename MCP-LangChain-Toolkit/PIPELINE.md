# MCP travel and research assistant: architecture

```mermaid
flowchart LR
    U([You]) --> APP["Web app<br/><i>app.py</i>"]

    subgraph HOST["MCP host: your application"]
        APP --> AG["Agent: ReAct loop<br/><i>agent.py</i>"]
        AG <--> LLM["Model on Groq<br/>with fallbacks"]
        AG --> CL["MCP client<br/><i>langchain-mcp-adapters</i>"]
    end

    CL <-->|"MCP over stdio or streamable HTTP"| SRV

    subgraph MCPS["MCP server: toolkit, server.py"]
        SRV["FastMCP"] --- CV["to_fastmcp<br/>LangChain tool to MCP tool"]
        CV --- W["as_query_tool<br/>clear name, safe errors"]
        W --- T1[web_search]
        W --- T2[finance_news]
        W --- T3[medical_research]
        W --- T4[programming_qa]
        W --- T5[youtube_videos]
        SRV --- OWN["Our own tools<br/><i>travel_api.py</i>"]
        OWN --- O1[find_place]
        OWN --- O2[weather_forecast]
        OWN --- O3[air_quality]
        OWN --- O4[convert_currency]
        OWN --- O5[public_holidays]
        SRV --- RS["resource<br/>toolkit://about"]
        SRV --- PR["prompt<br/>research_briefing"]
    end

    T1 --> A1[(DuckDuckGo)]
    T2 --> A2[(Yahoo Finance)]
    T3 --> A3[(PubMed)]
    T4 --> A4[(Stack Overflow)]
    T5 --> A5[(YouTube)]

    O1 --> B1[(Open-Meteo)]
    O2 --> B1
    O3 --> B1
    O4 --> B2[(Frankfurter)]
    O5 --> B3[(Nager.Date)]

    CC["Other MCP hosts<br/>Claude Code, VS Code"] <-->|same server| SRV
    DEMO["client_demo.py<br/>client with no model"] <--> SRV
    AG -.traces.-> LS[(LangSmith)]
```

## One request

```mermaid
sequenceDiagram
    participant A as Agent
    participant C as MCP client
    participant S as MCP server
    participant T as LangChain tool
    C->>S: initialize, list tools
    S-->>C: names, descriptions, argument schemas
    A->>C: web_search(query)
    C->>S: tools/call
    S->>T: invoke(query)
    T-->>S: text or error message
    S-->>C: result
    C-->>A: observation
```

## Who does what

| Part | File | Responsibility |
|---|---|---|
| Server | `server.py` | Publishes our tools and LangChain's, a resource and a prompt over MCP |
| Our tool logic | `travel_api.py` | Calls the public APIs |
| Agent | `agent.py` | Connects as an MCP client and decides which tool to call |
| Web app | `app.py` | Chat, tool activity and what the server offers |

The server knows nothing about the model or the web app, so any MCP host can use it.
