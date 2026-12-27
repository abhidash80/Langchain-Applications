# Research Search with LangChain

A conversational Streamlit research assistant that searches ArXiv and Wikipedia through their LangChain API wrappers, then uses a LangChain `AgentExecutor` and a Groq-hosted open-weight model to synthesize sourced answers.

## Features

- ArXiv API via `ArxivAPIWrapper` and `ArxivQueryRun`
- Wikipedia API via `WikipediaAPIWrapper` and `WikipediaQueryRun`
- LangChain ReAct agent with visible tool calls and returned API content
- Open-weight Groq chat models discovered live from the account's model catalog
- Source choice: automatic, ArXiv, Wikipedia, or both
- Session-based recent conversations, follow-up questions, and answer feedback
- Light/dark appearance support through Streamlit's native theme configuration

## Architecture

```mermaid
flowchart LR
   Researcher([Researcher]) -->|Question, follow-up, source choice| ChatUI

   subgraph WebApp[Streamlit web app: app.py]
      ChatUI[Chat interface]
      Settings[Sidebar settings<br/>model, source, creativity]
      Session[Session state<br/>conversation history and feedback]
      Dotenv[python-dotenv<br/>loads local .env]
      ModelCache[Cached model catalog<br/>5-minute TTL]
      Agent[LangChain ReAct AgentExecutor]
      Tools[LangChain research tools]
      ArxivTool[ArxivQueryRun]
      WikiTool[WikipediaQueryRun]
      ArxivWrapper[ArxivAPIWrapper]
      WikiWrapper[WikipediaAPIWrapper]
      ChatModel[ChatGroq]

      ChatUI <--> Session
      Settings --> ChatUI
      ChatUI -->|question + recent history + source guidance| Agent
      Agent <--> ChatModel
      Agent <-->|tool calls + observations| Tools
      Tools --> ArxivTool --> ArxivWrapper
      Tools --> WikiTool --> WikiWrapper
      Agent -->|final answer + intermediate tool results| ChatUI
      Dotenv -->|GROQ_API_KEY, optional GROQ_MODEL| ChatModel
      Dotenv -->|GROQ_API_KEY| ModelCache
   end

   ModelCache -->|list available models| GroqCatalog[(Groq models API)]
   GroqCatalog -->|open-weight model IDs| Settings
   ChatModel <-->|chat completions| GroqInference[(Groq inference API<br/>selected open-weight model)]
   ArxivWrapper <-->|paper search| ArxivAPI[(ArXiv API)]
   WikiWrapper <-->|article search| WikipediaAPI[(Wikipedia API)]

   ChatUI -->|answer, source activity, errors| Researcher
```

The agent selects the configured search tool(s), receives the API results, and then produces a sourced response. Model discovery is a separate catalog request; inference and source searches happen when a question is submitted.

## Setup

1. Create/activate a virtual environment and install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Add your Groq key to `.env` (see `.env.example`). Optionally set `GROQ_MODEL` to prefer a specific model ID. When not set, the app selects the newest matching available model from Groq's live model list.
3. Start the app:

   ```powershell
   streamlit run app.py
   ```

The app uses `GROQ_API_KEY` for model access. ArXiv and Wikipedia queries use their public APIs and do not require API keys. Do not commit `.env` or put credentials in source code.
