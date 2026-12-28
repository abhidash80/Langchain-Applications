"""The "toolkit" MCP server: our own tools and ready-made LangChain tools, published over MCP.

    python server.py           # stdio: the client starts this as a child process
    python server.py --http    # streamable HTTP on http://127.0.0.1:8765/mcp

Our own tools are Python functions marked @mcp.tool(). LangChain's are converted with
`to_fastmcp`, which keeps each tool's name, description and argument schema. In stdio mode standard output carries the protocol: never print() here.
"""

import os
import sys

import certifi

# The tools' libraries are imported here, at startup. Loading a large one later, in the thread
# that runs a tool, can deadlock a stdio server on Windows while it is waiting on standard input.
import ddgs  # noqa: F401
import stackapi  # noqa: F401
import xmltodict  # noqa: F401
import youtube_search  # noqa: F401
import yfinance  # noqa: F401

# Some Windows certificate stores lack newer root certificates, which breaks PubMed.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from langchain_community.tools import DuckDuckGoSearchResults, YouTubeSearchTool
from langchain_community.tools.pubmed.tool import PubmedQueryRun
from langchain_community.tools.stackexchange.tool import StackExchangeTool
from langchain_community.tools.yahoo_finance_news import YahooFinanceNewsTool
from langchain_community.utilities import PubMedAPIWrapper, StackExchangeAPIWrapper
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.tools import to_fastmcp
from mcp.server.fastmcp import FastMCP

import travel_api


def as_query_tool(tool: BaseTool, name: str, description: str) -> StructuredTool:
    """Give a LangChain tool a clear name, one `query` argument and readable errors."""

    def run(query: str) -> str:
        if not query.strip():
            return "The query is empty."
        try:
            return str(tool.invoke(query.strip()))[:4000]
        except Exception as error:
            return f"{name} is unavailable right now: {error}"

    return StructuredTool.from_function(run, name=name, description=description)


def langchain_tools() -> list[StructuredTool]:
    return [
        as_query_tool(
            DuckDuckGoSearchResults(num_results=5),
            "web_search",
            "Search the web with DuckDuckGo. Returns snippets with links.",
        ),
        as_query_tool(
            YahooFinanceNewsTool(),
            "finance_news",
            "Latest Yahoo Finance news for a company. The query must be a stock ticker, e.g. MSFT.",
        ),
        as_query_tool(
            PubmedQueryRun(api_wrapper=PubMedAPIWrapper(top_k_results=3, doc_content_chars_max=1200)),
            "medical_research",
            "Search PubMed for biomedical and health research papers.",
        ),
        as_query_tool(
            StackExchangeTool(api_wrapper=StackExchangeAPIWrapper(max_results=3)),
            "programming_qa",
            "Search Stack Overflow. Use a short query, such as an error message or a few keywords.",
        ),
        as_query_tool(
            YouTubeSearchTool(),
            "youtube_videos",
            "Find YouTube videos about a topic. Returns video links.",
        ),
    ]


mcp = FastMCP(
    "toolkit",
    # Ready-made LangChain tools
    tools=[to_fastmcp(tool) for tool in langchain_tools()],
    host="127.0.0.1",
    port=8765,
    log_level="WARNING",
)


# Our own tools. The docstrings and type hints are what clients and models see.


@mcp.tool()
async def find_place(name: str) -> list[dict]:
    """Look up a city or place. Returns up to 3 matches with coordinates and country code.
    Call this first: the weather, air quality and holiday tools need its results."""
    return await travel_api.find_place(name)


@mcp.tool()
async def weather_forecast(latitude: float, longitude: float, days: int = 5) -> list[dict]:
    """Daily high, low (Celsius) and chance of rain for 1 to 16 days from today."""
    return await travel_api.weather_forecast(latitude, longitude, days)


@mcp.tool()
async def air_quality(latitude: float, longitude: float) -> dict:
    """Current air quality: US AQI, its rating and PM2.5."""
    return await travel_api.air_quality(latitude, longitude)


@mcp.tool()
async def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert money with the latest reference rate. Currencies are 3-letter codes such as INR."""
    return await travel_api.convert_currency(amount, from_currency, to_currency)


@mcp.tool()
async def public_holidays(country_code: str, year: int) -> dict:
    """Public holidays for a 2-letter country code and year. `available` is false when the
    source has no data for that country (India, for example)."""
    return await travel_api.public_holidays(country_code, year)


@mcp.resource("toolkit://about")
def about() -> str:
    """Where each tool gets its data."""
    return (
        "web_search: DuckDuckGo. finance_news: Yahoo Finance. medical_research: PubMed. "
        "programming_qa: Stack Overflow. youtube_videos: YouTube. find_place, weather_forecast "
        "and air_quality: Open-Meteo. convert_currency: Frankfurter. public_holidays: Nager.Date. "
        "No API keys are used."
    )


@mcp.prompt()
def research_briefing(topic: str) -> str:
    """A ready-made request that uses several tools."""
    return (
        f"Give me a briefing on {topic}: what the web says now, one useful video and, where "
        "relevant, research papers or programming questions. Cite the links."
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
