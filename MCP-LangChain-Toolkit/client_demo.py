"""A bare MCP client with no model: the fastest way to see what the protocol does.

    python client_demo.py           # stdio: starts the server itself
    python client_demo.py --http    # connects to `python server.py --http`
"""

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

SERVER = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name("server.py"))])
HTTP_URL = "http://127.0.0.1:8765/mcp"


@asynccontextmanager
async def connect(transport: str):
    """The two transports differ only in how the message streams are opened."""
    if transport == "http":
        async with streamablehttp_client(HTTP_URL) as (read, write, _):
            yield read, write
    else:
        async with stdio_client(SERVER) as (read, write):
            yield read, write


async def main(transport: str) -> None:
    print("transport:", transport)
    async with connect(transport) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        print("tools:    ", [t.name for t in (await session.list_tools()).tools])
        print("resources:", [str(r.uri) for r in (await session.list_resources()).resources])
        print("prompts:  ", [p.name for p in (await session.list_prompts()).prompts])

        # Our own tools
        for name, arguments in [
            ("find_place", {"name": "Tokyo"}),
            ("weather_forecast", {"latitude": 35.68, "longitude": 139.69, "days": 2}),
            ("air_quality", {"latitude": 35.68, "longitude": 139.69}),
            ("convert_currency", {"amount": 1000, "from_currency": "INR", "to_currency": "JPY"}),
            ("public_holidays", {"country_code": "JP", "year": 2027}),
        ]:
            result = await session.call_tool(name, arguments)
            print(f"{name}: {result.isError} {result.content[0].text[:110]!r}")

        # LangChain's tools, then an argument the server must reject.
        for name, query in [
            ("web_search", "Model Context Protocol"),
            ("finance_news", "MSFT"),
            ("medical_research", "sleep and memory"),
            ("programming_qa", "python asyncio timeout"),
            ("youtube_videos", "LangGraph tutorial"),
        ]:
            result = await session.call_tool(name, {"query": query})
            print(f"{name}: {result.content[0].text[:150]!r}")
        bad = await session.call_tool("web_search", {})
        print("missing argument rejected:", bad.isError)


if __name__ == "__main__":
    asyncio.run(main("http" if "--http" in sys.argv else "stdio"))
