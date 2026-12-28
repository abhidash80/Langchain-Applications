"""The MCP server's contents and the tool wrapper, without network access."""

import asyncio

import pytest
from langchain_core.tools import tool

import server
import travel_api


def test_server_publishes_our_tools_and_langchains():
    tools = asyncio.run(server.mcp.list_tools())
    schemas = {t.name: list(t.inputSchema["properties"]) for t in tools}
    ready_made = ["finance_news", "medical_research", "programming_qa", "web_search", "youtube_videos"]
    ours = ["air_quality", "convert_currency", "find_place", "public_holidays", "weather_forecast"]
    assert sorted(schemas) == sorted(ready_made + ours)
    assert all(schemas[name] == ["query"] for name in ready_made)
    assert all(t.description for t in tools)


def test_server_publishes_a_resource_and_a_prompt():
    assert [str(r.uri) for r in asyncio.run(server.mcp.list_resources())] == ["toolkit://about"]
    assert [p.name for p in asyncio.run(server.mcp.list_prompts())] == ["research_briefing"]


@tool
def broken(query: str) -> str:
    """Always fails."""
    raise ConnectionError("offline")


def test_a_failing_tool_returns_a_message_instead_of_crashing():
    wrapped = server.as_query_tool(broken, "x", "d")
    assert "unavailable" in wrapped.invoke({"query": "a"})
    assert "empty" in wrapped.invoke({"query": "  "})


def fake(response):
    async def get_json(url, params=None):
        return response

    return get_json


def test_currency_conversion(monkeypatch):
    monkeypatch.setattr(travel_api, "get_json", fake({"date": "d", "rates": {"JPY": 2.0}}))
    assert asyncio.run(travel_api.convert_currency(10, "inr", "jpy"))["converted"] == 20.0


def test_missing_holiday_data_is_reported_not_invented(monkeypatch):
    monkeypatch.setattr(travel_api, "get_json", fake(None))
    assert asyncio.run(travel_api.public_holidays("IN", 2027))["available"] is False


@pytest.mark.parametrize(
    "call",
    [
        lambda: travel_api.weather_forecast(200, 0),
        lambda: travel_api.convert_currency(-1, "INR", "JPY"),
        lambda: travel_api.public_holidays("Japan", 2027),
    ],
)
def test_bad_input_is_rejected_before_any_request(call):
    with pytest.raises(ValueError):
        asyncio.run(call())
