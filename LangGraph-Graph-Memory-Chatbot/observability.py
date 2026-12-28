"""LangSmith: how runs are labelled, how feedback is sent and how runs are summarised.

LangChain and LangGraph trace automatically when LANGSMITH_TRACING=true. This module adds
what makes those traces easy to find and measure.
"""

import asyncio
import datetime as dt
import os
import statistics
from typing import Any

from langsmith import Client, uuid7

FIELDS = [
    "ID", "NAME", "STATUS", "START_TIME", "LATENCY_SECONDS", "TOTAL_TOKENS",
    "ERROR_PREVIEW", "FEEDBACK_STATS", "APP_PATH", "TAGS",
]


def enabled() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


def project() -> str:
    return os.getenv("LANGSMITH_PROJECT") or "default"


def run_config(
    user_id: str, chat_id: str, name: str = "chat_turn", tags: list[str] | None = None, **metadata: Any
) -> dict[str, Any]:
    """Graph config for one run. `thread_id` also groups the runs into a LangSmith thread."""
    run_id = uuid7()
    thread_id = f"{user_id}:{chat_id}"
    return {
        "configurable": {"thread_id": thread_id},
        "run_id": run_id,
        "run_name": name,
        "tags": ["graph-memory-chatbot", *(tags or [])],
        "metadata": {"thread_id": thread_id, "user_id": user_id, "turn_id": str(run_id), **metadata},
    }


def send_feedback(run_id: str, key: str, score: float, comment: str | None = None) -> None:
    Client().create_feedback(run_id=run_id, key=key, score=score, comment=comment)


def recent_runs(hours: int = 24, limit: int = 100) -> list[dict[str, Any]]:
    """The newest top-level runs in the project."""
    client = Client()
    project_id = str(client.read_project(project_name=project()).id)
    host = client.api_url.replace("api.", "", 1).split("/api")[0].rstrip("/")

    async def collect() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
        async for run in client.runs.query(
            project_ids=[project_id], is_root=True, page_size=min(limit, 100),
            selects=FIELDS, min_start_time=since,
            include_subtree_usage=True,  # tokens used by the steps inside each run
        ):
            feedback = (run.feedback_stats or {}).get("user_score")
            rows.append(
                {
                    "time": run.start_time,
                    "name": run.name,
                    "status": str(run.status),
                    "seconds": run.latency_seconds,
                    "tokens": run.total_tokens or 0,
                    "thumbs": getattr(feedback, "avg", None) if feedback else None,
                    "error": run.error_preview or "",
                    "trace": f"{host}{run.app_path}" if run.app_path else "",
                }
            )
            if len(rows) >= limit:
                break
        return rows

    return asyncio.run(collect())


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seconds = sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    thumbs = [r["thumbs"] for r in rows if r["thumbs"] is not None]
    return {
        "runs": len(rows),
        "error_rate": sum(r["status"].lower() == "error" for r in rows) / len(rows) if rows else 0.0,
        "median_seconds": statistics.median(seconds) if seconds else 0.0,
        "p95_seconds": seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))] if seconds else 0.0,
        "tokens": sum(r["tokens"] for r in rows),
        "thumbs_up_rate": sum(thumbs) / len(thumbs) if thumbs else None,
    }
