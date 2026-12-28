"""Entry point for LangGraph Studio, a visual debugger. See langgraph.json.

    langgraph dev

Studio supplies its own checkpointer, so none is passed here. Facts saved while debugging go to
the profile "studio". To try the approval gates, set review_research or review_memory in the input.
"""

from agent import build_graph
from config import PREFERRED_MODELS, load_settings
from memory import GraphMemory
from rag import Library

settings = load_settings()
memory = GraphMemory(
    settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password, settings.neo4j_database
)
graph = build_graph(
    settings, memory, None, Library(memory.driver, memory.database),
    PREFERRED_MODELS[0], temperature=0.3, research=True,
)
