"""Add web pages to the library from the command line.

    python ingest.py                 # the starter articles
    python ingest.py URL [URL ...]
"""

import logging
import sys

from config import load_settings
from memory import GraphMemory
from rag import STARTER_URLS, Library


def main(urls: list[str]) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("rag").setLevel(logging.INFO)
    settings = load_settings()
    memory = GraphMemory(
        settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password, settings.neo4j_database
    )
    library = Library(memory.driver, memory.database)
    failures = 0
    for url in urls or STARTER_URLS:
        try:
            chunks = library.add_url(url)
            print(f"{'added' if chunks else 'unchanged'}: {url} ({chunks} chunks written)")
        except Exception as error:
            failures += 1
            print(f"failed: {url}: {error}", file=sys.stderr)
    memory.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
