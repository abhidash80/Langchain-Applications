"""Retrieval-augmented generation (RAG) on Neo4j. See PIPELINE.md for the diagrams.

    ingest: URL -> guard -> fetch -> parse -> changed? -> chunk -> embed -> store
    search: query -> vector + full-text search -> fusion -> rerank -> threshold

Embedding and reranking run locally, so neither uses API requests.
The library is shared by all profiles.
"""

import hashlib
import ipaddress
import logging
import re
import socket
import time
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from langsmith import traceable
from langchain_text_splitters import RecursiveCharacterTextSplitter
from neo4j import Driver
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

log = logging.getLogger("rag")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
DIMENSIONS = 384
VECTOR_INDEX = "rag_chunk_embedding"
TEXT_INDEX = "rag_chunk_text"
# MiniLM reads about 256 tokens and ignores the rest, so chunks are kept short.
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
MAX_PAGE_BYTES = 5_000_000
CANDIDATES = 15  # taken from each search before fusion and reranking
RESULTS = 4
# Reranker score below which a chunk is treated as unrelated. Check with evaluate.py.
MIN_RERANK_SCORE = -3.0

STARTER_URLS = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]


def check_public_url(url: str) -> None:
    """Refuse addresses on this machine or the local network."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a web address that starts with http:// or https://")
    for info in socket.getaddrinfo(parsed.hostname, None):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("That address is not on the public internet")


def fetch(url: str) -> bytes:
    """Download a web page, retrying temporary failures and checking every redirect."""
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.mount("http://", HTTPAdapter(max_retries=retry))
        for _ in range(5):
            check_public_url(url)
            response = session.get(
                url, timeout=30, allow_redirects=False, stream=True,
                headers={"User-Agent": "graph-memory-chatbot/1.0"},
            )
            if response.is_redirect:
                url = urljoin(url, response.headers["location"])
                continue
            response.raise_for_status()
            if "text" not in response.headers.get("content-type", ""):
                raise ValueError("Only web pages and plain text can be added")
            body = response.raw.read(MAX_PAGE_BYTES + 1, decode_content=True)
            if len(body) > MAX_PAGE_BYTES:
                raise ValueError("That page is too large")
            return body
    raise ValueError("Too many redirects")


def parse_page(body: bytes, fallback_title: str) -> tuple[str, str]:
    """Return the title and readable text, without navigation and scripts."""
    page = BeautifulSoup(body, "html.parser")
    title = page.title.get_text(strip=True) if page.title else ""
    for tag in page(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    content = page.find("article") or page.find("main") or page.body or page
    lines = (line.strip() for line in content.get_text("\n").splitlines())
    return (title or fallback_title), "\n".join(line for line in lines if line)


def split_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_text(text)


def content_hash(title: str, text: str) -> str:
    """Changes when the page or the way it is processed changes."""
    pipeline = f"{EMBEDDING_MODEL}|{CHUNK_CHARS}|{CHUNK_OVERLAP}"
    return hashlib.sha256(f"{pipeline}|{title}|{text}".encode()).hexdigest()


def fuse(*rankings: list[str], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: items ranked high in several lists come first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1 / (k + position + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Library:
    def __init__(self, driver: Driver, database: str):
        self.driver = driver
        self.database = database
        # Both models download once (about 90 MB each) and then load from disk.
        self.embedder = TextEmbedding(EMBEDDING_MODEL)
        self.reranker = TextCrossEncoder(RERANK_MODEL)
        self._run(
            "CREATE CONSTRAINT rag_document_url IF NOT EXISTS "
            "FOR (d:RagDocument) REQUIRE d.url IS UNIQUE"
        )
        self._run(
            f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:RagChunk) ON (c.embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS}, "
            "`vector.similarity_function`: 'cosine'}}"
        )
        self._run(
            f"CREATE FULLTEXT INDEX {TEXT_INDEX} IF NOT EXISTS FOR (c:RagChunk) ON EACH [c.text]"
        )
        self._run("CALL db.awaitIndexes(120)")

    def _run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        result = self.driver.execute_query(query, parameters_=params, database_=self.database)
        return [record.data() for record in result.records]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.embedder.embed(texts)]

    # Ingestion

    def add_url(self, url: str) -> int:
        """Index a page. Returns the chunks written, or 0 if it has not changed."""
        url = url.strip()
        started = time.perf_counter()
        title, text = parse_page(fetch(url), url)
        digest = content_hash(title, text)
        if self._run("MATCH (d:RagDocument {url: $url, hash: $hash}) RETURN 1", url=url, hash=digest):
            log.info("ingest unchanged url=%s", url)
            return 0
        texts = split_text(text)
        if not texts:
            raise ValueError("No readable text found on that page")
        chunks = [
            {"id": f"{digest[:16]}-{i}", "position": i, "text": chunk, "embedding": vector}
            for i, (chunk, vector) in enumerate(zip(texts, self._embed(texts)))
        ]
        # One query is one transaction, so a failure cannot leave a half-replaced document.
        self._run(
            """
            MERGE (d:RagDocument {url: $url})
            SET d.title = $title, d.hash = $hash, d.chunks = size($chunks),
                d.embedding_model = $model, d.ingested_at = datetime()
            WITH d
            CALL (d) { MATCH (d)-[:HAS_CHUNK]->(old) DETACH DELETE old }
            UNWIND $chunks AS chunk
            CREATE (d)-[:HAS_CHUNK]->(c:RagChunk)
            SET c = chunk
            """,
            url=url,
            title=title,
            hash=digest,
            model=EMBEDDING_MODEL,
            chunks=chunks,
        )
        log.info("ingest url=%s chunks=%d seconds=%.1f", url, len(chunks), time.perf_counter() - started)
        return len(chunks)

    def documents(self) -> list[dict[str, Any]]:
        return self._run(
            "MATCH (d:RagDocument) "
            "RETURN d.title AS title, d.url AS url, d.chunks AS chunks ORDER BY d.title"
        )

    def remove(self, url: str) -> None:
        self._run(
            "MATCH (d:RagDocument {url: $url}) "
            "OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c) DETACH DELETE d, c",
            url=url,
        )

    # Retrieval

    def _vector_search(self, query: str) -> list[dict[str, Any]]:
        return self._run(
            f"""
            CALL db.index.vector.queryNodes('{VECTOR_INDEX}', $k, $vector) YIELD node, score
            MATCH (d:RagDocument)-[:HAS_CHUNK]->(node)
            RETURN node.id AS id, d.title AS title, d.url AS url, node.text AS text
            ORDER BY score DESC
            """,
            k=CANDIDATES,
            vector=self._embed([query])[0],
        )

    def _text_search(self, query: str) -> list[dict[str, Any]]:
        # Only plain words are passed on, so the query cannot contain Lucene operators.
        words = " ".join(w for w in re.findall(r"\w+", query.lower()) if len(w) > 2)
        if not words:
            return []
        return self._run(
            f"""
            CALL db.index.fulltext.queryNodes('{TEXT_INDEX}', $words, {{limit: $k}})
            YIELD node, score
            MATCH (d:RagDocument)-[:HAS_CHUNK]->(node)
            RETURN node.id AS id, d.title AS title, d.url AS url, node.text AS text
            ORDER BY score DESC
            """,
            words=words,
            k=CANDIDATES,
        )

    @traceable(
        run_type="retriever",
        name="library_search",
        process_inputs=lambda inputs: {"query": inputs["query"]},
    )
    def search(self, query: str, k: int = RESULTS) -> list[dict[str, Any]]:
        """Return the chunks most relevant to the query, best first. May be empty."""
        started = time.perf_counter()
        by_meaning, by_words = self._vector_search(query), self._text_search(query)
        found = {hit["id"]: hit for hit in (*by_meaning, *by_words)}
        order = fuse([h["id"] for h in by_meaning], [h["id"] for h in by_words])[:CANDIDATES]
        candidates = [found[chunk_id] for chunk_id in order]
        if not candidates:
            return []
        scores = self.reranker.rerank(query, [hit["text"] for hit in candidates])
        ranked = sorted(
            ({**hit, "score": float(score)} for hit, score in zip(candidates, scores)),
            key=lambda hit: hit["score"],
            reverse=True,
        )
        results = [hit for hit in ranked if hit["score"] >= MIN_RERANK_SCORE][:k]
        log.info(
            "search vector=%d text=%d candidates=%d returned=%d best=%.2f seconds=%.2f",
            len(by_meaning), len(by_words), len(candidates), len(results),
            ranked[0]["score"], time.perf_counter() - started,
        )
        return results
