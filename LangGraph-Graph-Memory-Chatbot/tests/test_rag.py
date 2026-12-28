"""Unit tests for the parts of the pipeline that need no database or model.

    python -m pytest tests
"""

import pytest

import rag


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://example.com", "http://127.0.0.1", "http://192.168.1.1",
     "http://169.254.169.254/latest", "http://10.0.0.5:7474"],
)
def test_url_guard_blocks_local_and_non_web_addresses(url):
    with pytest.raises(ValueError):
        rag.check_public_url(url)


def test_parser_keeps_article_text_and_drops_page_furniture():
    html = b"""<html><head><title>T</title><script>x()</script></head><body>
    <nav>Menu</nav><article><p>Real content</p></article><footer>Legal</footer></body></html>"""
    assert rag.parse_page(html, "fallback") == ("T", "Real content")


def test_parser_uses_fallback_title():
    assert rag.parse_page(b"<p>hi</p>", "fallback")[0] == "fallback"


def test_chunks_respect_the_size_limit():
    chunks = rag.split_text("word " * 1000)
    assert len(chunks) > 1
    assert all(len(chunk) <= rag.CHUNK_CHARS for chunk in chunks)


def test_hash_changes_with_content_and_chunking(monkeypatch):
    original = rag.content_hash("t", "a")
    assert rag.content_hash("t", "a") == original
    assert rag.content_hash("t", "b") != original
    monkeypatch.setattr(rag, "CHUNK_CHARS", 500)
    assert rag.content_hash("t", "a") != original


def test_fusion_prefers_items_found_by_both_searches():
    assert rag.fuse(["a", "b"], ["b", "c"])[0] == "b"
    assert rag.fuse([], []) == []
