import pytest
import time
import tempfile
import os
from unittest.mock import Mock, patch
from pathlib import Path

from tools.unifero import (
    UniferoTool, 
    duckduckgo_search, 
    _get_cache_dir,
    _get_cache_key,
    _get_cached_result,
    _save_to_cache,
    deep_search
)


def test_search_mode_monkeypatched(monkeypatch):
    # Mock duckduckgo_search and extract_doc_content_html in tools.unifero
    def fake_duckduckgo_search(query, limit=10):
        return ["https://example.com/page1", "https://example.com/page2"]

    def fake_extract(url, length=2000):
        return {"title": f"Title for {url}", "paragraphs": ["This is a paragraph about the page."], "content": "full content"}

    monkeypatch.setattr('tools.unifero.duckduckgo_search', fake_duckduckgo_search)
    monkeypatch.setattr('tools.unifero.extract_doc_content_html', fake_extract)

    tool = UniferoTool()
    params = {"mode": "search", "query": "test query", "limit": 2, "snippet_len": 50, "content_len": 100}
    out = tool.process_request(params)

    assert out['query'] == 'test query'
    assert len(out['results']) == 2
    assert out['results'][0]['url'] == 'https://example.com/page1'
    assert 'title' in out['results'][0]


def test_docs_mode_monkeypatched(monkeypatch):
    # Mock crawl_docs and extract_doc_content_html in tools.unifero
    def fake_crawl(base_url, limit=50):
        # return more than allowed to ensure limit enforced
        return [f"{base_url}/doc{i}" for i in range(1, 15)]

    def fake_extract(url, length=2000):
        return {"title": f"T {url}", "paragraphs": ["para"], "content": "X"}

    monkeypatch.setattr('tools.unifero.crawl_docs', fake_crawl)
    monkeypatch.setattr('tools.unifero.extract_doc_content_html', fake_extract)

    tool = UniferoTool()
    params = {"mode": "docs", "url": "https://example.com/docs", "limit": 20, "include_content": True}
    out = tool.process_request(params)

    # limit should be capped to 10 by process_request
    assert len(out['results']) <= 10
    for item in out['results']:
        assert 'url' in item
        assert 'title' in item


def test_cache_key_generation():
    """Test that cache keys are generated consistently."""
    key1 = _get_cache_key("test query", 5)
    key2 = _get_cache_key("test query", 5)
    key3 = _get_cache_key("different query", 5)
    key4 = _get_cache_key("test query", 10)
    
    # Same inputs should produce same key
    assert key1 == key2
    # Different inputs should produce different keys
    assert key1 != key3
    assert key1 != key4
    # Keys should be hexadecimal strings
    assert all(c in '0123456789abcdef' for c in key1)


def test_cache_directory_creation():
    """Test that cache directory is created properly."""
    cache_dir = _get_cache_dir()
    assert cache_dir.exists()
    assert cache_dir.is_dir()


def test_cache_save_and_retrieve(monkeypatch, tmp_path):
    """Test saving and retrieving from cache."""
    # Use temporary directory for testing
    monkeypatch.setattr('tools.unifero._get_cache_dir', lambda: tmp_path)
    monkeypatch.setenv('UNIFERO_CACHE_ENABLED', 'true')
    
    query = "test query"
    limit = 5
    result = {
        "query": query,
        "results": [
            {"url": "https://example.com", "title": "Test", "content": "Content"}
        ],
        "search_successful": True
    }
    
    # Save to cache
    _save_to_cache(query, limit, result)
    
    # Retrieve from cache
    cached = _get_cached_result(query, limit)
    
    assert cached is not None
    assert cached['query'] == query
    assert len(cached['results']) == 1
    assert cached['results'][0]['url'] == "https://example.com"


def test_cache_expiration(monkeypatch, tmp_path):
    """Test that expired cache entries are not returned."""
    monkeypatch.setattr('tools.unifero._get_cache_dir', lambda: tmp_path)
    monkeypatch.setattr('tools.unifero.CACHE_ENABLED', True)
    monkeypatch.setattr('tools.unifero.CACHE_TTL', 1)  # 1 second TTL
    
    query = "test query"
    limit = 5
    result = {
        "query": query,
        "results": [{"url": "https://example.com"}],
        "search_successful": True
    }
    
    # Save to cache
    _save_to_cache(query, limit, result)
    
    # Should retrieve immediately
    cached = _get_cached_result(query, limit)
    assert cached is not None
    
    # Wait for expiration
    time.sleep(1.5)
    
    # Should not retrieve after expiration
    cached_expired = _get_cached_result(query, limit)
    assert cached_expired is None


def test_cache_disabled(monkeypatch, tmp_path):
    """Test that cache is not used when disabled."""
    monkeypatch.setattr('tools.unifero._get_cache_dir', lambda: tmp_path)
    monkeypatch.setattr('tools.unifero.CACHE_ENABLED', False)
    
    query = "test query"
    limit = 5
    result = {
        "query": query,
        "results": [{"url": "https://example.com"}],
        "search_successful": True
    }
    
    # Try to save to cache
    _save_to_cache(query, limit, result)
    
    # Should not retrieve because cache is disabled
    cached = _get_cached_result(query, limit)
    assert cached is None


def test_empty_results_not_cached(monkeypatch, tmp_path):
    """Test that empty results are not cached."""
    monkeypatch.setattr('tools.unifero._get_cache_dir', lambda: tmp_path)
    monkeypatch.setenv('UNIFERO_CACHE_ENABLED', 'true')
    
    query = "test query"
    limit = 5
    result = {
        "query": query,
        "results": [],  # Empty results
        "search_successful": False
    }
    
    # Try to save empty result to cache
    _save_to_cache(query, limit, result)
    
    # Should not retrieve because empty results aren't cached
    cached = _get_cached_result(query, limit)
    assert cached is None


def test_retry_logic_with_timeout(monkeypatch):
    """Test that duckduckgo_search retries on timeout."""
    call_count = 0
    
    def mock_get_with_timeout(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            import requests
            raise requests.exceptions.Timeout("Connection timeout")
        # Return successful response on second attempt
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = '<html><a class="result__a" href="https://example.com">Test</a></html>'
        return mock_response
    
    # Patch the session.get method
    with patch('tools.unifero._build_session') as mock_session_builder:
        mock_session = Mock()
        mock_session.get = mock_get_with_timeout
        mock_session_builder.return_value = mock_session
        
        # Patch time.sleep to avoid actual delays in tests
        with patch('tools.unifero.time.sleep'):
            results = duckduckgo_search("test query", limit=5)
    
    # Should have retried and eventually succeeded
    assert call_count == 2
    assert len(results) > 0


def test_retry_logic_exhausted(monkeypatch):
    """Test that duckduckgo_search returns empty after all retries fail."""
    call_count = 0
    
    def mock_get_always_fails(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        import requests
        raise requests.exceptions.Timeout("Connection timeout")
    
    # Patch the session.get method
    with patch('tools.unifero._build_session') as mock_session_builder:
        mock_session = Mock()
        mock_session.get = mock_get_always_fails
        mock_session_builder.return_value = mock_session
        
        # Patch time.sleep to avoid actual delays in tests
        with patch('tools.unifero.time.sleep'):
            results = duckduckgo_search("test query", limit=5)
    
    # Should have tried RETRY_ATTEMPTS times
    assert call_count == 3  # Default RETRY_ATTEMPTS
    assert len(results) == 0


def test_deep_search_with_cache(monkeypatch, tmp_path):
    """Test that deep_search uses cache when available."""
    monkeypatch.setattr('tools.unifero._get_cache_dir', lambda: tmp_path)
    monkeypatch.setenv('UNIFERO_CACHE_ENABLED', 'true')
    
    # Mock functions
    def fake_duckduckgo_search(query, limit=10):
        return ["https://example.com/page1"]
    
    def fake_extract(url, length=2000):
        return {
            "title": f"Title for {url}", 
            "paragraphs": ["This is a paragraph."], 
            "content": "full content"
        }
    
    monkeypatch.setattr('tools.unifero.duckduckgo_search', fake_duckduckgo_search)
    monkeypatch.setattr('tools.unifero.extract_doc_content_html', fake_extract)
    
    query = "test query"
    
    # First call - should fetch and cache
    result1 = deep_search(query, limit=5)
    assert result1['cached'] is False
    assert len(result1['results']) == 1
    
    # Second call - should use cache
    result2 = deep_search(query, limit=5)
    assert result2['cached'] is True
    assert len(result2['results']) == 1


def test_deep_search_error_handling(monkeypatch):
    """Test that deep_search handles extraction errors gracefully."""
    def fake_duckduckgo_search(query, limit=10):
        return ["https://example.com/page1", "https://example.com/page2"]
    
    def fake_extract(url, length=2000):
        # First URL fails, second succeeds
        if "page1" in url:
            return None
        return {
            "title": "Success", 
            "paragraphs": ["Content"], 
            "content": "full content"
        }
    
    monkeypatch.setattr('tools.unifero.duckduckgo_search', fake_duckduckgo_search)
    monkeypatch.setattr('tools.unifero.extract_doc_content_html', fake_extract)
    
    result = deep_search("test query", limit=5)
    
    assert len(result['results']) == 2
    assert result['results'][0]['fetched'] is False
    assert result['results'][0]['error'] == "Failed to fetch or parse"
    assert result['results'][1]['fetched'] is True
    assert result['successful_extractions'] == 1
    assert result['failed_extractions'] == 1
    assert 'errors' in result


def test_deep_search_empty_results(monkeypatch, tmp_path):
    """Test deep_search behavior with no search results."""
    # Disable cache for this test to avoid interference
    monkeypatch.setattr('tools.unifero._get_cache_dir', lambda: tmp_path)
    monkeypatch.setattr('tools.unifero.CACHE_ENABLED', False)
    
    def fake_duckduckgo_search(query, limit=10):
        return []  # No results
    
    monkeypatch.setattr('tools.unifero.duckduckgo_search', fake_duckduckgo_search)
    
    result = deep_search("test query for empty", limit=5)
    
    assert result['query'] == "test query for empty"
    assert len(result['results']) == 0
    assert result['search_successful'] is False
    assert result['total_found'] == 0
