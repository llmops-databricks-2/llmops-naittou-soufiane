"""Tests for the hybrid search SQL: filters against the code preference."""

import pytest

from docs_curator.vector_search import CODE_BOOST, LakebasePgVectorManager


@pytest.fixture
def manager() -> LakebasePgVectorManager:
    """Build a manager that records its SQL instead of querying Lakebase."""
    manager = object.__new__(LakebasePgVectorManager)
    manager.table_name = "docs_chunks_synced"
    manager.text_expr = "to_tsvector('english', text)"
    manager.embed_query = lambda query: [0.1, 0.2]
    manager.executed = []
    manager._fetch = lambda sql, params: manager.executed.append((sql, params)) or []
    return manager


def test_prefer_code_boosts_without_filtering(manager: LakebasePgVectorManager) -> None:
    """Code chunks get CODE_BOOST and the others are still searched."""
    manager.hybrid_search("run_if values", prefer_code=True)
    sql, params = manager.executed[0]
    assert "has_code = %s" not in sql
    assert "has_code::int" in sql
    assert params[-2] == CODE_BOOST


def test_no_preference_adds_nothing(manager: LakebasePgVectorManager) -> None:
    """Without prefer_code the score is the plain hybrid score."""
    manager.hybrid_search("run_if values")
    assert manager.executed[0][1][-2] == 0.0


def test_has_code_filter_is_still_available(manager: LakebasePgVectorManager) -> None:
    """Notebooks comparing retrieval can still filter explicitly."""
    manager.hybrid_search("example", has_code=True)
    sql, params = manager.executed[0]
    assert "has_code = %s" in sql
    assert True in params
