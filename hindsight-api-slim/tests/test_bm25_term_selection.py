"""IDF-aware BM25 query-term selection (native tsvector long-query timeout fix).

Two layers:
- Deterministic unit tests over the selection/fallback logic with a fake
  connection (no DB) — these always run.
- One pg0 integration test that reads real ``pg_stats`` document-frequency
  statistics, proving the catalog SQL keeps the rare (selective) term and drops
  the ubiquitous one.
"""

from __future__ import annotations

from uuid import uuid4

import asyncpg
import pytest

from hindsight_api.engine.search.bm25_term_selection import select_selective_bm25_tokens


class _RaisingConn:
    """Connection whose fetch must never be called."""

    async def fetch(self, *args, **kwargs):  # pragma: no cover - asserts if reached
        raise AssertionError("stats lookup should have been skipped")


class _StubConn:
    def __init__(self, rows=None, error=None):
        self._rows = rows or []
        self._error = error
        self.calls = 0

    async def fetch(self, *args, **kwargs):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._rows


def _row(ord_: int, df: float, has_lexeme: bool = True, has_stats: bool = True) -> dict:
    return {"ord": ord_, "df": df, "has_lexeme": has_lexeme, "has_stats": has_stats}


# --------------------------------------------------------------------------
# Fast paths — no stats lookup
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_under_cap_returns_unchanged_without_query():
    tokens = ["alpha", "beta", "gamma"]
    result = await select_selective_bm25_tokens(
        _RaisingConn(), tokens, schema="public", table="memory_units", language="english", max_terms=16
    )
    assert result is tokens


@pytest.mark.asyncio
async def test_zero_cap_disables_selection():
    tokens = ["alpha"] * 50
    result = await select_selective_bm25_tokens(
        _RaisingConn(), tokens, schema="public", table="memory_units", language="english", max_terms=0
    )
    assert result is tokens


# --------------------------------------------------------------------------
# Selection logic
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keeps_lowest_df_terms_preserving_order():
    tokens = ["common", "rare", "mid", "everywhere"]
    # df: everywhere(0.9) > common(0.5) > mid(0.2) > rare(0.01)
    rows = [_row(1, 0.5), _row(2, 0.01), _row(3, 0.2), _row(4, 0.9)]
    result = await select_selective_bm25_tokens(
        _StubConn(rows), tokens, schema="public", table="memory_units", language="english", max_terms=2
    )
    # Two lowest-df terms are "rare" and "mid"; returned in original order.
    assert result == ["rare", "mid"]


@pytest.mark.asyncio
async def test_drops_stopwords_before_counting():
    tokens = ["the", "rare", "common", "and"]
    rows = [
        _row(1, 0.0, has_lexeme=False),  # stopword -> no lexeme
        _row(2, 0.01),
        _row(3, 0.6),
        _row(4, 0.0, has_lexeme=False),  # stopword
    ]
    result = await select_selective_bm25_tokens(
        _StubConn(rows), tokens, schema="public", table="memory_units", language="english", max_terms=3
    )
    # Stopwords excluded entirely; only the two real terms survive.
    assert result == ["rare", "common"]


# --------------------------------------------------------------------------
# Document-frequency ceiling (HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ, #6953)
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_doc_freq_ceiling_prunes_short_query_under_cap():
    # A short query is never over the 16-term cap, so only the ceiling can prune it.
    tokens = ["use", "deadline", "recall", "openclaw", "the"]
    rows = [_row(1, 0.4), _row(2, 0.01), _row(3, 0.25), _row(4, 0.0), _row(5, 0.0, has_lexeme=False)]
    result = await select_selective_bm25_tokens(
        _StubConn(rows),
        tokens,
        schema="public",
        table="memory_units",
        language="english",
        max_terms=16,
        max_doc_freq=0.05,
    )
    assert result == ["deadline", "openclaw"]


@pytest.mark.asyncio
async def test_doc_freq_ceiling_keeps_rarest_when_all_terms_are_common():
    tokens = ["use", "recall", "hindsight"]
    rows = [_row(1, 0.4), _row(2, 0.25), _row(3, 0.3)]
    result = await select_selective_bm25_tokens(
        _StubConn(rows),
        tokens,
        schema="public",
        table="memory_units",
        language="english",
        max_terms=16,
        max_doc_freq=0.05,
    )
    assert result == ["recall"]


@pytest.mark.asyncio
async def test_doc_freq_ceiling_off_by_default_under_cap():
    tokens = ["use", "recall"]
    result = await select_selective_bm25_tokens(
        _RaisingConn(), tokens, schema="public", table="memory_units", language="english", max_terms=16
    )
    assert result is tokens


@pytest.mark.asyncio
async def test_doc_freq_ceiling_falls_back_to_all_tokens_on_lookup_error():
    tokens = ["use", "recall"]
    result = await select_selective_bm25_tokens(
        _StubConn(error=RuntimeError("boom")),
        tokens,
        schema="public",
        table="memory_units",
        language="english",
        max_terms=16,
        max_doc_freq=0.05,
    )
    assert result == tokens


# --------------------------------------------------------------------------
# Fallbacks — never block recall
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_falls_back_to_first_n_on_lookup_error():
    tokens = ["a", "b", "c", "d"]
    result = await select_selective_bm25_tokens(
        _StubConn(error=RuntimeError("boom")),
        tokens,
        schema="public",
        table="memory_units",
        language="english",
        max_terms=2,
    )
    assert result == ["a", "b"]


@pytest.mark.asyncio
async def test_falls_back_when_no_stats_rows():
    tokens = ["a", "b", "c", "d"]
    result = await select_selective_bm25_tokens(
        _StubConn(rows=[]), tokens, schema="public", table="memory_units", language="english", max_terms=2
    )
    assert result == ["a", "b"]


@pytest.mark.asyncio
async def test_all_stopwords_falls_back_to_first_n():
    tokens = ["the", "an", "of", "and"]
    rows = [_row(i + 1, 0.0, has_lexeme=False) for i in range(4)]
    result = await select_selective_bm25_tokens(
        _StubConn(rows), tokens, schema="public", table="memory_units", language="english", max_terms=2
    )
    assert result == ["the", "an"]


@pytest.mark.asyncio
async def test_empty_pg_stats_keeps_all_non_stopword_tokens():
    tokens = ["the", "alpha", "beta", "gamma", "delta", "cav0308"]
    rows = [
        _row(1, 0.0, has_lexeme=False, has_stats=False),
        _row(2, 0.0, has_lexeme=True, has_stats=False),
        _row(3, 0.0, has_lexeme=True, has_stats=False),
        _row(4, 0.0, has_lexeme=True, has_stats=False),
        _row(5, 0.0, has_lexeme=True, has_stats=False),
        _row(6, 0.0, has_lexeme=True, has_stats=False),
    ]
    result = await select_selective_bm25_tokens(
        _StubConn(rows), tokens, schema="public", table="memory_units", language="english", max_terms=2
    )
    assert result == ["alpha", "beta", "gamma", "delta", "cav0308"]


# --------------------------------------------------------------------------
# Integration — real pg_stats document frequencies
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_selects_rare_term_from_real_pg_stats(pg0_db_url):
    """End-to-end: ANALYZE populates per-lexeme frequencies; selection keeps the
    rare term and drops the ubiquitous one, using the same catalog SQL as prod."""
    table = f"mu_dfsel_{uuid4().hex[:8]}"
    conn = await asyncpg.connect(pg0_db_url)
    try:
        await conn.execute(f'CREATE TABLE public."{table}" (id serial primary key, search_vector tsvector)')
        # "ubiquitous" in every row; alpha/beta/gamma spread; "zzrareterm" in a few.
        for i in range(600):
            words = "ubiquitous alpha beta gamma" if i % 2 == 0 else "ubiquitous alpha delta epsilon"
            if i % 60 == 0:
                words += " zzrareterm"
            await conn.execute(
                f'INSERT INTO public."{table}" (search_vector) VALUES (to_tsvector($1::regconfig, $2))',
                "english",
                words,
            )
        await conn.execute(f'ANALYZE public."{table}"')

        tokens = ["ubiquitous", "alpha", "beta", "gamma", "delta", "epsilon", "zzrareterm"]
        kept = await select_selective_bm25_tokens(
            conn, tokens, schema="public", table=table, language="english", max_terms=2
        )

        assert "zzrareterm" in kept  # rarest term is kept
        assert "ubiquitous" not in kept  # most common term is dropped
        assert len(kept) == 2

        # Short query under the cap: only the document-frequency ceiling (#6953) prunes it.
        short = await select_selective_bm25_tokens(
            conn,
            ["ubiquitous", "zzrareterm"],
            schema="public",
            table=table,
            language="english",
            max_terms=16,
            max_doc_freq=0.5,
        )
        assert short == ["zzrareterm"]
    finally:
        await conn.execute(f'DROP TABLE IF EXISTS public."{table}"')
        await conn.close()


@pytest.mark.asyncio
async def test_ensure_native_search_vector_language_rebuilds_on_change(pg0_db_url, monkeypatch):
    from sqlalchemy import create_engine, text

    from hindsight_api.config import get_config
    from hindsight_api.migrations import _ensure_native_search_vector_language

    schema = f"sv_lang_{uuid4().hex[:8]}"
    engine = create_engine(pg0_db_url)
    try:
        with engine.connect() as conn:
            conn.execute(text(f"CREATE SCHEMA {schema}"))
            conn.execute(
                text(
                    f"""
                    CREATE TABLE {schema}.memory_units (
                        id uuid primary key,
                        fact_type text not null,
                        text text not null,
                        context text,
                        text_signals text,
                        search_vector tsvector
                    )
                    """
                )
            )
            conn.execute(
                text(
                    f"""
                    INSERT INTO {schema}.memory_units (id, fact_type, text, context, text_signals, search_vector)
                    VALUES (:id, 'world', 'Le fatture dei fornitori sono pagate', NULL, NULL,
                            to_tsvector('english', 'Le fatture dei fornitori sono pagate'))
                    """
                ),
                {"id": str(uuid4())},
            )
            conn.commit()

            from hindsight_api.config import clear_config_cache

            monkeypatch.setenv("HINDSIGHT_API_TEXT_SEARCH_EXTENSION", "native")
            monkeypatch.setenv("HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE", "italian")
            clear_config_cache()
            try:
                _ensure_native_search_vector_language(conn, schema)
            finally:
                monkeypatch.delenv("HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE", raising=False)
                clear_config_cache()

            matched = conn.execute(
                text(
                    f"SELECT search_vector @@ to_tsquery('italian', 'fattura & fornitore') FROM {schema}.memory_units"
                )
            ).scalar()
            assert matched is True

            comment = conn.execute(
                text(
                    """
                    SELECT col_description(c.oid, a.attnum)
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    JOIN pg_attribute a ON a.attrelid = c.oid AND a.attname = 'search_vector'
                    WHERE n.nspname = :schema AND c.relname = 'memory_units'
                    """
                ),
                {"schema": schema},
            ).scalar()
            assert comment == "native_language:italian"
    finally:
        with engine.connect() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
            conn.commit()
        engine.dispose()
