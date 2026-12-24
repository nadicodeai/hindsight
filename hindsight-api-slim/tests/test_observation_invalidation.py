"""
Tests for observation invalidation when source memories are deleted.

These tests verify that:
1. Observations are deleted (not just updated) when their source memories are removed
2. Remaining source memories are reset for re-consolidation (consolidated_at=NULL)
3. The clear_observations_for_memory method correctly clears observations and
   resets the target memory itself for re-consolidation
4. delete_bank(fact_type=...) also cleans up affected observations
"""

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api import RequestContext
from hindsight_api.engine.db_utils import acquire_with_retry
from hindsight_api.engine.memories import FactRecord, get_memories
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.schema import fq_table

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _insert_memory(
    memory: MemoryEngine,
    conn,
    bank_id: str,
    text: str,
    fact_type: str = "experience",
    document_id: str | None = None,
    chunk_id: str | None = None,
) -> uuid.UUID:
    """Seed one memory through the store, bypassing the LLM retain pipeline.

    Uses insert_facts rather than an INSERT INTO memory_units so the fixture seeds wherever
    memories actually live — a store that keeps them outside SQL never sees a raw row.
    """
    store = get_memories()
    fact = SimpleNamespace(
        fact_text=text,
        embedding=(await memory.embeddings.encode([text]))[0],
        fact_type=fact_type,
        tags=[],
        context=None,
        document_id=document_id,
        chunk_id=chunk_id,
        metadata=None,
        observation_scopes=None,
        entities=[],
        causal_relations=[],
        occurred_start=None,
        occurred_end=None,
        mentioned_at=None,
        attachment_ids=[],
    )
    unit_ids = await store.insert_facts(
        conn=conn, ops=memory._backend.ops, bank_id=bank_id, facts=[fact], document_id=document_id
    )
    # The raw insert this replaces stamped consolidated_at; keep that so these fixtures are a
    # consolidated baseline, not a backlog (several tests assert the reset back to NULL).
    await store.mark_consolidated(
        conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=unit_ids, when=datetime.now(timezone.utc)
    )
    return uuid.UUID(unit_ids[0])


async def _insert_observation(
    memory: MemoryEngine, conn, bank_id: str, text: str, source_memory_ids: list[uuid.UUID]
) -> uuid.UUID:
    """Seed one observation wherever the configured store keeps observations.

    Gated: the SQL store's upsert_observation is a no-op (the consolidator writes that row
    inline), so SQL is seeded with the insert it would have written.
    """
    store = get_memories()
    obs_id = uuid.uuid4()
    if not store.store_owned:
        await conn.execute(
            """
            INSERT INTO memory_units (
                id, bank_id, text, fact_type, event_date, source_memory_ids, proof_count, created_at, updated_at
            ) VALUES ($1, $2, $3, 'observation', NOW(), $4, $5, NOW(), NOW())
            """,
            obs_id,
            bank_id,
            text,
            source_memory_ids,
            len(source_memory_ids),
        )
    else:
        now = datetime.now(timezone.utc)
        await store.upsert_observation(
            conn=conn,
            bank_id=bank_id,
            record=FactRecord(
                unit_id=str(obs_id),
                text=text,
                embedding=(await memory.embeddings.encode([text]))[0],
                fact_type="observation",
                proof_count=len(source_memory_ids),
                source_memory_ids=[str(s) for s in source_memory_ids],
                event_date=now,
                created_at=now,
            ),
        )
    return obs_id


async def _get_observation_ids(conn, bank_id: str) -> list[str]:
    """Ids of the bank's observations, read from whichever store holds them."""
    store = get_memories()
    if not store.store_owned:
        rows = await conn.fetch(
            "SELECT id FROM memory_units WHERE bank_id = $1 AND fact_type = 'observation'",
            bank_id,
        )
        return [str(r["id"]) for r in rows]
    page = await store.scan_memories(
        conn=conn, fq_table=fq_table, bank_id=bank_id, fact_types=["observation"], limit=1_000_000
    )
    return [m.unit_id for m in page.memories]


async def _get_consolidated_at(conn, memory_id: uuid.UUID, bank_id: str | None = None):
    """A memory's consolidated marker. ``bank_id`` is required for a bank-partitioned store.

    Read directly because the marker is scheduler state the public read API does not expose."""
    store = get_memories()
    if not store.store_owned:
        return await conn.fetchval(
            "SELECT consolidated_at FROM memory_units WHERE id = $1",
            memory_id,
        )
    found = (
        await store.get_memories(conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=[str(memory_id)])
        if bank_id
        else []
    )
    return found[0].consolidated_at if found else None


async def _get_memory(conn, bank_id: str, memory_id):
    """One stored memory, read through the store — works for either backend."""
    store = get_memories()
    found = await store.get_memories(conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=[str(memory_id)])
    return found[0] if found else None


async def _count_surviving(conn, bank_id: str, memory_ids: list) -> int:
    """How many of these ids still exist, per the store that holds them."""
    store = get_memories()
    found = await store.get_memories(
        conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=[str(m) for m in memory_ids]
    )
    return len(found)


async def _ensure_bank(memory: MemoryEngine, bank_id: str, request_context: RequestContext):
    await memory.ensure_bank_profile(bank_id=bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: delete_memory_unit
# ---------------------------------------------------------------------------


class TestDeleteMemoryUnitObservationCleanup:
    @pytest.mark.asyncio
    async def test_deleting_source_memory_removes_observation(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Deleting a source memory removes observations derived from it."""
        bank_id = f"test-invalidate-del-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            m2 = await _insert_memory(memory, conn, bank_id, "Alice goes hiking every weekend.")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice enjoys hiking regularly.", [m1, m2])

        await memory.delete_memory_unit(str(m1), bank_id=bank_id, request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, "Observation should have been deleted"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_deleting_source_memory_resets_remaining_source_consolidated_at(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """After deleting a source memory, remaining source memories are reset for re-consolidation."""
        bank_id = f"test-invalidate-reset-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            m2 = await _insert_memory(memory, conn, bank_id, "Alice goes hiking every weekend.")
            await _insert_observation(memory, conn, bank_id, "Alice enjoys hiking regularly.", [m1, m2])

            # Verify m2 starts with consolidated_at set
            assert await _get_consolidated_at(conn, m2, bank_id) is not None

        # Patch out consolidation so it doesn't re-set consolidated_at before we can check it
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.delete_memory_unit(str(m1), bank_id=bank_id, request_context=request_context)

        async with pool.acquire() as conn:
            # m2 should have consolidated_at reset to NULL
            consolidated_at = await _get_consolidated_at(conn, m2, bank_id)
            assert consolidated_at is None, "Remaining source memory should be reset for re-consolidation"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_deleting_non_source_memory_leaves_observations_intact(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Deleting a memory that is not a source of any observation leaves observations unchanged."""
        bank_id = f"test-invalidate-noop-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            m2 = await _insert_memory(memory, conn, bank_id, "Alice goes hiking every weekend.")
            unrelated = await _insert_memory(memory, conn, bank_id, "Bob likes cycling.")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice enjoys hiking regularly.", [m1, m2])

        await memory.delete_memory_unit(str(unrelated), bank_id=bank_id, request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) in obs_ids, "Observation should remain untouched"
            # m1 and m2 should still be consolidated
            assert await _get_consolidated_at(conn, m1, bank_id) is not None
            assert await _get_consolidated_at(conn, m2, bank_id) is not None

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_deleting_sole_source_memory_removes_observation_no_remaining_reset(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """When an observation has only one source and it's deleted, observation is removed with no remaining memories to reset."""
        bank_id = f"test-invalidate-sole-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice enjoys hiking.", [m1])

        await memory.delete_memory_unit(str(m1), bank_id=bank_id, request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, "Observation should have been deleted"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_deleting_observation_type_memory_does_not_trigger_invalidation(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Deleting a memory with fact_type='observation' directly does not trigger invalidation logic."""
        bank_id = f"test-invalidate-obstype-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice enjoys hiking.", [m1])

        # Delete the observation directly (not the source memory)
        await memory.delete_memory_unit(str(obs_id), bank_id=bank_id, request_context=request_context)

        async with pool.acquire() as conn:
            # Source memory should still be consolidated (not reset)
            assert await _get_consolidated_at(conn, m1, bank_id) is not None
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: delete_document
# ---------------------------------------------------------------------------


class TestDeleteDocumentObservationCleanup:
    @pytest.mark.asyncio
    async def test_deleting_document_removes_observations(self, memory: MemoryEngine, request_context: RequestContext):
        """Deleting a document removes observations derived from its memory units."""
        bank_id = f"test-invalidate-doc-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()

        # Create a document and attach memories to it
        async with pool.acquire() as conn:
            doc_id = str(uuid.uuid4())  # documents.id is TEXT
            await conn.execute(
                """
                INSERT INTO documents (id, bank_id, original_text, content_hash, created_at, updated_at)
                VALUES ($1, $2, 'some doc', 'hash123', NOW(), NOW())
                """,
                doc_id,
                bank_id,
            )
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.", "experience", document_id=doc_id)
            m2 = await _insert_memory(
                memory, conn, bank_id, "Alice goes hiking every weekend.", "experience", document_id=doc_id
            )

            # Standalone memory (not in document)
            m3 = await _insert_memory(memory, conn, bank_id, "Alice is an avid outdoor person.")

            # Observation referencing both doc memories and the standalone memory
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice enjoys outdoor activities.", [m1, m2, m3])

        # Patch out consolidation so it doesn't re-set consolidated_at before we can check it
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.delete_document(str(doc_id), bank_id, request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, "Observation should have been deleted"

            # m3 (remaining source) should be reset for re-consolidation
            consolidated_at = await _get_consolidated_at(conn, m3, bank_id)
            assert consolidated_at is None, "Remaining source memory should be reset"

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: document upsert via retain pipeline (regression for orphan observations)
# ---------------------------------------------------------------------------


class TestDocumentUpsertObservationCleanup:
    """Regression: re-ingesting a document via the retain pipeline must clean up
    observations derived from the outgoing memory_units, the same way the
    explicit ``MemoryEngine.delete_document`` API does.

    Before the fix, ``fact_storage.handle_document_tracking`` deleted the
    document via FK cascade — removing the source memory_units silently — but
    never invalidated the dependent observations. They became orphans whose
    ``source_memory_ids`` arrays pointed at IDs that no longer existed in
    ``memory_units``.
    """

    @pytest.mark.asyncio
    async def test_upsert_document_removes_observations_from_outgoing_memories(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        from hindsight_api.engine.retain.fact_storage import handle_document_tracking

        bank_id = f"test-upsert-obs-cleanup-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        doc_id = str(uuid.uuid4())

        # Pre-populate: one document, two source memories under it, one
        # standalone memory not in the document, and an observation that joins
        # all three. After the upsert, the two doc memories should be gone
        # (cascade) AND the observation should be invalidated (the bug we're
        # fixing). The standalone memory should be reset for re-consolidation.
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO documents (id, bank_id, original_text, content_hash, created_at, updated_at)
                VALUES ($1, $2, 'old version', 'hash-old', NOW(), NOW())
                """,
                doc_id,
                bank_id,
            )
            doc_mem_a = await _insert_memory(memory, conn, bank_id, "Old fact A.", "experience", document_id=doc_id)
            doc_mem_b = await _insert_memory(memory, conn, bank_id, "Old fact B.", "experience", document_id=doc_id)
            standalone_mem = await _insert_memory(memory, conn, bank_id, "Standalone fact C.")
            obs_id = await _insert_observation(
                memory,
                conn,
                bank_id,
                "Aggregated observation joining doc + standalone facts.",
                [doc_mem_a, doc_mem_b, standalone_mem],
            )

        # Trigger the upsert path directly. ``handle_document_tracking`` is
        # what the retain orchestrator calls on every document re-ingest.
        # Pass ops=memory._backend.ops so the inner observation-cleanup query
        # selects the PG (native array) read path instead of falling back to
        # the Oracle junction-table path (which would query a non-existent
        # public.observation_sources relation under PG). The orchestrator
        # call sites in _streaming_retain_batch already do this via pool.ops.
        async with pool.acquire() as conn:
            async with conn.transaction():
                await handle_document_tracking(
                    conn,
                    bank_id=bank_id,
                    document_id=doc_id,
                    combined_content="new version replacing old facts",
                    is_first_batch=True,
                    retain_params=None,
                    document_tags=None,
                    ops=memory._backend.ops,
                    store_document_text=True,
                )

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, (
                "Observation derived from the outgoing memory_units should have been "
                "deleted during the upsert (regression: orphan observations were "
                "previously left behind because handle_document_tracking didn't call "
                "delete_stale_observations_for_memories)"
            )

            # The standalone memory survives (different document_id) and should
            # be reset for re-consolidation since one of its observations was
            # invalidated by the upsert.
            consolidated_at = await _get_consolidated_at(conn, standalone_mem, bank_id)
            assert consolidated_at is None, "Surviving co-source memory should be reset for re-consolidation"

            # The two doc-scoped memories are gone via FK cascade.
            doc_mem_count = await _count_surviving(conn, bank_id, [doc_mem_a, doc_mem_b])
            assert doc_mem_count == 0

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: delta retain chunk delete (regression for orphan observations, #3294)
# ---------------------------------------------------------------------------


async def _seed_chunked_document(memory: MemoryEngine, conn, bank_id: str, chunk_texts: list[str]) -> tuple[str, list]:
    """One document with ``len(chunk_texts)`` chunks, each owning one fact.

    Returns the document id and, per chunk, the (chunk_id, fact_id) it owns.
    """
    doc_id = str(uuid.uuid4())
    await conn.execute(
        """
        INSERT INTO documents (id, bank_id, original_text, content_hash, created_at, updated_at)
        VALUES ($1, $2, $3, 'hash-old', NOW(), NOW())
        """,
        doc_id,
        bank_id,
        "\n\n".join(chunk_texts),
    )
    seeded = []
    for idx, text in enumerate(chunk_texts):
        chunk_id = f"{bank_id}_{doc_id}_{idx}"
        await conn.execute(
            """
            INSERT INTO chunks (chunk_id, document_id, bank_id, chunk_index, chunk_text, content_hash)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            chunk_id,
            doc_id,
            bank_id,
            idx,
            text,
            f"chunk-hash-{idx}",
        )
        fact_id = await _insert_memory(memory, conn, bank_id, text, "experience", document_id=doc_id, chunk_id=chunk_id)
        seeded.append((chunk_id, fact_id))
    return doc_id, seeded


class TestDeltaChunkDeleteObservationCleanup:
    """Regression: delta retain drops facts by deleting their chunks, and that
    cascade must invalidate the observations derived from them.

    ``handle_document_tracking`` (full replace) sweeps observations before its
    delete, but the delta path never calls it — it upserts the document row and
    deletes the changed/removed chunks directly, cascading to memory_units. Every
    delta re-ingest therefore used to leave the observations of the changed chunks
    behind, valid and recallable, pointing at ids that no longer exist. Nothing
    could reach them afterwards: consolidation batches are built from facts, so an
    observation whose sources are all gone is never selected into a batch again.
    """

    @pytest.mark.asyncio
    async def test_chunk_delete_removes_observations_from_outgoing_memories(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """The observation of a deleted chunk's fact goes with it; its surviving
        co-source is requeued for re-consolidation."""
        from hindsight_api.engine.retain.chunk_storage import delete_chunks_by_ids

        bank_id = f"test-delta-obs-cleanup-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()

        async with pool.acquire() as conn:
            _doc_id, seeded = await _seed_chunked_document(
                memory, conn, bank_id, ["Alice works at Google.", "Bob works at Microsoft."]
            )
            (outgoing_chunk, outgoing_fact), (_kept_chunk, kept_fact) = seeded
            standalone_fact = await _insert_memory(memory, conn, bank_id, "Carol works at Netflix.")
            obs_id = await _insert_observation(
                memory,
                conn,
                bank_id,
                "The team is spread across Google, Microsoft and Netflix.",
                [outgoing_fact, kept_fact, standalone_fact],
            )

        async with pool.acquire() as conn:
            async with conn.transaction():
                invalidated = await delete_chunks_by_ids(conn, [outgoing_chunk], bank_id, ops=memory._backend.ops)

        assert invalidated == 1, "delete_chunks_by_ids should report the observation it invalidated"

        async with pool.acquire() as conn:
            assert str(obs_id) not in await _get_observation_ids(conn, bank_id), (
                "Observation derived from the deleted chunk's fact should have been invalidated "
                "(regression #3294: the delta path cascaded the fact away and left the orphan)"
            )
            assert await _count_surviving(conn, bank_id, [outgoing_fact]) == 0, "The chunk's fact is gone"
            # Both surviving co-sources lost an observation, so both are due for re-consolidation.
            for survivor in (kept_fact, standalone_fact):
                assert await _get_consolidated_at(conn, survivor, bank_id) is None, (
                    "Surviving co-source should be reset for re-consolidation"
                )

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_chunk_delete_keeps_observations_of_unchanged_chunks(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Precision: an observation sourced only from chunks that stay is untouched.

        A sweep keyed on the document rather than on the deleted chunks would take
        this one too — and needlessly requeue the whole document for consolidation
        on every small edit, which is exactly the case delta retain exists for.
        """
        from hindsight_api.engine.retain.chunk_storage import delete_chunks_by_ids

        bank_id = f"test-delta-obs-keep-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()

        async with pool.acquire() as conn:
            _doc_id, seeded = await _seed_chunked_document(
                memory, conn, bank_id, ["Alice works at Google.", "Bob works at Microsoft."]
            )
            (outgoing_chunk, _outgoing_fact), (_kept_chunk, kept_fact) = seeded
            kept_obs = await _insert_observation(memory, conn, bank_id, "Bob is at Microsoft.", [kept_fact])

        async with pool.acquire() as conn:
            async with conn.transaction():
                invalidated = await delete_chunks_by_ids(conn, [outgoing_chunk], bank_id, ops=memory._backend.ops)

        assert invalidated == 0, "No observation of the surviving chunk should have been touched"

        async with pool.acquire() as conn:
            assert str(kept_obs) in await _get_observation_ids(conn, bank_id), (
                "Observation of an unchanged chunk must survive the delta delete"
            )
            assert await _get_consolidated_at(conn, kept_fact, bank_id) is not None, (
                "An untouched fact must not be requeued for consolidation"
            )

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_chunk_delete_sweeps_every_deleted_chunk(self, memory: MemoryEngine, request_context: RequestContext):
        """Multiple chunks in one call: each one's observations are swept.

        The reporter's bank lost the observations of a whole document at once
        (25 fully orphaned from a single replace), so the sweep must cover the
        entire ``chunks_to_delete`` list, not just the first entry.
        """
        from hindsight_api.engine.retain.chunk_storage import delete_chunks_by_ids

        bank_id = f"test-delta-obs-multi-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()

        async with pool.acquire() as conn:
            _doc_id, seeded = await _seed_chunked_document(
                memory,
                conn,
                bank_id,
                ["Alice works at Google.", "Bob works at Microsoft.", "Dan works at Apple."],
            )
            observations = [
                await _insert_observation(memory, conn, bank_id, f"Observation of chunk {i}.", [fact])
                for i, (_chunk, fact) in enumerate(seeded)
            ]

        async with pool.acquire() as conn:
            async with conn.transaction():
                invalidated = await delete_chunks_by_ids(
                    conn, [chunk for chunk, _fact in seeded], bank_id, ops=memory._backend.ops
                )

        assert invalidated == 3

        async with pool.acquire() as conn:
            remaining = await _get_observation_ids(conn, bank_id)
            assert [o for o in observations if str(o) in remaining] == [], (
                "Every deleted chunk's observations should be swept, not just the first chunk's"
            )

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: delete_bank with fact_type filter
# ---------------------------------------------------------------------------


class TestDeleteBankByTypeObservationCleanup:
    @pytest.mark.asyncio
    async def test_clearing_experience_memories_removes_affected_observations(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Clearing all experience memories removes observations sourced from them."""
        bank_id = f"test-invalidate-banktype-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            exp1 = await _insert_memory(memory, conn, bank_id, "Alice went hiking last week.", "experience")
            world1 = await _insert_memory(memory, conn, bank_id, "Alice is a hiker.", "world")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is a regular hiker.", [exp1, world1])

        # Patch out consolidation so it doesn't re-set consolidated_at before we can check it
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.delete_bank(bank_id, fact_type="experience", request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, "Observation should have been deleted"

            # world1 (remaining source) should be reset for re-consolidation
            consolidated_at = await _get_consolidated_at(conn, world1, bank_id)
            assert consolidated_at is None, "World memory should be reset for re-consolidation"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_clearing_unrelated_type_leaves_observations_intact(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Clearing memories of a type that is not a source of any observation leaves observations untouched."""
        bank_id = f"test-invalidate-banktype-noop-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            world1 = await _insert_memory(memory, conn, bank_id, "Alice is a hiker.", "world")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is a regular hiker.", [world1])

        # Deleting 'experience' type should not affect observations sourced only from 'world'
        await memory.delete_bank(bank_id, fact_type="experience", request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) in obs_ids, "Observation should remain untouched"

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: clear_observations_for_memory
# ---------------------------------------------------------------------------


class TestClearObservationsForMemory:
    @pytest.mark.asyncio
    async def test_clears_observations_and_resets_all_source_memories(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Clearing observations for a memory deletes them and resets all related source memories."""
        bank_id = f"test-clear-obs-mem-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            m2 = await _insert_memory(memory, conn, bank_id, "Alice hikes every weekend.")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is an avid hiker.", [m1, m2])

        # Patch out consolidation so it doesn't re-set consolidated_at before we can check it
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            result = await memory.clear_observations_for_memory(bank_id, str(m1), request_context=request_context)

        assert result["deleted_count"] == 1

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, "Observation should be deleted"

            # Both m1 (target) and m2 (remaining source) should be reset
            assert await _get_consolidated_at(conn, m1, bank_id) is None, "Target memory should be reset"
            assert await _get_consolidated_at(conn, m2, bank_id) is None, "Remaining source should be reset"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_no_observations_still_resets_memory(self, memory: MemoryEngine, request_context: RequestContext):
        """With no observations to delete, the memory is still reset and re-consolidation queued (#5731)."""
        bank_id = f"test-clear-obs-noop-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as submit:
            result = await memory.clear_observations_for_memory(bank_id, str(m1), request_context=request_context)

        assert result["deleted_count"] == 0
        submit.assert_awaited_once()

        async with pool.acquire() as conn:
            assert await _get_consolidated_at(conn, m1, bank_id) is None

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_http_clear_with_no_observations_resets_memory(
        self, memory: MemoryEngine, api_client, request_context: RequestContext
    ):
        """The documented route resets the memory even when it had no observations (#5731)."""
        bank_id = f"test-clear-obs-http-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as submit:
            resp = await api_client.delete(f"/v1/default/banks/{bank_id}/memories/{m1}/observations")

        assert resp.status_code == 200
        assert resp.json() == {"deleted_count": 0}
        submit.assert_awaited_once()

        async with pool.acquire() as conn:
            assert await _get_consolidated_at(conn, m1, bank_id) is None

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_only_clears_observations_referencing_target_memory(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Clearing observations for m1 does not affect observations that only reference m2."""
        bank_id = f"test-clear-obs-selective-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            m2 = await _insert_memory(memory, conn, bank_id, "Alice hikes every weekend.")
            m3 = await _insert_memory(memory, conn, bank_id, "Alice climbed a mountain.")

            obs1_id = await _insert_observation(memory, conn, bank_id, "Alice is an avid hiker.", [m1, m2])
            obs2_id = await _insert_observation(memory, conn, bank_id, "Alice is a mountaineer.", [m3])

        result = await memory.clear_observations_for_memory(bank_id, str(m1), request_context=request_context)

        assert result["deleted_count"] == 1

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs1_id) not in obs_ids, "obs1 (references m1) should be deleted"
            assert str(obs2_id) in obs_ids, "obs2 (does not reference m1) should remain"

            # m3 should still be consolidated
            assert await _get_consolidated_at(conn, m3, bank_id) is not None

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_multiple_observations_for_same_memory_all_cleared(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """All observations referencing the target memory are cleared in one call."""
        bank_id = f"test-clear-obs-multi-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            m1 = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
            m2 = await _insert_memory(memory, conn, bank_id, "Alice hikes every weekend.")

            obs1_id = await _insert_observation(memory, conn, bank_id, "Alice hikes often.", [m1])
            obs2_id = await _insert_observation(memory, conn, bank_id, "Alice is outdoorsy.", [m1, m2])

        # Patch out consolidation so it doesn't re-set consolidated_at before we can check it
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            result = await memory.clear_observations_for_memory(bank_id, str(m1), request_context=request_context)

        assert result["deleted_count"] == 2

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs1_id) not in obs_ids
            assert str(obs2_id) not in obs_ids

            # m1 and m2 should both be reset
            assert await _get_consolidated_at(conn, m1, bank_id) is None
            assert await _get_consolidated_at(conn, m2, bank_id) is None

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: update_document
# ---------------------------------------------------------------------------


async def _insert_document_with_memories(
    memory: MemoryEngine, conn, bank_id: str, doc_id: str, memories: list[tuple[str, str]]
) -> list[uuid.UUID]:
    """Insert a document and attach memory units to it. Returns list of memory UUIDs.

    The document goes wherever the store keeps it, and the memories go through the store,
    attached via document_id at insert time. `documents` is a store table (#4969): a store that
    owns its bank keeps the record itself and never reads the SQL row, so seeding the row here
    left every one of these tests updating a document the engine reports as not found.
    """
    from hindsight_api.engine.memories import get_memories

    store = get_memories()
    if store.store_owned_for(bank_id):
        await store.put_document(
            bank_id=bank_id,
            document_id=doc_id,
            content_hash="hash123",
            original_text="some doc",
            chunk_texts=[],
        )
    else:
        await conn.execute(
            """
            INSERT INTO documents (id, bank_id, original_text, content_hash, created_at, updated_at)
            VALUES ($1, $2, 'some doc', 'hash123', NOW(), NOW())
            """,
            doc_id,
            bank_id,
        )
    mem_ids = []
    for text, fact_type in memories:
        mem_ids.append(await _insert_memory(memory, conn, bank_id, text, fact_type, document_id=doc_id))
    return mem_ids


class TestUpdateDocumentTagsObservationCleanup:
    @pytest.mark.asyncio
    async def test_update_tags_returns_updated_document(self, memory: MemoryEngine, request_context: RequestContext):
        """update_document returns the updated document with new tags."""
        bank_id = f"test-tag-update-basic-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            await _insert_document_with_memories(memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")])

        result = await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)

        assert result is True

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_returns_none_for_missing_document(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """update_document returns False when document does not exist."""
        bank_id = f"test-tag-update-missing-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        result = await memory.update_document("nonexistent-doc", bank_id, tags=["tag"], request_context=request_context)

        assert result is False

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_propagates_to_memory_units(self, memory: MemoryEngine, request_context: RequestContext):
        """Changing document tags also updates all associated memory unit tags."""
        bank_id = f"test-tag-update-propagate-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience"), ("Alice hikes weekly.", "world")]
            )

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)

        async with pool.acquire() as conn:
            for mem_id in mem_ids:
                stored_mem = await _get_memory(conn, bank_id, mem_id)
                assert list(stored_mem.tags) == ["new-tag"], f"Memory unit {mem_id} should have updated tags"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_invalidates_observations(self, memory: MemoryEngine, request_context: RequestContext):
        """Observations referencing the document's memory units are deleted on tag change."""
        bank_id = f"test-tag-update-obs-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is a hiker.", mem_ids)

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, "Observation should have been invalidated"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_resets_consolidated_at_on_affected_units(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Affected memory units get consolidated_at reset for re-consolidation under new tags."""
        bank_id = f"test-tag-update-reset-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )
            await _insert_observation(memory, conn, bank_id, "Alice is a hiker.", mem_ids)

            # Verify memory starts consolidated
            assert await _get_consolidated_at(conn, mem_ids[0], bank_id) is not None

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)

        async with pool.acquire() as conn:
            consolidated_at = await _get_consolidated_at(conn, mem_ids[0], bank_id)
            assert consolidated_at is None, "Memory unit should be reset for re-consolidation"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_triggers_consolidation_when_observations_invalidated(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """submit_async_consolidation is called when observations are invalidated."""
        bank_id = f"test-tag-update-cons-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )
            await _insert_observation(memory, conn, bank_id, "Alice is a hiker.", mem_ids)

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
            await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)
            mock_consolidate.assert_awaited_once()

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_requeues_moved_memories_without_observations(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """A retag that moves a memory's scope requeues it and submits consolidation even when no
        observation was built on it: it was consolidated under a scope it no longer writes to,
        and has never been tried in the new one (#5309). This used to submit nothing."""
        bank_id = f"test-tag-update-nocons-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            doc_mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )
            # No observations inserted

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
            await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)
            mock_consolidate.assert_awaited_once()

        async with pool.acquire() as conn:
            for mem_id in doc_mem_ids:
                assert await _get_consolidated_at(conn, mem_id, bank_id) is None

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_resets_co_source_memories_from_other_documents(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Co-source memories from other documents that shared an invalidated observation are also reset."""
        bank_id = f"test-tag-update-cosource-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            doc_mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )
            # Unrelated memory from another document — co-sourced in the same observation
            other_mem = await _insert_memory(memory, conn, bank_id, "Alice also rock-climbs.")
            obs_id = await _insert_observation(
                memory, conn, bank_id, "Alice loves outdoor activities.", doc_mem_ids + [other_mem]
            )

            # Verify other_mem starts consolidated
            assert await _get_consolidated_at(conn, other_mem, bank_id) is not None

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(obs_id) not in obs_ids, "Observation should have been invalidated"

            # other_mem (co-source from another document) must also be reset
            consolidated_at = await _get_consolidated_at(conn, other_mem, bank_id)
            assert consolidated_at is None, "Co-source memory from other document should be reset"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_repatching_identical_tags_invalidates_nothing(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """A PATCH re-sending the tags the document already has must not run the cascade.

        This is what an idempotent tag-normalisation sweep does on its second run. The
        retag cascade reaches past the document — it requeues every co-source of every
        observation it deletes — so paying it for a no-op re-consolidates a large slice
        of the bank for a write that changes nothing.
        """
        bank_id = f"test-tag-update-noop-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            doc_mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )
            other_mem = await _insert_memory(memory, conn, bank_id, "Alice also rock-climbs.")

        # First PATCH is a real change and is expected to invalidate.
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(
                doc_id, bank_id, tags=["kind:handoff", "pickup"], request_context=request_context
            )

        # Rebuild the observation the way consolidation would have — including marking the
        # document's memories consolidated again, which the first PATCH requeued — then re-send
        # the SAME tags.
        async with pool.acquire() as conn:
            obs_id = await _insert_observation(
                memory, conn, bank_id, "Alice loves outdoor activities.", doc_mem_ids + [other_mem]
            )
            await get_memories().mark_consolidated(
                conn=conn,
                fq_table=fq_table,
                bank_id=bank_id,
                unit_ids=[str(m) for m in doc_mem_ids],
                when=datetime.now(timezone.utc),
            )
            assert await _get_consolidated_at(conn, other_mem, bank_id) is not None

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
            result = await memory.update_document(
                doc_id, bank_id, tags=["kind:handoff", "pickup"], request_context=request_context
            )
            assert result is True, "A no-op retag still updates the document and reports success"
            mock_consolidate.assert_not_awaited()

        async with pool.acquire() as conn:
            assert str(obs_id) in await _get_observation_ids(conn, bank_id), (
                "Observation must survive a PATCH that does not change the tag set"
            )
            assert await _get_consolidated_at(conn, other_mem, bank_id) is not None, (
                "Co-source memory must not be requeued by a no-op retag"
            )
            for mem_id in doc_mem_ids:
                assert await _get_consolidated_at(conn, mem_id, bank_id) is not None, (
                    "Document's own memories must not be requeued by a no-op retag"
                )

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_reordered_tags_are_not_a_change(self, memory: MemoryEngine, request_context: RequestContext):
        """Tags are compared as a set: a reordered array changes nothing consolidation can see."""
        bank_id = f"test-tag-update-reorder-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            doc_mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["a", "b", "c"], request_context=request_context)

        async with pool.acquire() as conn:
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is outdoorsy.", doc_mem_ids)

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
            await memory.update_document(doc_id, bank_id, tags=["c", "a", "b"], request_context=request_context)
            mock_consolidate.assert_not_awaited()

        async with pool.acquire() as conn:
            assert str(obs_id) in await _get_observation_ids(conn, bank_id)

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_partial_tag_overlap_still_invalidates(self, memory: MemoryEngine, request_context: RequestContext):
        """The no-op guard is exact: a tag set that differs at all still runs the cascade."""
        bank_id = f"test-tag-update-changed-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            doc_mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["a", "b"], request_context=request_context)

        async with pool.acquire() as conn:
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is outdoorsy.", doc_mem_ids)

        # Adding one tag to the existing set is a real change.
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
            await memory.update_document(doc_id, bank_id, tags=["a", "b", "c"], request_context=request_context)
            mock_consolidate.assert_awaited()

        async with pool.acquire() as conn:
            assert str(obs_id) not in await _get_observation_ids(conn, bank_id)
            for mem_id in doc_mem_ids:
                assert await _get_consolidated_at(conn, mem_id, bank_id) is None

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_empty_tags_clears_them(self, memory: MemoryEngine, request_context: RequestContext):
        """``tags=[]`` is a real update: it clears the document's tags and its units'.

        The array is a REPLACEMENT, never a merge, so an empty one is how a caller drops
        every tag. Every guard on the path is written ``is not None`` rather than a
        truthiness check precisely so the empty list survives it — this test is what stops
        one of them regressing to ``if tags:`` and turning a clear into a silent no-op.
        """
        bank_id = f"test-tag-update-clear-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            doc_mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["a", "b"], request_context=request_context)

        async with pool.acquire() as conn:
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is outdoorsy.", doc_mem_ids)

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
            assert await memory.update_document(doc_id, bank_id, tags=[], request_context=request_context)
            mock_consolidate.assert_awaited()

        document = await memory.get_document(doc_id, bank_id, request_context=request_context)
        assert list(document["tags"] or []) == [], document["tags"]

        async with pool.acquire() as conn:
            for mem_id in doc_mem_ids:
                stored_mem = await _get_memory(conn, bank_id, mem_id)
                assert list(stored_mem.tags or []) == [], f"Memory unit {mem_id} should have no tags left"
            # Clearing is a tag CHANGE like any other, so it runs the same cascade.
            assert str(obs_id) not in await _get_observation_ids(conn, bank_id)
            for mem_id in doc_mem_ids:
                assert await _get_consolidated_at(conn, mem_id, bank_id) is None

        # And clearing tags on a document that already has none is the no-op the set
        # comparison promises — not a second round of re-consolidation.
        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
            assert await memory.update_document(doc_id, bank_id, tags=[], request_context=request_context)
            mock_consolidate.assert_not_awaited()

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_patch_endpoint_accepts_empty_tags(
        self, memory: MemoryEngine, api_client, request_context: RequestContext
    ):
        """PATCH ``{"tags": []}`` clears the tags; only a MISSING ``tags`` is a 422.

        The route rejects "no field provided" with ``body.tags is None``. An empty list is
        a provided value, and the documented way to drop every tag, so it must reach the
        engine rather than trip the guard.
        """
        bank_id = f"test-tag-patch-empty-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            await _insert_document_with_memories(memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")])

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["a", "b"], request_context=request_context)

            resp = await api_client.patch(f"/v1/default/banks/{bank_id}/documents/{doc_id}", json={"tags": []})
        assert resp.status_code == 200, resp.text

        document = await memory.get_document(doc_id, bank_id, request_context=request_context)
        assert list(document["tags"] or []) == [], document["tags"]

        # An omitted `tags` is still the "nothing to update" 422.
        resp = await api_client.patch(f"/v1/default/banks/{bank_id}/documents/{doc_id}", json={})
        assert resp.status_code == 422, resp.text

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_tag_change_stamps_memory_units_updated_at(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """A real retag stamps the units' ``updated_at``; a no-op retag leaves it alone."""
        store = get_memories()
        if store.store_owned:
            pytest.skip("updated_at is a SQL memory_units column")

        bank_id = f"test-tag-update-stamp-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            doc_mem_ids = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )

        async def _updated_at():
            async with pool.acquire() as conn:
                return await conn.fetchval("SELECT updated_at FROM memory_units WHERE id = $1", doc_mem_ids[0])

        before = await _updated_at()

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["a"], request_context=request_context)
        after_change = await _updated_at()
        assert after_change > before, "A tag change must stamp the memory unit's updated_at"

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["a"], request_context=request_context)
        assert await _updated_at() == after_change, "A no-op retag must not restamp updated_at"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_tags_does_not_affect_unrelated_observations(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Observations referencing memories from a different document are not affected."""
        bank_id = f"test-tag-update-unrelated-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        pool = await memory._get_pool()
        async with pool.acquire() as conn:
            doc_id = f"doc-{uuid.uuid4().hex[:8]}"
            await _insert_document_with_memories(memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")])
            # Unrelated memory not in the document
            unrelated = await _insert_memory(memory, conn, bank_id, "Bob likes cycling.")
            unrelated_obs_id = await _insert_observation(memory, conn, bank_id, "Bob is a cyclist.", [unrelated])

        with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
            await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)

        async with pool.acquire() as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
            assert str(unrelated_obs_id) in obs_ids, "Unrelated observation should remain untouched"

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: consolidation-vs-delete race — filtering stale source_memory_ids
# ---------------------------------------------------------------------------


class TestConsolidationSourceMemoryFiltering:
    """
    When a source memory is deleted concurrently with consolidation, the
    observation must not be written referencing the dead uuid. We exercise
    the guard by calling the consolidator helpers directly with a deleted
    source id in the input list.
    """

    @pytest.mark.asyncio
    async def test_create_observation_filters_deleted_source_memories(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        from tests.consolidation_actions import create_observation as _create_observation_directly

        bank_id = f"test-race-create-filter-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        # The helper now self-acquires a short-lived connection (the embed runs off-connection),
        # so we pass the backend, not a conn.
        backend = await memory._get_backend()
        async with acquire_with_retry(backend) as conn:
            live = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
        dead = uuid.uuid4()  # never existed — stands in for a concurrently deleted source

        result = await _create_observation_directly(
            pool=backend,
            memory_engine=memory,
            bank_id=bank_id,
            source_memory_ids=[live, dead],
            observation_text="Alice enjoys hiking regularly.",
        )

        assert result["action"] == "created"
        async with acquire_with_retry(backend) as conn:
            stored = (await _get_memory(conn, bank_id, result["observation_id"])).source_memory_ids
        stored_set = {str(s) for s in stored}
        assert str(live) in stored_set
        assert str(dead) not in stored_set, "Deleted source must not appear in stored observation"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_create_observation_counts_each_live_source_once(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """proof_count is the number of distinct live sources, not a literal 1 (#4955)."""
        from tests.consolidation_actions import create_observation as _create_observation_directly

        bank_id = f"test-create-proof-count-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        backend = await memory._get_backend()
        async with acquire_with_retry(backend) as conn:
            a = await _insert_memory(memory, conn, bank_id, "Alice changed the timeout in app.yaml.")
            b = await _insert_memory(memory, conn, bank_id, "Alice changed the retry count in app.yaml.")
            c = await _insert_memory(memory, conn, bank_id, "Alice changed the log level in app.yaml.")
        dead = uuid.uuid4()

        result = await _create_observation_directly(
            pool=backend,
            memory_engine=memory,
            bank_id=bank_id,
            source_memory_ids=[a, b, a, dead, c],
            observation_text="Alice keeps tuning app.yaml.",
        )

        assert result["action"] == "created"
        async with acquire_with_retry(backend) as conn:
            stored = await _get_memory(conn, bank_id, result["observation_id"])
        assert [str(s) for s in stored.source_memory_ids] == [str(a), str(b), str(c)]
        assert stored.proof_count == 3

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_create_observation_skipped_when_all_sources_deleted(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        from tests.consolidation_actions import create_observation as _create_observation_directly

        bank_id = f"test-race-create-skip-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        backend = await memory._get_backend()
        result = await _create_observation_directly(
            pool=backend,
            memory_engine=memory,
            bank_id=bank_id,
            source_memory_ids=[uuid.uuid4(), uuid.uuid4()],
            observation_text="All sources gone.",
        )

        assert result["action"] == "skipped"
        assert result["reason"] == "sources_deleted"

        async with acquire_with_retry(backend) as conn:
            obs_ids = await _get_observation_ids(conn, bank_id)
        assert obs_ids == [], "No observation row should exist"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_update_observation_skipped_when_all_new_sources_deleted(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        from hindsight_api.engine.response_models import MemoryFact
        from tests.consolidation_actions import execute_update_action as _execute_update_action

        bank_id = f"test-race-update-skip-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        backend = await memory._get_backend()
        async with acquire_with_retry(backend) as conn:
            original_source = await _insert_memory(memory, conn, bank_id, "Alice hikes.")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is a hiker.", [original_source])
        original_text = "Alice is a hiker."

        observation_model = MemoryFact(
            id=str(obs_id),
            text=original_text,
            fact_type="observation",
            source_fact_ids=[str(original_source)],
            tags=[],
        )

        result = await _execute_update_action(
            pool=backend,
            memory_engine=memory,
            bank_id=bank_id,
            source_memory_ids=[uuid.uuid4(), uuid.uuid4()],  # all dead
            observation_id=str(obs_id),
            new_text="This update must not land.",
            observations=[observation_model],
        )
        assert result is None, "a skipped update returns None so the caller runs no follow-on dedup"

        async with acquire_with_retry(backend) as conn:
            row = await _get_memory(conn, bank_id, obs_id)
        assert row.text == original_text, "Observation text must not change"
        stored_sources = {str(s) for s in row.source_memory_ids}
        assert stored_sources == {str(original_source)}, "Dead sources must not be appended"

        await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    # Asserts the in-transaction `FOR SHARE` liveness skip — a Postgres row-locking mechanism. The
    # store-owned path re-checks liveness through the store instead, so there is no lock to observe.
    @pytest.mark.memory_backend_incompatible
    async def test_update_observation_skipped_when_source_deleted_after_preflight(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        # The preflight sees the source live, but it is deleted while the embedder runs
        # off-connection. The authoritative in-txn FOR SHARE liveness guard (not the preflight) must
        # then skip the update, so a dead source is never written back into the observation.
        from hindsight_api.engine.response_models import MemoryFact
        from tests.consolidation_actions import execute_update_action as _execute_update_action

        bank_id = f"test-race-update-inflight-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)

        backend = await memory._get_backend()
        async with acquire_with_retry(backend) as conn:
            source = await _insert_memory(memory, conn, bank_id, "Alice hikes.")
            obs_id = await _insert_observation(memory, conn, bank_id, "Alice is a hiker.", [source])
        original_text = "Alice is a hiker."

        observation_model = MemoryFact(
            id=str(obs_id),
            text=original_text,
            fact_type="observation",
            source_fact_ids=[str(source)],
            tags=[],
        )

        deleted = {"done": False}

        async def _embed_spy(_embeddings, _texts):
            # Delete the (preflight-live) source DURING the off-connection embed, so only the in-txn
            # FOR SHARE guard can catch it.
            if not deleted["done"]:
                deleted["done"] = True
                async with acquire_with_retry(backend) as c:
                    await c.execute("DELETE FROM memory_units WHERE id = $1", source)
            return [[0.1, 0.2, 0.3]]

        with patch(
            "hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch",
            new=_embed_spy,
        ):
            result = await _execute_update_action(
                pool=backend,
                memory_engine=memory,
                bank_id=bank_id,
                source_memory_ids=[source],
                observation_id=str(obs_id),
                new_text="This update must not land.",
                observations=[observation_model],
            )

        assert result is None, "the in-txn FOR SHARE liveness skip returns None (no follow-on dedup)"
        async with acquire_with_retry(backend) as conn:
            row = await _get_memory(conn, bank_id, obs_id)
        assert row.text == original_text, "observation text unchanged after the skipped update"
        stored_sources = {str(s) for s in row.source_memory_ids}
        assert stored_sources == {str(source)}, "no dead source appended"

        await memory.delete_bank(bank_id, request_context=request_context)


class TestRetagDuringConsolidation:
    @pytest.mark.asyncio
    async def test_retag_while_llm_runs_discards_stale_write(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """#4831: a retag landing while consolidation's LLM call runs must not let the
        response write an observation under the old tags, nor stamp the fact consolidated.
        The batch is discarded and the job's next fetch redoes the fact under its new tags."""
        from hindsight_api.engine.consolidation import consolidator as C

        if get_memories().store_owned:
            pytest.skip("updated_at re-check is SQL-store only")

        bank_id = f"test-retag-race-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        doc_id = f"doc-{uuid.uuid4().hex[:8]}"
        async with pool.acquire() as conn:
            [mem_id] = await _insert_document_with_memories(
                memory, conn, bank_id, doc_id, [("Alice loves hiking.", "experience")]
            )
            # Pending, as a freshly retained fact is.
            await get_memories().mark_consolidated(
                conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=[str(mem_id)], when=None
            )

        calls = 0

        async def fake_llm(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                    await memory.update_document(doc_id, bank_id, tags=["new-tag"], request_context=request_context)
            return C._BatchLLMResult(
                creates=[C._CreateAction(text="Alice loves hiking.", source_fact_ids=[str(mem_id)])]
            )

        with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
            await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

        assert calls == 2, "the stale batch is discarded and the fact redone on the next fetch"
        obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
        assert [o["tags"] for o in obs["items"]] == [["new-tag"]]
        done = await memory.list_memory_units(bank_id, consolidation_state="done", request_context=request_context)
        assert [o["id"] for o in done["items"]] == [str(mem_id)]

        await memory.delete_bank(bank_id, request_context=request_context)


# ---------------------------------------------------------------------------
# Tests: repair-bank's orphan observation sweep (#5937)
# ---------------------------------------------------------------------------


class TestOrphanObservationRepair:
    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_sweep_removes_observations_citing_a_missing_source(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """An observation left behind by a delete that skipped the sweep goes, whether all or
        only some of its sources are missing; its surviving sources are requeued, and an
        observation whose sources all exist is left alone. A dry run only counts."""
        from hindsight_api.engine.memories import sql_memories

        bank_id = f"test-orphan-obs-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        store = sql_memories()
        try:
            async with pool.acquire() as conn:
                kept_src = await _insert_memory(memory, conn, bank_id, "Bob plays chess.")
                survivor = await _insert_memory(memory, conn, bank_id, "Alice loves hiking.")
                leaked = await _insert_memory(memory, conn, bank_id, "Alice hikes every weekend.")
                healthy = await _insert_observation(memory, conn, bank_id, "Bob plays chess.", [kept_src])
                some_gone = await _insert_observation(memory, conn, bank_id, "Alice hikes.", [survivor, leaked])
                all_gone = await _insert_observation(memory, conn, bank_id, "Carol swims.", [uuid.uuid4()])
                # The leak: a fact removed without the observation sweep.
                await conn.execute("DELETE FROM memory_units WHERE id = $1", leaked)

                assert (
                    await store.admin_sweep_orphan_observations(
                        conn=conn, schema="public", bank_id=bank_id, dry_run=True
                    )
                    == 2
                )
                assert len(await _get_observation_ids(conn, bank_id)) == 3

                removed = await store.admin_sweep_orphan_observations(
                    conn=conn, schema="public", bank_id=bank_id, dry_run=False
                )

                assert removed == 2
                remaining = await _get_observation_ids(conn, bank_id)
                assert str(healthy) in remaining
                assert str(some_gone) not in remaining and str(all_gone) not in remaining
                assert await _get_consolidated_at(conn, survivor) is None
                assert await _get_consolidated_at(conn, kept_src) is not None
                assert (
                    await store.admin_sweep_orphan_observations(
                        conn=conn, schema="public", bank_id=bank_id, dry_run=False
                    )
                    == 0
                )
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)


class TestScopeSelectiveRetagAndBatchedConsolidation:
    @pytest.mark.asyncio
    async def test_scope_selective_retag_keeps_untouched_scope_observations_and_cosources(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        import json

        bank_id = f"test-selective-retag-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                doc_id = f"doc-{uuid.uuid4().hex[:8]}"
                mem_ids = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_id, [("Alice approved the vendor list.", "world")]
                )
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["audience:person:alice", "audience:installation"],
                    doc_id,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["audience:person:alice", "audience:installation"],
                    json.dumps([["audience:person:alice"], ["audience:installation"]]),
                    mem_ids[0],
                )
                alice_cosource = await _insert_memory(memory, conn, bank_id, "Alice handles vendor reviews.")
                inst_cosource = await _insert_memory(memory, conn, bank_id, "Installation default vendor note.")
                await conn.execute(
                    "UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:person:alice"], alice_cosource
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:installation"], inst_cosource
                )
                obs_alice = await _insert_observation(
                    memory, conn, bank_id, "Alice approved vendor list (alice scope).", [mem_ids[0], alice_cosource]
                )
                obs_inst = await _insert_observation(
                    memory, conn, bank_id, "Alice approved vendor list (inst scope).", [mem_ids[0], inst_cosource]
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:person:alice"], obs_alice
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:installation"], obs_inst
                )

            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
                await memory.update_document(
                    doc_id,
                    bank_id,
                    tags=["audience:person:alice", "audience:company"],
                    observation_scopes=[["audience:person:alice"], ["audience:company"]],
                    consolidate=False,
                    request_context=request_context,
                )
                mock_consolidate.assert_not_awaited()

            async with pool.acquire() as conn:
                remaining_obs = await _get_observation_ids(conn, bank_id)
                assert str(obs_alice) in remaining_obs
                assert str(obs_inst) not in remaining_obs
                assert await _get_consolidated_at(conn, alice_cosource, bank_id) is not None
                assert await _get_consolidated_at(conn, inst_cosource, bank_id) is None
                assert await _get_consolidated_at(conn, mem_ids[0], bank_id) is None
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_pure_scope_removal_does_not_requeue_unit_itself(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        import json

        bank_id = f"test-remove-scope-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                doc_id = f"doc-{uuid.uuid4().hex[:8]}"
                mem_ids = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_id, [("Private note.", "world")]
                )
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["audience:person:alice", "audience:company"],
                    doc_id,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["audience:person:alice", "audience:company"],
                    json.dumps([["audience:person:alice"], ["audience:company"]]),
                    mem_ids[0],
                )
                obs_alice = await _insert_observation(memory, conn, bank_id, "Private alice.", mem_ids)
                obs_company = await _insert_observation(memory, conn, bank_id, "Shared company.", mem_ids)
                await conn.execute(
                    "UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:person:alice"], obs_alice
                )
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:company"], obs_company)

            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()) as mock_consolidate:
                await memory.update_document(
                    doc_id,
                    bank_id,
                    tags=["audience:person:alice"],
                    observation_scopes=[["audience:person:alice"]],
                    consolidate=False,
                    request_context=request_context,
                )
                mock_consolidate.assert_not_awaited()

            async with pool.acquire() as conn:
                remaining_obs = await _get_observation_ids(conn, bank_id)
                assert str(obs_alice) in remaining_obs
                assert str(obs_company) not in remaining_obs
                assert await _get_consolidated_at(conn, mem_ids[0], bank_id) is not None
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_consolidation_skips_llm_for_already_covered_scope_when_adding_new_scope(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        import json

        from hindsight_api.engine.consolidation import consolidator as C

        bank_id = f"test-skip-covered-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                doc_id = f"doc-{uuid.uuid4().hex[:8]}"
                mem_ids = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_id, [("Alice keeps price lists in Commerciale.", "world")]
                )
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["audience:person:alice"],
                    doc_id,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["audience:person:alice"],
                    json.dumps([["audience:person:alice"]]),
                    mem_ids[0],
                )
                obs_alice = await _insert_observation(memory, conn, bank_id, "Alice price lists.", mem_ids)
                await conn.execute(
                    "UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:person:alice"], obs_alice
                )

            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_id,
                    bank_id,
                    tags=["audience:person:alice", "audience:company"],
                    observation_scopes=[["audience:person:alice"], ["audience:company"]],
                    consolidate=False,
                    request_context=request_context,
                )

            llm_calls: list[list[str]] = []

            async def fake_llm(**kwargs):
                llm_calls.append([str(m["id"]) for m in kwargs["memories"]])
                return C._BatchLLMResult(
                    creates=[C._CreateAction(text="Alice keeps price lists.", source_fact_ids=[str(mem_ids[0])])]
                )

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            assert len(llm_calls) == 1
            obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
            scopes = sorted(tuple(sorted(o["tags"])) for o in obs["items"])
            assert scopes == [("audience:company",), ("audience:person:alice",)]
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    def test_consolidated_scopes_metadata_helpers(self):
        """Unit tests for `_consolidated_scopes` encoding, decoding, and public read stripping."""
        from hindsight_api.engine.metadata_utils import (
            CONSOLIDATED_SCOPES_KEY,
            as_string_metadata,
            parse_consolidated_scopes,
            strip_internal_metadata,
            with_consolidated_scopes,
        )

        # Empty scope set strips the key; untagged scope frozenset() encodes as [[]] and survives.
        assert with_consolidated_scopes({"source": "doc"}, set()) == {"source": "doc"}
        assert with_consolidated_scopes({"source": "doc", CONSOLIDATED_SCOPES_KEY: [["a"]]}, set()) == {"source": "doc"}
        untagged_meta = with_consolidated_scopes({"source": "doc"}, {frozenset()})
        assert untagged_meta == {"source": "doc", CONSOLIDATED_SCOPES_KEY: [[]]}
        assert parse_consolidated_scopes(untagged_meta) == {frozenset()}
        assert parse_consolidated_scopes({"source": "doc"}) == set()
        assert parse_consolidated_scopes("null") == set()
        assert parse_consolidated_scopes(None) == set()

        multi_meta = with_consolidated_scopes({"k": "v"}, {frozenset({"b", "a"}), frozenset({"x"})})
        assert multi_meta[CONSOLIDATED_SCOPES_KEY] == [["a", "b"], ["x"]]
        assert parse_consolidated_scopes(multi_meta) == {frozenset({"a", "b"}), frozenset({"x"})}

        # Public read helpers never leak internal keys.
        assert strip_internal_metadata(multi_meta) == {"k": "v"}
        assert as_string_metadata(multi_meta) == {"k": "v"}
        assert as_string_metadata({CONSOLIDATED_SCOPES_KEY: [["x"]]}) == {}

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_cosource_rebuilds_deleted_observation_when_sibling_observation_survives_in_same_scope(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Regression test for F8: O1(A, B) + O2(B) both in scope:X, remove scope:X from A.

        Deleting O1 leaves O2(B) intact in scope:X and requeues surviving co-source B.
        Consolidation MUST still pass B to the LLM for scope:X (not skip B because O2 exists)
        so B's O1-only detail is reconstructed while O2 is preserved, and must clear
        `_consolidated_scopes` when marking B consolidated.
        """
        import json

        from hindsight_api.engine.consolidation import consolidator as C
        from hindsight_api.engine.metadata_utils import CONSOLIDATED_SCOPES_KEY

        bank_id = f"test-f8-cosource-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                doc_a = f"doc-a-{uuid.uuid4().hex[:8]}"
                doc_b = f"doc-b-{uuid.uuid4().hex[:8]}"
                ids_a = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_a, [("Fact A: Acme Q1 discount is 12%.", "world")]
                )
                ids_b = await _insert_document_with_memories(
                    memory,
                    conn,
                    bank_id,
                    doc_b,
                    [("Fact B: Acme requires PO numbers and ships from Milan.", "world")],
                )
                fact_a, fact_b = ids_a[0], ids_b[0]

                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["scope:X"],
                    doc_a,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["scope:X"],
                    doc_b,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["scope:X"],
                    json.dumps([["scope:X"]]),
                    fact_a,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2, metadata = $3 WHERE id = $4",
                    ["scope:X"],
                    json.dumps([["scope:X"]]),
                    json.dumps({"origin": "doc_b"}),
                    fact_b,
                )

                # O1 cites BOTH A and B in scope:X; O2 cites ONLY B in the SAME scope:X.
                obs_o1 = await _insert_observation(
                    memory, conn, bank_id, "Acme gives 12% discount and requires PO numbers.", [fact_a, fact_b]
                )
                obs_o2 = await _insert_observation(memory, conn, bank_id, "Acme ships from Milan.", [fact_b])
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], obs_o1)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], obs_o2)

            # Remove scope:X from doc_a (pure removal -> moves to scope:Z).
            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_a,
                    bank_id,
                    tags=["scope:Z"],
                    observation_scopes=[["scope:Z"]],
                    consolidate=False,
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                remaining_obs = await _get_observation_ids(conn, bank_id)
                assert str(obs_o1) not in remaining_obs, "O1 must be deleted when A leaves scope:X"
                assert str(obs_o2) in remaining_obs, "O2 (supported only by B) must survive"
                assert await _get_consolidated_at(conn, fact_b, bank_id) is None
                raw_meta_b = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_b) or "{}"
                )
                assert CONSOLIDATED_SCOPES_KEY not in (raw_meta_b or {})
                assert (raw_meta_b or {}).get("origin") == "doc_b"

            # Verify public reads do not leak internal metadata keys and preserve user metadata.
            unit_b = await memory.get_memory_unit(bank_id, str(fact_b), request_context=request_context)
            assert unit_b is not None
            assert unit_b["metadata"] == {"origin": "doc_b"}

            llm_calls: list[list[str]] = []

            async def fake_llm(**kwargs):
                ids = [str(m["id"]) for m in kwargs["memories"]]
                llm_calls.append(ids)
                if str(fact_b) in ids:
                    return C._BatchLLMResult(
                        creates=[
                            C._CreateAction(
                                text="Acme requires PO numbers.",
                                source_fact_ids=[str(fact_b)],
                            )
                        ]
                    )
                return C._BatchLLMResult(
                    creates=[
                        C._CreateAction(
                            text="Acme Q1 discount is 12%.",
                            source_fact_ids=[str(fact_a)],
                        )
                    ]
                )

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            assert any(str(fact_b) in call for call in llm_calls), (
                f"Surviving co-source B must be passed to the LLM for scope:X despite O2(B); got {llm_calls}"
            )
            obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
            scope_x_texts = sorted(o["text"] for o in obs["items"] if sorted(o["tags"]) == ["scope:X"])
            assert scope_x_texts == ["Acme requires PO numbers.", "Acme ships from Milan."]

            async with pool.acquire() as conn:
                assert await _get_consolidated_at(conn, fact_b, bank_id) is not None
                raw_meta_after = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_b) or "{}"
                )
                assert raw_meta_after == {"origin": "doc_b"}
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_multiscope_cosource_rebuilds_invalidated_scope_and_skips_untouched_scope(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Surviving co-source B in {scope:X, scope:Y}: X invalidated (with O2(B) still in X), Y untouched.

        B must run in scope:X, skip scope:Y without redundant LLM call, hide `_consolidated_scopes`
        from recall/curation APIs while pending, and clear `_consolidated_scopes` once consolidated.
        """
        import json

        from hindsight_api.engine.consolidation import consolidator as C
        from hindsight_api.engine.metadata_utils import CONSOLIDATED_SCOPES_KEY

        bank_id = f"test-multi-cosource-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                doc_a = f"doc-a-{uuid.uuid4().hex[:8]}"
                doc_b = f"doc-b-{uuid.uuid4().hex[:8]}"
                ids_a = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_a, [("Fact A in X and Z.", "world")]
                )
                ids_b = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_b, [("Fact B shared across X and Y.", "world")]
                )
                fact_a, fact_b = ids_a[0], ids_b[0]

                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["scope:X", "scope:Z"],
                    doc_a,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["scope:X", "scope:Y"],
                    doc_b,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["scope:X", "scope:Z"],
                    json.dumps([["scope:X"], ["scope:Z"]]),
                    fact_a,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2, metadata = $3 WHERE id = $4",
                    ["scope:X", "scope:Y"],
                    json.dumps([["scope:X"], ["scope:Y"]]),
                    json.dumps({"owner": "ops"}),
                    fact_b,
                )

                obs_x_shared = await _insert_observation(memory, conn, bank_id, "Shared X obs.", [fact_a, fact_b])
                obs_x_b_only = await _insert_observation(memory, conn, bank_id, "Distinct B-only X obs.", [fact_b])
                obs_y_b = await _insert_observation(memory, conn, bank_id, "Untouched Y obs.", [fact_b])
                obs_z_a = await _insert_observation(memory, conn, bank_id, "Untouched Z obs.", [fact_a])
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], obs_x_shared)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], obs_x_b_only)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:Y"], obs_y_b)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:Z"], obs_z_a)

            # Pure removal of scope:X from doc_a (keeps scope:Z -> A stays consolidated).
            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_a,
                    bank_id,
                    tags=["scope:Z"],
                    observation_scopes=[["scope:Z"]],
                    consolidate=False,
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                remaining_obs = await _get_observation_ids(conn, bank_id)
                assert str(obs_x_shared) not in remaining_obs
                assert str(obs_x_b_only) in remaining_obs
                assert str(obs_y_b) in remaining_obs
                assert str(obs_z_a) in remaining_obs
                assert await _get_consolidated_at(conn, fact_a, bank_id) is not None
                assert await _get_consolidated_at(conn, fact_b, bank_id) is None
                raw_meta_b = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_b) or "{}"
                )
                assert raw_meta_b == {"owner": "ops", CONSOLIDATED_SCOPES_KEY: [["scope:Y"]]}

            # Public curation and recall surfaces must never expose `_consolidated_scopes`.
            unit_b = await memory.get_memory_unit(bank_id, str(fact_b), request_context=request_context)
            assert unit_b is not None
            assert unit_b["metadata"] == {"owner": "ops"}
            listed = await memory.list_memory_units(bank_id, fact_type="world", request_context=request_context)
            listed_b = next(i for i in listed["items"] if i["id"] == str(fact_b))
            assert listed_b["metadata"] == {"owner": "ops"}
            recalled = await memory.recall_async(
                bank_id=bank_id,
                query="Fact B shared across X and Y",
                fact_type=["world"],
                request_context=request_context,
            )
            recalled_b = next((r for r in recalled.results if r.id == str(fact_b)), None)
            assert recalled_b is not None
            assert recalled_b.metadata == {"owner": "ops"}

            llm_calls: list[list[str]] = []

            async def fake_llm(**kwargs):
                llm_calls.append([str(m["id"]) for m in kwargs["memories"]])
                return C._BatchLLMResult(
                    creates=[
                        C._CreateAction(
                            text="Rebuilt B detail in X.",
                            source_fact_ids=[str(fact_b)],
                        )
                    ]
                )

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            # Exactly 1 LLM call for B (scope:X only; scope:Y skipped, A never requeued).
            assert llm_calls == [[str(fact_b)]]
            obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
            by_scope: dict[tuple[str, ...], list[str]] = {}
            for o in obs["items"]:
                by_scope.setdefault(tuple(sorted(o["tags"])), []).append(o["text"])
            assert sorted(by_scope[("scope:X",)]) == ["Distinct B-only X obs.", "Rebuilt B detail in X."]
            assert by_scope[("scope:Y",)] == ["Untouched Y obs."]
            assert by_scope[("scope:Z",)] == ["Untouched Z obs."]

            async with pool.acquire() as conn:
                assert await _get_consolidated_at(conn, fact_b, bank_id) is not None
                raw_meta_after = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_b) or "{}"
                )
                assert raw_meta_after == {"owner": "ops"}
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_multiple_invalidated_scopes_removed_for_same_cosource_in_one_retag(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """One retag invalidating O1(A,B) in X and O2(A,B) in Y removes BOTH X and Y from B."""
        import json

        from hindsight_api.engine.consolidation import consolidator as C
        from hindsight_api.engine.metadata_utils import CONSOLIDATED_SCOPES_KEY

        bank_id = f"test-multi-inv-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                doc_a = f"doc-a-{uuid.uuid4().hex[:8]}"
                doc_b = f"doc-b-{uuid.uuid4().hex[:8]}"
                ids_a = await _insert_document_with_memories(memory, conn, bank_id, doc_a, [("Fact A.", "world")])
                ids_b = await _insert_document_with_memories(memory, conn, bank_id, doc_b, [("Fact B.", "world")])
                fact_a, fact_b = ids_a[0], ids_b[0]

                for doc_id, fid, scopes in [
                    (doc_a, fact_a, [["scope:X"], ["scope:Y"], ["scope:W"]]),
                    (doc_b, fact_b, [["scope:X"], ["scope:Y"], ["scope:Z"]]),
                ]:
                    flat = [s[0] for s in scopes]
                    await conn.execute(
                        "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3", flat, doc_id, bank_id
                    )
                    await conn.execute(
                        "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                        flat,
                        json.dumps(scopes),
                        fid,
                    )

                o_x = await _insert_observation(memory, conn, bank_id, "Shared X.", [fact_a, fact_b])
                o_y = await _insert_observation(memory, conn, bank_id, "Shared Y.", [fact_a, fact_b])
                o_z = await _insert_observation(memory, conn, bank_id, "Only Z.", [fact_b])
                o_x2 = await _insert_observation(memory, conn, bank_id, "Sibling B in X.", [fact_b])
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], o_x)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:Y"], o_y)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:Z"], o_z)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], o_x2)

            # Drop both scope:X and scope:Y from doc_a at once.
            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_a,
                    bank_id,
                    tags=["scope:W"],
                    observation_scopes=[["scope:W"]],
                    consolidate=False,
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                raw_meta_b = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_b) or "{}"
                )
                assert raw_meta_b == {CONSOLIDATED_SCOPES_KEY: [["scope:Z"]]}

            call_count = 0

            async def fake_llm(**kwargs):
                nonlocal call_count
                call_count += 1
                return C._BatchLLMResult(
                    creates=[C._CreateAction(text=f"Rebuilt #{call_count}.", source_fact_ids=[str(fact_b)])]
                )

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            assert call_count == 2
            obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
            created_scopes = sorted(tuple(sorted(o["tags"])) for o in obs["items"] if o["text"].startswith("Rebuilt #"))
            assert created_scopes == [("scope:X",), ("scope:Y",)]
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_sequential_retags_before_consolidation_never_drop_pending_scopes(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Sequential retags while consolidated_at is already NULL must intersect (never widen)
        `_consolidated_scopes`, and subsequent co-source invalidation must still subtract its scope.
        """
        import json

        from hindsight_api.engine.consolidation import consolidator as C
        from hindsight_api.engine.metadata_utils import CONSOLIDATED_SCOPES_KEY

        bank_id = f"test-seq-retag-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                doc_a = f"doc-a-{uuid.uuid4().hex[:8]}"
                doc_b = f"doc-b-{uuid.uuid4().hex[:8]}"
                ids_a = await _insert_document_with_memories(memory, conn, bank_id, doc_a, [("Fact A.", "world")])
                ids_b = await _insert_document_with_memories(memory, conn, bank_id, doc_b, [("Fact B.", "world")])
                fact_a, fact_b = ids_a[0], ids_b[0]

                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["scope:X", "scope:Y"],
                    doc_a,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["scope:Y"],
                    doc_b,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["scope:X", "scope:Y"],
                    json.dumps([["scope:X"], ["scope:Y"]]),
                    fact_a,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["scope:Y"],
                    json.dumps([["scope:Y"]]),
                    fact_b,
                )
                obs_x = await _insert_observation(memory, conn, bank_id, "Obs X.", [fact_a])
                obs_y = await _insert_observation(memory, conn, bank_id, "Obs Y shared.", [fact_a, fact_b])
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], obs_x)
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:Y"], obs_y)

            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                # Retag 1: A goes {X, Y} -> {X, Y, Z} (consolidated_at becomes NULL; _consolidated_scopes = [X, Y]).
                await memory.update_document(
                    doc_a,
                    bank_id,
                    tags=["scope:X", "scope:Y", "scope:Z"],
                    observation_scopes=[["scope:X"], ["scope:Y"], ["scope:Z"]],
                    consolidate=False,
                    request_context=request_context,
                )
                # Retag 2 BEFORE consolidation: A goes {X, Y, Z} -> {Y, Z, W}.
                # Z was still pending -> must NOT be marked consolidated; X was dropped -> must be pruned.
                await memory.update_document(
                    doc_a,
                    bank_id,
                    tags=["scope:Y", "scope:Z", "scope:W"],
                    observation_scopes=[["scope:Y"], ["scope:Z"], ["scope:W"]],
                    consolidate=False,
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                raw_meta_a = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_a) or "{}"
                )
                assert raw_meta_a == {CONSOLIDATED_SCOPES_KEY: [["scope:Y"]]}

            # Retag 3 BEFORE consolidation: doc_b drops scope:Y -> deletes obs_y(A, B).
            # A already had consolidated_at=NULL with _consolidated_scopes=[Y]; Y must now be removed too!
            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_b,
                    bank_id,
                    tags=["scope:Q"],
                    observation_scopes=[["scope:Q"]],
                    consolidate=False,
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                raw_meta_a2 = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_a) or "{}"
                )
                assert CONSOLIDATED_SCOPES_KEY not in (raw_meta_a2 or {})

            counter = 0

            async def fake_llm(**kwargs):
                nonlocal counter
                counter += 1
                ids = [str(m["id"]) for m in kwargs["memories"]]
                return C._BatchLLMResult(creates=[C._CreateAction(text=f"Fresh #{counter}.", source_fact_ids=ids)])

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
            a_scopes = sorted(tuple(sorted(o["tags"])) for o in obs["items"] if str(fact_a) in o["source_memory_ids"])
            assert a_scopes == [("scope:W",), ("scope:Y",), ("scope:Z",)]
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_unconsolidated_fact_and_untagged_scope_semantics(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Covers:
        1. Brand-new unconsolidated fact retagged before consolidation runs ALL scopes.
        2. Clearing tags to [] does NOT mark untagged [] consolidated when [] was not retained.
        3. Retaining explicit untagged [] skips [] while consolidating added scopes.
        4. clear_observations strips `_consolidated_scopes` so every scope re-consolidates.
        """
        import json

        from hindsight_api.engine.consolidation import consolidator as C
        from hindsight_api.engine.metadata_utils import CONSOLIDATED_SCOPES_KEY

        bank_id = f"test-edge-scopes-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()
        try:
            async with pool.acquire() as conn:
                # 1. Brand-new unconsolidated fact (consolidated_at IS NULL).
                doc_new = f"doc-new-{uuid.uuid4().hex[:8]}"
                ids_new = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_new, [("Brand new fact.", "world")]
                )
                fact_new = ids_new[0]
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3", ["scope:X"], doc_new, bank_id
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2, consolidated_at = NULL WHERE id = $3",
                    ["scope:X"],
                    json.dumps([["scope:X"]]),
                    fact_new,
                )

                # 2. Consolidated fact whose tags will be cleared to [] (combined mode).
                doc_clear = f"doc-clear-{uuid.uuid4().hex[:8]}"
                ids_clear = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_clear, [("Cleared tags fact.", "world")]
                )
                fact_clear = ids_clear[0]
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3", ["scope:X"], doc_clear, bank_id
                )
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["scope:X"], fact_clear)

                # 3. Consolidated fact that retains untagged [] while adding scope:Y.
                doc_untagged = f"doc-untagged-{uuid.uuid4().hex[:8]}"
                ids_untagged = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_untagged, [("Shared plus scoped fact.", "world")]
                )
                fact_untagged = ids_untagged[0]
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["scope:X"],
                    doc_untagged,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["scope:X"],
                    json.dumps([[], ["scope:X"]]),
                    fact_untagged,
                )
                obs_untagged = await _insert_observation(
                    memory, conn, bank_id, "Untagged existing obs.", [fact_untagged]
                )
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", [], obs_untagged)

            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_new,
                    bank_id,
                    tags=["scope:X", "scope:Y"],
                    observation_scopes=[["scope:X"], ["scope:Y"]],
                    consolidate=False,
                    request_context=request_context,
                )
                await memory.update_document(
                    doc_clear,
                    bank_id,
                    tags=[],
                    consolidate=False,
                    request_context=request_context,
                )
                await memory.update_document(
                    doc_untagged,
                    bank_id,
                    tags=["scope:Y"],
                    observation_scopes=[[], ["scope:Y"]],
                    consolidate=False,
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                meta_new = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_new) or "{}"
                )
                meta_clear = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_clear) or "{}"
                )
                meta_untagged = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_untagged) or "{}"
                )
                assert CONSOLIDATED_SCOPES_KEY not in (meta_new or {})
                assert CONSOLIDATED_SCOPES_KEY not in (meta_clear or {})
                assert meta_untagged == {CONSOLIDATED_SCOPES_KEY: [[]]}

            counter = 0

            async def fake_llm(**kwargs):
                nonlocal counter
                counter += 1
                ids = [str(m["id"]) for m in kwargs["memories"]]
                return C._BatchLLMResult(creates=[C._CreateAction(text=f"Obs #{counter}.", source_fact_ids=ids)])

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
            scopes_by_fact: dict[str, list[tuple[str, ...]]] = {}
            for o in obs["items"]:
                if not o["text"].startswith("Obs #"):
                    continue
                for sid in o["source_memory_ids"]:
                    scopes_by_fact.setdefault(sid, []).append(tuple(sorted(o["tags"])))

            assert sorted(scopes_by_fact[str(fact_new)]) == [("scope:X",), ("scope:Y",)]
            assert sorted(scopes_by_fact[str(fact_clear)]) == [()]
            # fact_untagged skipped [] (already consolidated) and ran ONLY scope:Y!
            assert sorted(scopes_by_fact[str(fact_untagged)]) == [("scope:Y",)]

            # Verify clear_observations strips _consolidated_scopes even on pending rows.
            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_untagged,
                    bank_id,
                    tags=["scope:Y", "scope:Z"],
                    observation_scopes=[[], ["scope:Y"], ["scope:Z"]],
                    consolidate=False,
                    request_context=request_context,
                )
            async with pool.acquire() as conn:
                pending_meta = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_untagged) or "{}"
                )
                assert pending_meta == {CONSOLIDATED_SCOPES_KEY: [[], ["scope:Y"]]}

            await memory.clear_observations(bank_id, request_context=request_context)
            async with pool.acquire() as conn:
                cleared_meta = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_untagged) or "{}"
                )
                assert CONSOLIDATED_SCOPES_KEY not in (cleared_meta or {})
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_already_covered_fact_in_mixed_batch_is_stamped_under_reaskable_and_requeue_clears_scopes(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Regression for #7026 + _consolidated_scopes merge: an already-covered memory in a mixed
        multi-fact batch must still be stamped consolidated_at on the final pass when reaskable_ids
        is active, and batched requeue_failed_consolidation must clear _consolidated_scopes."""
        import json

        from hindsight_api.engine.consolidation import consolidator as C
        from hindsight_api.engine.memories import get_memories
        from hindsight_api.engine.metadata_utils import CONSOLIDATED_SCOPES_KEY
        from hindsight_api.engine.schema import fq_table

        bank_id = f"test-reask-covered-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()

        try:
            async with pool.acquire() as conn:
                covered = await _insert_memory(memory, conn, bank_id, "Warehouse A opens at 07:00.")
                uncovered = await _insert_memory(memory, conn, bank_id, "Warehouse B opens at 08:00.")
                await conn.execute(
                    """
                    UPDATE memory_units
                    SET tags = $1, observation_scopes = $2, consolidated_at = NULL, metadata = $3::jsonb
                    WHERE id = $4
                    """,
                    ["scope:A"],
                    json.dumps([["scope:A"]]),
                    json.dumps({CONSOLIDATED_SCOPES_KEY: [["scope:A"]]}),
                    covered,
                )
                await conn.execute(
                    """
                    UPDATE memory_units
                    SET tags = $1, observation_scopes = $2, consolidated_at = NULL
                    WHERE id = $3
                    """,
                    ["scope:A"],
                    json.dumps([["scope:A"]]),
                    uncovered,
                )

            seen_ids: list[str] = []

            async def fake_llm(**kwargs):
                ids = [str(m["id"]) for m in kwargs["memories"]]
                seen_ids.extend(ids)
                return C._BatchLLMResult(creates=[C._CreateAction(text="Warehouse B opens at 08:00.", source_fact_ids=ids)])

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            assert seen_ids == [str(uncovered)]
            async with pool.acquire() as conn:
                assert await _get_consolidated_at(conn, covered, bank_id) is not None
                assert await _get_consolidated_at(conn, uncovered, bank_id) is not None
                covered_meta = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", covered) or "{}"
                )
                assert CONSOLIDATED_SCOPES_KEY not in (covered_meta or {})

                await conn.execute(
                    """
                    UPDATE memory_units
                    SET consolidation_failed_at = NOW(),
                        consolidation_outage_failures = 3,
                        consolidation_outage_at = NOW(),
                        metadata = $2::jsonb
                    WHERE id = $1
                    """,
                    covered,
                    json.dumps({CONSOLIDATED_SCOPES_KEY: [["scope:A"]]}),
                )
                requeued = await get_memories().requeue_failed_consolidation(
                    conn=conn, fq_table=fq_table, bank_id=bank_id
                )
                assert requeued == 1
                row = await conn.fetchrow(
                    """
                    SELECT consolidation_failed_at, consolidated_at, consolidation_outage_failures, metadata
                    FROM memory_units WHERE id = $1
                    """,
                    covered,
                )
                assert row["consolidation_failed_at"] is None
                assert row["consolidated_at"] is None
                assert row["consolidation_outage_failures"] is None
                assert CONSOLIDATED_SCOPES_KEY not in (json.loads(row["metadata"] or "{}"))
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_editing_or_restoring_pending_retagged_memory_strips_consolidated_scopes(
        self, memory: MemoryEngine, request_context: RequestContext
    ):
        """Editing a memory after a scope-selective retag (consolidate=False) deletes all its
        observations, so apply_edit and restore_memory must strip _consolidated_scopes or the
        retained scope would be permanently skipped during the next consolidation."""
        import json

        from hindsight_api.engine.consolidation import consolidator as C
        from hindsight_api.engine.metadata_utils import CONSOLIDATED_SCOPES_KEY

        bank_id = f"test-edit-restore-scopes-{uuid.uuid4().hex[:8]}"
        await _ensure_bank(memory, bank_id, request_context)
        pool = await memory._get_pool()

        try:
            async with pool.acquire() as conn:
                doc_id = f"doc-edit-{uuid.uuid4().hex[:8]}"
                fact_ids = await _insert_document_with_memories(
                    memory, conn, bank_id, doc_id, [("User says the CNC lathe runs two shifts.", "world")]
                )
                fact_id = fact_ids[0]
                await conn.execute(
                    "UPDATE documents SET tags = $1 WHERE id = $2 AND bank_id = $3",
                    ["audience:installation", "audience:company"],
                    doc_id,
                    bank_id,
                )
                await conn.execute(
                    "UPDATE memory_units SET tags = $1, observation_scopes = $2 WHERE id = $3",
                    ["audience:installation", "audience:company"],
                    json.dumps([["audience:installation"], ["audience:company"]]),
                    fact_id,
                )
                obs_inst = await _insert_observation(memory, conn, bank_id, "Inst obs.", [fact_id])
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:installation"], obs_inst)
                obs_co = await _insert_observation(memory, conn, bank_id, "Company obs.", [fact_id])
                await conn.execute("UPDATE memory_units SET tags = $1 WHERE id = $2", ["audience:company"], obs_co)

            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_id,
                    bank_id,
                    tags=["audience:person:anna", "audience:company"],
                    observation_scopes=[["audience:person:anna"], ["audience:company"]],
                    consolidate=False,
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                meta_after_retag = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_id) or "{}"
                )
                assert meta_after_retag == {CONSOLIDATED_SCOPES_KEY: [["audience:company"]]}

            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_memory_unit(
                    bank_id,
                    str(fact_id),
                    text="Anna says the CNC lathe runs two shifts.",
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                meta_after_edit = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_id) or "{}"
                )
                assert CONSOLIDATED_SCOPES_KEY not in (meta_after_edit or {})

            counter = 0

            async def fake_llm(**kwargs):
                nonlocal counter
                counter += 1
                ids = [str(m["id"]) for m in kwargs["memories"]]
                return C._BatchLLMResult(creates=[C._CreateAction(text=f"Rebuilt #{counter}.", source_fact_ids=ids)])

            with patch.object(C, "_consolidate_batch_with_llm", side_effect=fake_llm):
                await C.run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)

            obs = await memory.list_memory_units(bank_id, fact_type="observation", request_context=request_context)
            rebuilt_scopes = sorted(tuple(sorted(o["tags"])) for o in obs["items"] if str(fact_id) in o["source_memory_ids"])
            assert rebuilt_scopes == [("audience:company",), ("audience:person:anna",)]

            # Verify restore_memory also strips _consolidated_scopes after invalidating a pending retagged unit.
            with patch.object(memory, "submit_async_consolidation", new=AsyncMock()):
                await memory.update_document(
                    doc_id,
                    bank_id,
                    tags=["audience:person:luca", "audience:company"],
                    observation_scopes=[["audience:person:luca"], ["audience:company"]],
                    consolidate=False,
                    request_context=request_context,
                )
                await memory.update_memory_unit(
                    bank_id,
                    str(fact_id),
                    state="invalidated",
                    reason="temporary",
                    request_context=request_context,
                )
                await memory.update_memory_unit(
                    bank_id,
                    str(fact_id),
                    state="valid",
                    request_context=request_context,
                )

            async with pool.acquire() as conn:
                meta_after_restore = json.loads(
                    await conn.fetchval("SELECT metadata FROM memory_units WHERE id = $1", fact_id) or "{}"
                )
                assert CONSOLIDATED_SCOPES_KEY not in (meta_after_restore or {})
        finally:
            await memory.delete_bank(bank_id, request_context=request_context)
