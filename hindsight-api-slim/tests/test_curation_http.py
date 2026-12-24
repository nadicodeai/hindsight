"""HTTP integration tests for memory curation endpoints.

Exercises the FastAPI PATCH /memories/{id} route end-to-end over an ASGI
transport, covering the happy path, validation, and not-found mapping. The
deeper cascade behaviour is covered at the engine level in
test_memory_curation.py.
"""

import uuid
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio

from hindsight_api import RequestContext
from hindsight_api.api import create_app
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.retain import embedding_processing

# This module seeds every case with `_insert_fact`, an INSERT into `memory_units`. A MEMORIES extension owns those rows in its own store and leaves the Postgres
# table empty, so the seed lands nowhere the code under test can see it: the failing cases find
# nothing, and the ones that still pass do so vacuously (an assertion that a result set is EMPTY
# holds trivially when nothing was ever seeded). Deselected when the suite runs against an
# alternative store; unchanged, and still required, on Postgres.
pytestmark = pytest.mark.memory_backend_incompatible


@pytest_asyncio.fixture
async def api_client(memory):
    app = create_app(memory, initialize_memory=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def _insert_fact(
    memory: MemoryEngine, bank_id: str, text: str, *, fact_type: str = "world", document_id: str | None = None
) -> str:
    """Insert one fact with a real embedding, drawn from *document_id* when given; returns its id."""
    await memory.ensure_bank_profile(bank_id=bank_id, request_context=RequestContext())
    emb = await embedding_processing.generate_embeddings_batch(memory.embeddings, [text])
    mem_id = uuid.uuid4()
    pool = await memory._get_pool()
    async with pool.acquire() as conn:
        if document_id is not None:
            await conn.execute(
                "INSERT INTO documents (id, bank_id, original_text, content_hash) VALUES ($1, $2, $3, 'h') "
                "ON CONFLICT DO NOTHING",
                document_id,
                bank_id,
                text,
            )
        await conn.execute(
            """
            INSERT INTO memory_units (id, bank_id, text, fact_type, document_id, embedding, event_date, created_at, updated_at, consolidated_at)
            VALUES ($1, $2, $3, $4, $5, $6::vector, NOW(), NOW(), NOW(), NOW())
            """,
            mem_id,
            bank_id,
            text,
            fact_type,
            document_id,
            str(emb[0]),
        )
    return str(mem_id)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_patch_invalidate_and_revert_over_http(api_client, memory):
    bank_id = f"curation-http-{uuid.uuid4().hex[:8]}"
    mem_id = await _insert_fact(memory, bank_id, "srv-04 runs PostgreSQL 14.")

    # Invalidate via PATCH
    resp = await api_client.patch(
        f"/v1/default/banks/{bank_id}/memories/{mem_id}",
        json={"state": "invalidated", "reason": "decommissioned"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["state"] == "invalidated"
    assert body["invalidation_reason"] == "decommissioned"

    # GET reflects the new state
    resp = await api_client.get(f"/v1/default/banks/{bank_id}/memories/{mem_id}")
    assert resp.status_code == 200
    assert resp.json()["state"] == "invalidated"

    # Revert via PATCH
    resp = await api_client.patch(
        f"/v1/default/banks/{bank_id}/memories/{mem_id}",
        json={"state": "valid"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["state"] == "valid"
    assert resp.json()["invalidation_reason"] is None

    await memory.delete_bank(bank_id, request_context=RequestContext())


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_patch_clears_occurred_dates_with_explicit_null(api_client, memory):
    bank_id = f"curation-http-clear-dates-{uuid.uuid4().hex[:8]}"
    mem_id = await _insert_fact(memory, bank_id, "Release v1.2 happened on Monday.")
    pool = await memory._get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE memory_units
            SET occurred_start = '2024-01-15T10:30:00Z',
                occurred_end = '2024-01-15T11:00:00Z'
            WHERE id = $1
            """,
            uuid.UUID(mem_id),
        )

    resp = await api_client.patch(
        f"/v1/default/banks/{bank_id}/memories/{mem_id}",
        json={"occurred_start": None, "occurred_end": None},
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["occurred_start"] is None
    assert resp.json()["occurred_end"] is None

    resp = await api_client.get(f"/v1/default/banks/{bank_id}/memories/{mem_id}")
    assert resp.status_code == 200
    assert resp.json()["occurred_start"] is None
    assert resp.json()["occurred_end"] is None

    await memory.delete_bank(bank_id, request_context=RequestContext())


@pytest.mark.asyncio
async def test_patch_not_found_returns_404(api_client, memory):
    bank_id = f"curation-http-404-{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id=bank_id, request_context=RequestContext())
    resp = await api_client.patch(
        f"/v1/default/banks/{bank_id}/memories/{uuid.uuid4()}",
        json={"state": "invalidated"},
    )
    assert resp.status_code == 404
    await memory.delete_bank(bank_id, request_context=RequestContext())


@pytest.mark.asyncio
async def test_patch_empty_body_is_rejected(api_client, memory):
    bank_id = f"curation-http-422-{uuid.uuid4().hex[:8]}"
    mem_id = await _insert_fact(memory, bank_id, "A fact.")
    # Neither text nor state → request model validation rejects it.
    resp = await api_client.patch(
        f"/v1/default/banks/{bank_id}/memories/{mem_id}",
        json={},
    )
    assert resp.status_code == 422
    await memory.delete_bank(bank_id, request_context=RequestContext())


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_patch_resolve_entities_reaches_the_engine(api_client, memory):
    """resolve_entities must survive the HTTP boundary, and default to True when omitted (#3479)."""
    bank_id = f"curation-http-resolve-{uuid.uuid4().hex[:8]}"
    mem_id = await _insert_fact(memory, bank_id, "Dr. Waller referred the patient.")

    seen: list[bool] = []
    real_update = memory.update_memory_unit

    async def _capture(*args, **kwargs):
        seen.append(kwargs.get("resolve_entities"))
        return await real_update(*args, **kwargs)

    with patch.object(memory, "update_memory_unit", new=_capture):
        resp = await api_client.patch(
            f"/v1/default/banks/{bank_id}/memories/{mem_id}",
            json={"entities": ["Dr. Waller"], "resolve_entities": False},
        )
        assert resp.status_code == 200, resp.text
        resp = await api_client.patch(
            f"/v1/default/banks/{bank_id}/memories/{mem_id}",
            json={"entities": ["Dr. Waller"]},
        )
        assert resp.status_code == 200, resp.text

    assert seen == [False, True], "an explicit flag is forwarded; omitting it defaults to resolving"

    # A non-boolean is rejected by the request model, not silently coerced.
    resp = await api_client.patch(
        f"/v1/default/banks/{bank_id}/memories/{mem_id}",
        json={"entities": ["Dr. Waller"], "resolve_entities": "exact"},
    )
    assert resp.status_code == 422

    await memory.delete_bank(bank_id, request_context=RequestContext())


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_get_and_patch_body_is_the_store_dict_unchanged(api_client, memory):
    """Typing the response (#6550) must not add, drop or null out a key the store emits."""
    bank_id = f"curation-http-typed-{uuid.uuid4().hex[:8]}"
    mem_id = await _insert_fact(memory, bank_id, "srv-09 runs Redis 7.")
    store = await memory.get_memory_unit(bank_id=bank_id, memory_id=mem_id, request_context=RequestContext())
    assert store is not None

    resp = await api_client.get(f"/v1/default/banks/{bank_id}/memories/{mem_id}")
    assert resp.status_code == 200, resp.text
    assert resp.json() == store
    # The observation-only keys stay absent on a world fact instead of turning into nulls.
    assert "history" not in resp.json()
    assert "source_memories" not in resp.json()

    resp = await api_client.patch(
        f"/v1/default/banks/{bank_id}/memories/{mem_id}",
        json={"state": "invalidated", "reason": "retired"},
    )
    assert resp.status_code == 200, resp.text
    store = await memory.get_memory_unit(bank_id=bank_id, memory_id=mem_id, request_context=RequestContext())
    assert resp.json() == store
    assert resp.json()["state"] == "invalidated"

    await memory.delete_bank(bank_id, request_context=RequestContext())


def test_get_and_patch_memory_declare_a_typed_200_schema(memory):
    """GET and PATCH /memories/{memory_id} publish the memory-unit model, not an empty schema (#6550)."""
    spec = create_app(memory, initialize_memory=False).openapi()
    path = spec["paths"]["/v1/default/banks/{bank_id}/memories/{memory_id}"]
    for method in ("get", "patch"):
        schema = path[method]["responses"]["200"]["content"]["application/json"]["schema"]
        assert schema == {"$ref": "#/components/schemas/MemoryUnitResponse"}, (method, schema)
    model = spec["components"]["schemas"]["MemoryUnitResponse"]
    for field in ("id", "text", "type", "state", "invalidation_reason", "invalidated_at", "edited_at"):
        assert field in model["properties"], field
    assert spec["components"]["schemas"]["MemoryUnitState"]["enum"] == ["valid", "invalidated"]


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_get_memories_by_id_over_http(api_client, memory):
    """POST /memories/get returns found units keyed by id, lists the rest as missing (#6863)."""
    bank_id = f"curation-http-{uuid.uuid4().hex[:8]}"
    first = await _insert_fact(memory, bank_id, "srv-04 runs PostgreSQL 14.")
    second = await _insert_fact(memory, bank_id, "srv-05 runs Redis 7.")
    absent = str(uuid.uuid4())
    url = f"/v1/default/banks/{bank_id}/memories/get"

    resp = await api_client.post(url, json={"ids": [first, absent, second, first]})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body["items"]) == {first, second}
    assert body["missing"] == [absent]
    # Same fields the single read returns.
    single = (await api_client.get(f"/v1/default/banks/{bank_id}/memories/{first}")).json()
    assert body["items"][first] == single

    # A malformed id is a caller bug: the whole request fails.
    resp = await api_client.post(url, json={"ids": [first, "not-a-uuid"]})
    assert resp.status_code == 400

    # Bounded list.
    resp = await api_client.post(url, json={"ids": [str(uuid.uuid4()) for _ in range(101)]})
    assert resp.status_code == 422
    resp = await api_client.post(url, json={"ids": []})
    assert resp.status_code == 422

    # An unknown bank is a 404, like every bank-scoped read (#4175), not a page of "missing" ids.
    resp = await api_client.post(f"/v1/default/banks/no-such-{bank_id}/memories/get", json={"ids": [first]})
    assert resp.status_code == 404


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_delete_removes_one_memory_of_its_bank_for_good_and_no_other_bank_s(api_client, memory):
    bank_id = f"curation-http-{uuid.uuid4().hex[:8]}"
    other_bank = f"curation-http-{uuid.uuid4().hex[:8]}"
    gone = await _insert_fact(memory, bank_id, "Anna's client code is AC-4471.")
    kept = await _insert_fact(memory, bank_id, "Anna works in Treviso.")
    elsewhere = await _insert_fact(memory, other_bank, "Marco's client code is MC-1180.")

    deleted = await api_client.delete(f"/v1/default/banks/{bank_id}/memories/{gone}")
    across = await api_client.delete(f"/v1/default/banks/{bank_id}/memories/{elsewhere}")
    again = await api_client.delete(f"/v1/default/banks/{bank_id}/memories/{gone}")

    assert (deleted.status_code, across.status_code, again.status_code) == (204, 404, 404)
    assert (await api_client.get(f"/v1/default/banks/{bank_id}/memories/{gone}")).status_code == 404
    listed = await api_client.get(f"/v1/default/banks/{bank_id}/memories/list", params={"state": "invalidated"})
    assert listed.json()["items"] == []
    assert [
        item["id"] for item in (await api_client.get(f"/v1/default/banks/{bank_id}/memories/list")).json()["items"]
    ] == [kept]
    assert (await api_client.get(f"/v1/default/banks/{other_bank}/memories/{elsewhere}")).status_code == 200
    pool = await memory._get_pool()
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM memory_units WHERE id = $1", uuid.UUID(gone)) == 0


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_a_listed_memory_carries_when_it_was_stored_even_when_no_mention_time_was_given(api_client, memory):
    bank_id = f"curation-http-{uuid.uuid4().hex[:8]}"
    stored = await _insert_fact(memory, bank_id, "Anna's client code is AC-4471.")

    listed = (await api_client.get(f"/v1/default/banks/{bank_id}/memories/list")).json()["items"]

    pool = await memory._get_pool()
    async with pool.acquire() as conn:
        created = await conn.fetchval("SELECT created_at FROM memory_units WHERE id = $1", uuid.UUID(stored))
    assert [(item["id"], item["mentioned_at"], item["created_at"]) for item in listed] == [
        (stored, None, created.isoformat())
    ]


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_a_document_is_deleted_with_the_last_memory_drawn_from_it(api_client, memory):
    bank_id = f"curation-http-{uuid.uuid4().hex[:8]}"
    first = await _insert_fact(memory, bank_id, "Anna's client code is AC-4471.", document_id="call-notes")
    second = await _insert_fact(memory, bank_id, "Anna works in Treviso.", document_id="call-notes")
    document = f"/v1/default/banks/{bank_id}/documents/call-notes"

    assert (await api_client.delete(f"/v1/default/banks/{bank_id}/memories/{first}")).status_code == 204
    assert (await api_client.get(document)).status_code == 200
    assert (await api_client.delete(f"/v1/default/banks/{bank_id}/memories/{second}")).status_code == 204
    assert (await api_client.get(document)).status_code == 404


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_the_memory_list_takes_several_fact_types(api_client, memory):
    bank_id = f"curation-http-{uuid.uuid4().hex[:8]}"
    world = await _insert_fact(memory, bank_id, "Anna works in Treviso.")
    experience = await _insert_fact(memory, bank_id, "I sent Anna the invoice.", fact_type="experience")
    await _insert_fact(memory, bank_id, "Anna is a long-standing client.", fact_type="observation")

    async def listed(*types: str) -> set[str]:
        params = [("type", fact_type) for fact_type in types]
        answered = await api_client.get(f"/v1/default/banks/{bank_id}/memories/list", params=params)
        assert answered.status_code == 200
        return {item["id"] for item in answered.json()["items"]}

    assert await listed("world", "experience") == {world, experience}
    assert await listed("world") == {world}
