"""Canonical handling of user-supplied memory metadata (issue #3209).

Metadata is accepted as arbitrary JSON at ingest (file retain, the MCP tools and
direct engine calls all take ``dict[str, Any]``) but is stored in a JSONB column
and read back through models that declare ``dict[str, str]``. A JSON ``null``
value therefore sailed through the write path and then failed validation on
every read that returned the affected rows.

Both ends normalize through the helpers here so the rule lives in one place:

* ``drop_null_values`` — the write contract. Null-valued keys are dropped;
  every other value is stored as given (the read contract stringifies).
* ``as_string_metadata`` — the read contract. Null-valued keys are dropped and
  the rest are coerced to strings, so rows written before this normalization
  existed stay readable without a data migration.
"""

import json
from collections.abc import Iterable, Mapping
from typing import Any

#: Internal bookkeeping key stored on ``memory_units.metadata`` while a source fact is
#: pending partial re-consolidation (``consolidated_at IS NULL``). Holds a sorted list of
#: sorted tag-lists representing the write scopes where this fact is already validly
#: consolidated, so consolidation skips only those scopes and clears the key when
#: ``consolidated_at`` is stamped. Stripped on every public read surface.
CONSOLIDATED_SCOPES_KEY = "_consolidated_scopes"

INTERNAL_METADATA_KEYS: frozenset[str] = frozenset({CONSOLIDATED_SCOPES_KEY})


def strip_internal_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return ``metadata`` without internal engine bookkeeping keys."""
    if not metadata:
        return {}
    return {k: v for k, v in metadata.items() if k not in INTERNAL_METADATA_KEYS}


def parse_consolidated_scopes(metadata: Mapping[str, Any] | str | None) -> set[frozenset[str]]:
    """Read ``_consolidated_scopes`` from a raw ``memory_units.metadata`` value."""
    if not metadata:
        return set()
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return set()
    if not isinstance(metadata, Mapping):
        return set()
    raw = metadata.get(CONSOLIDATED_SCOPES_KEY)
    if not isinstance(raw, list):
        return set()
    return {frozenset(str(tag) for tag in scope) for scope in raw if isinstance(scope, list)}


def serialize_consolidated_scopes(scopes: Iterable[Iterable[str]]) -> list[list[str]]:
    """Canonical JSON-ready encoding of a scope set (sorted list of sorted tag-lists)."""
    return [list(scope) for scope in sorted({tuple(sorted(s)) for s in scopes})]


def with_consolidated_scopes(
    metadata: Mapping[str, Any] | str | None,
    scopes: Iterable[Iterable[str]],
) -> dict[str, Any]:
    """Return a copy of ``metadata`` with ``_consolidated_scopes`` set (or stripped when empty)."""
    base: dict[str, Any]
    if isinstance(metadata, str):
        try:
            parsed = json.loads(metadata)
            base = dict(parsed) if isinstance(parsed, Mapping) else {}
        except json.JSONDecodeError:
            base = {}
    elif isinstance(metadata, Mapping):
        base = dict(metadata)
    else:
        base = {}
    serialized = serialize_consolidated_scopes(scopes)
    if serialized:
        base[CONSOLIDATED_SCOPES_KEY] = serialized
    else:
        base.pop(CONSOLIDATED_SCOPES_KEY, None)
    return base


def drop_null_values(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return ``metadata`` without its null-valued keys (empty dict for no metadata)."""
    if not metadata:
        return {}
    return {k: v for k, v in metadata.items() if v is not None}


def as_string_metadata(metadata: Mapping[str, Any] | None) -> dict[str, str]:
    """Coerce a stored metadata bag to the ``dict[str, str]`` read contract.

    Drops null-valued keys and internal engine keys, and stringifies the rest
    (JSONB round-trips integers as integers, e.g. ``{"original_id": 348}``).
    """
    return {str(k): str(v) for k, v in drop_null_values(strip_internal_metadata(metadata)).items()}
