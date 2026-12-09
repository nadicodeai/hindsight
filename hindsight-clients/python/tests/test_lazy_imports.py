"""Verify that importing hindsight_client / hindsight_client_api stays lazy.

The generated OpenAPI package defines ~18 API modules and ~250 Pydantic models.
Eagerly importing all of them on package load costs >1s of Pydantic schema
compilation even when a caller only imports ``Hindsight``, ``ApiException``,
or uses ``client.memory`` alone.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest


def _run_fresh(code: str) -> dict:
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return json.loads(out)


def test_importing_hindsight_client_api_loads_no_apis_or_models():
    result = _run_fresh(
        "import json, sys\n"
        "import hindsight_client_api\n"
        "print(json.dumps({\n"
        "    'version': hindsight_client_api.__version__,\n"
        "    'apis': [m for m in sys.modules if m.startswith('hindsight_client_api.api.')],\n"
        "    'models': [m for m in sys.modules if m.startswith('hindsight_client_api.models.')],\n"
        "    'aiohttp': 'aiohttp' in sys.modules,\n"
        "}))\n"
    )
    assert result["version"]
    assert result["apis"] == []
    assert result["models"] == []
    assert result["aiohttp"] is False


def test_importing_exceptions_loads_no_apis_or_models():
    result = _run_fresh(
        "import json, sys\n"
        "from hindsight_client_api.exceptions import ApiException\n"
        "print(json.dumps({\n"
        "    'name': ApiException.__name__,\n"
        "    'apis': [m for m in sys.modules if m.startswith('hindsight_client_api.api.')],\n"
        "    'models': [m for m in sys.modules if m.startswith('hindsight_client_api.models.')],\n"
        "    'aiohttp': 'aiohttp' in sys.modules,\n"
        "}))\n"
    )
    assert result == {"name": "ApiException", "apis": [], "models": [], "aiohttp": False}


def test_importing_and_constructing_hindsight_loads_apis_only_on_demand():
    result = _run_fresh(
        "import json, sys\n"
        "from hindsight_client import Hindsight\n"
        "after_import = [m for m in sys.modules if m.startswith('hindsight_client_api.api.')]\n"
        "aiohttp_after_import = 'aiohttp' in sys.modules\n"
        "client = Hindsight(base_url='http://127.0.0.1:8888')\n"
        "after_init = [m for m in sys.modules if m.startswith('hindsight_client_api.api.')]\n"
        "_ = client.memory\n"
        "after_memory = sorted(m for m in sys.modules if m.startswith('hindsight_client_api.api.'))\n"
        "print(json.dumps({\n"
        "    'after_import': after_import,\n"
        "    'aiohttp_after_import': aiohttp_after_import,\n"
        "    'after_init': after_init,\n"
        "    'after_memory': after_memory,\n"
        "}))\n"
    )
    assert result["after_import"] == []
    assert result["aiohttp_after_import"] is False
    assert result["after_init"] == []
    assert result["after_memory"] == ["hindsight_client_api.api.memory_api"]


def test_lazy_exports_aliases_submodules_and_dir_work():
    import hindsight_client
    import hindsight_client_api
    import hindsight_client_api.api
    import hindsight_client_api.models
    from hindsight_client_api.models import recall_request

    assert hasattr(recall_request, "RecallRequest")
    assert hindsight_client_api.KnowledgeNode is hindsight_client_api.PageNode
    assert hindsight_client_api.models.KnowledgeNode is hindsight_client_api.models.PageNode
    assert getattr(hindsight_client_api.models, "RecallResponse") is hindsight_client.RecallResponse

    for pkg in (hindsight_client, hindsight_client_api, hindsight_client_api.api, hindsight_client_api.models):
        listed = set(dir(pkg))
        assert set(pkg.__all__).issubset(listed)
        with pytest.raises(AttributeError):
            getattr(pkg, "__does_not_exist__")

    for name in hindsight_client.__all__:
        first = getattr(hindsight_client, name)
        second = getattr(hindsight_client, name)
        assert first is second


def test_lazy_api_properties_cache_and_remain_patchable(monkeypatch):
    from hindsight_client import Hindsight

    client = Hindsight(base_url="http://127.0.0.1:8888")
    assert "_memory_api" not in client.__dict__
    mem = client.memory
    assert mem is client._memory_api
    assert mem is client.memory
    assert "_memory_api" in client.__dict__

    sentinel = object()
    monkeypatch.setattr(client, "_memory_api", sentinel)
    assert client.memory is sentinel
