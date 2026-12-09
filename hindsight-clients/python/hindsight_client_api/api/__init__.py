# coding: utf-8

# flake8: noqa
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hindsight_client_api.api.audit_api import AuditApi
    from hindsight_client_api.api.bank_templates_api import BankTemplatesApi
    from hindsight_client_api.api.bank_transfer_api import BankTransferApi
    from hindsight_client_api.api.banks_api import BanksApi
    from hindsight_client_api.api.directives_api import DirectivesApi
    from hindsight_client_api.api.document_transfer_api import DocumentTransferApi
    from hindsight_client_api.api.documents_api import DocumentsApi
    from hindsight_client_api.api.entities_api import EntitiesApi
    from hindsight_client_api.api.files_api import FilesApi
    from hindsight_client_api.api.knowledge_banks_api import KnowledgeBanksApi
    from hindsight_client_api.api.knowledge_base_api import KnowledgeBaseApi
    from hindsight_client_api.api.llm_traces_api import LLMTracesApi
    from hindsight_client_api.api.memory_api import MemoryApi
    from hindsight_client_api.api.mental_models_api import MentalModelsApi
    from hindsight_client_api.api.monitoring_api import MonitoringApi
    from hindsight_client_api.api.operations_api import OperationsApi
    from hindsight_client_api.api.pages_api import PagesApi
    from hindsight_client_api.api.webhooks_api import WebhooksApi

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "AuditApi": ("hindsight_client_api.api.audit_api", "AuditApi"),
    "BankTemplatesApi": ("hindsight_client_api.api.bank_templates_api", "BankTemplatesApi"),
    "BankTransferApi": ("hindsight_client_api.api.bank_transfer_api", "BankTransferApi"),
    "BanksApi": ("hindsight_client_api.api.banks_api", "BanksApi"),
    "DirectivesApi": ("hindsight_client_api.api.directives_api", "DirectivesApi"),
    "DocumentTransferApi": ("hindsight_client_api.api.document_transfer_api", "DocumentTransferApi"),
    "DocumentsApi": ("hindsight_client_api.api.documents_api", "DocumentsApi"),
    "EntitiesApi": ("hindsight_client_api.api.entities_api", "EntitiesApi"),
    "FilesApi": ("hindsight_client_api.api.files_api", "FilesApi"),
    "KnowledgeBanksApi": ("hindsight_client_api.api.knowledge_banks_api", "KnowledgeBanksApi"),
    "KnowledgeBaseApi": ("hindsight_client_api.api.knowledge_base_api", "KnowledgeBaseApi"),
    "LLMTracesApi": ("hindsight_client_api.api.llm_traces_api", "LLMTracesApi"),
    "MemoryApi": ("hindsight_client_api.api.memory_api", "MemoryApi"),
    "MentalModelsApi": ("hindsight_client_api.api.mental_models_api", "MentalModelsApi"),
    "MonitoringApi": ("hindsight_client_api.api.monitoring_api", "MonitoringApi"),
    "OperationsApi": ("hindsight_client_api.api.operations_api", "OperationsApi"),
    "PagesApi": ("hindsight_client_api.api.pages_api", "PagesApi"),
    "WebhooksApi": ("hindsight_client_api.api.webhooks_api", "WebhooksApi"),
}

__all__ = list(_LAZY_IMPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))
