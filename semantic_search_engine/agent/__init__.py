"""Módulo de Agente ReAct basado en smolagents y modelos locales (Qwen 2.5)."""

from __future__ import annotations

from semantic_search_engine.agent.models import AgentStepLog, ReactAgentResult
from semantic_search_engine.agent.service import AgentService
from semantic_search_engine.agent.smol_agent import ReactCommandAgent
from semantic_search_engine.agent.tools import (
    InspectCommandSyntaxTool,
    SearchCandidatesTool,
    TestInSandboxTool,
)

__all__ = [
    "AgentService",
    "AgentStepLog",
    "InspectCommandSyntaxTool",
    "ReactAgentResult",
    "ReactCommandAgent",
    "SearchCandidatesTool",
    "TestInSandboxTool",
]
