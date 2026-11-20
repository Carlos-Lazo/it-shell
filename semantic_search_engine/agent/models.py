"""Modelos de datos para el agente ReAct con smolagents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentStepLog:
    """Registro de un paso individual de razonamiento y acción del agente."""
    step_number: int
    thought: str | None
    tool_name: str | None
    tool_input: dict[str, Any] | None
    observation: str | None


@dataclass(frozen=True)
class ReactAgentResult:
    """Resultado final estructurado generado por el agente ReAct."""
    proposed_command: str
    selected_alias: str | None
    explanation: str
    steps_taken: int
    tools_called: list[str] = field(default_factory=list)
    sandbox_verified: bool = False
    sandbox_exit_code: int | None = None
    fallback_used: bool = False
    error: str | None = None
    step_logs: list[AgentStepLog] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposed_command": self.proposed_command,
            "selected_alias": self.selected_alias,
            "explanation": self.explanation,
            "steps_taken": self.steps_taken,
            "tools_called": self.tools_called,
            "sandbox_verified": self.sandbox_verified,
            "sandbox_exit_code": self.sandbox_exit_code,
            "fallback_used": self.fallback_used,
            "error": self.error,
        }
