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
    """Validated model selection or explicitly identified retrieval fallback."""
    proposed_command: str
    selected_alias: str | None
    explanation: str
    steps_taken: int
    tools_called: list[str] = field(default_factory=list)
    sandbox_attempted: bool = False
    sandbox_verified: bool = False
    sandbox_exit_code: int | None = None
    sandbox_backend: str | None = None
    fallback_used: bool = False
    error: str | None = None
    step_logs: list[AgentStepLog] = field(default_factory=list)
    structured_response_valid: bool = False
    model_selection_valid: bool = False
    fallback_reason: str | None = None
    model_call_count: int = 0
    candidate_aliases: list[str] = field(default_factory=list)
    candidate_details: list[dict[str, Any]] = field(default_factory=list)
    model_provider: str | None = None
    model_id: str | None = None
    provider_request_count: int = 0
    raw_model_response: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposed_command": self.proposed_command,
            "selected_alias": self.selected_alias,
            "explanation": self.explanation,
            "steps_taken": self.steps_taken,
            "tools_called": self.tools_called,
            "sandbox_attempted": self.sandbox_attempted,
            "sandbox_verified": self.sandbox_verified,
            "sandbox_exit_code": self.sandbox_exit_code,
            "sandbox_backend": self.sandbox_backend,
            "fallback_used": self.fallback_used,
            "error": self.error,
            "step_logs": [
                {
                    "step_number": step.step_number,
                    "thought": step.thought,
                    "tool_name": step.tool_name,
                    "tool_input": step.tool_input,
                    "observation": step.observation,
                }
                for step in self.step_logs
            ],
            "structured_response_valid": self.structured_response_valid,
            "model_selection_valid": self.model_selection_valid,
            "fallback_reason": self.fallback_reason,
            "model_call_count": self.model_call_count,
            "candidate_aliases": self.candidate_aliases,
            "candidate_details": self.candidate_details,
            "model_provider": self.model_provider,
            "model_id": self.model_id,
            "provider_request_count": self.provider_request_count,
            "raw_model_response": self.raw_model_response,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
