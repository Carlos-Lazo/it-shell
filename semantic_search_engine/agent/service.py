"""Servicio adaptador para integrar el agente ReAct en la arquitectura de IT-Shell."""

from __future__ import annotations

import logging
from typing import Any

from semantic_search_engine.agent.models import ReactAgentResult
from semantic_search_engine.agent.smol_agent import ReactCommandAgent
from semantic_search_engine.llm.ollama_assistant import CandidateOption, LLMSelectionResult

logger = logging.getLogger(__name__)


class AgentService:
    """Servicio que conecta el agente ReAct con los servicios del motor y el pipeline."""

    def __init__(self, agent: ReactCommandAgent):
        self.agent = agent

    def run(self, query: str) -> ReactAgentResult:
        """Ejecuta el ciclo ReAct completo para una consulta de usuario."""
        return self.agent.run(query)

    def select_and_synthesize(
        self,
        query: str,
        step_task: str,
        candidates: list[CandidateOption],
        arguments: dict[str, Any] | None = None,
        language: str = "es",
    ) -> LLMSelectionResult:
        """Interfaz compatible con PipelineBuilderService para selección guiada por ReAct."""
        # Ejecuta el agente para razonar y potencialmente probar en sandbox
        result = self.agent.run(query)

        # Si el agente identificó un alias concreto dentro de los candidatos elegibles:
        if result.selected_alias:
            match = next(
                (c for c in candidates if c.alias == result.selected_alias),
                None,
            )
            if match:
                return LLMSelectionResult(
                    selected_index=match.index,
                    selected_alias=match.alias,
                    confidence="high" if result.sandbox_verified else "medium",
                    assembled_command=result.proposed_command or match.command,
                    explanation=result.explanation,
                )

        # Fallback al primer candidato si no hubo coincidencia exacta
        top_cand = candidates[0] if candidates else None
        return LLMSelectionResult(
            selected_index=top_cand.index if top_cand else None,
            selected_alias=top_cand.alias if top_cand else None,
            confidence="low",
            assembled_command=result.proposed_command or (top_cand.command if top_cand else None),
            explanation=result.explanation,
        )
