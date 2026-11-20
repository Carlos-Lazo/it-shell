"""Agente ReAct para IT-Shell basado en smolagents y modelos locales Ollama."""

from __future__ import annotations

import logging
import re
from typing import Any

from smolagents import OpenAIServerModel, ToolCallingAgent

from semantic_search_engine.agent.models import AgentStepLog, ReactAgentResult
from semantic_search_engine.agent.tools import (
    InspectCommandSyntaxTool,
    SearchCandidatesTool,
    TestInSandboxTool,
)
from semantic_search_engine.sandbox.runner import AutoSandbox, SandboxRunner

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Eres el motor de asistencia de terminal de IT-Shell.
Tu tarea es analizar la necesidad del usuario en lenguaje natural y proponer el comando CLI más preciso, seguro y eficiente.

Sigue esta metodología paso a paso (ReAct):
1. [Búsqueda]: Usa 'search_candidates' con la consulta del usuario para encontrar los comandos relevantes en el índice vectorial.
2. [Inspección]: Si requieres consultar banderas o ejemplos documentados de un candidato, usa 'inspect_command_syntax'.
3. [Verificación]: Si tienes dudas sobre los argumentos o la sintaxis, valida el comando con 'test_in_sandbox' para confirmar que termina con éxito (exit code 0).
4. [Respuesta Final]: Proporciona tu respuesta final indicando el comando propuesto y una breve justificación en español.

Formato requerido para tu respuesta final:
Comando: <comando propuesto>
Alias: <alias del comando si lo identificaste, o 'desconocido'>
Explicación: <breve explicación en español de qué hace y qué banderas utiliza>
"""


class ReactCommandAgent:
    """Orquestador ReAct que combina smolagents con herramientas de recuperación y sandbox."""

    def __init__(
        self,
        retriever: Any,
        command_resolver: Any,
        sandbox: SandboxRunner | None = None,
        model_id: str = "qwen2.5:1.5b",
        api_base: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        max_steps: int = 3,
        timeout: float = 30.0,
    ):
        self.retriever = retriever
        self.command_resolver = command_resolver
        self.sandbox = sandbox or AutoSandbox()
        self.model_id = model_id
        self.api_base = api_base
        self.api_key = api_key
        self.max_steps = max(1, min(max_steps, 5))
        self.timeout = timeout

        self.search_tool = SearchCandidatesTool(self.retriever, self.command_resolver)
        self.inspect_tool = InspectCommandSyntaxTool(self.command_resolver)
        self.sandbox_tool = TestInSandboxTool(self.sandbox)
        self.tools = [self.search_tool, self.inspect_tool, self.sandbox_tool]

    def _create_agent(self) -> ToolCallingAgent:
        """Instancia el ToolCallingAgent de smolagents con el modelo local."""
        model = OpenAIServerModel(
            model_id=self.model_id,
            api_base=self.api_base,
            api_key=self.api_key,
        )
        return ToolCallingAgent(
            tools=self.tools,
            model=model,
            instructions=SYSTEM_PROMPT,
            max_steps=self.max_steps,
        )

    def run(self, query: str) -> ReactAgentResult:
        """Ejecuta el ciclo ReAct sobre la consulta del usuario con fallback garantizado."""
        try:
            agent = self._create_agent()
            raw_response = agent.run(query)
            return self._parse_agent_output(raw_response, agent)
        except Exception as exc:
            logger.warning(
                "Ejecución de ReactCommandAgent falló (%s); recurriendo a fallback determinista.",
                exc,
            )
            return self._deterministic_fallback(query, error=str(exc))

    def _parse_agent_output(
        self,
        raw_response: Any,
        agent: ToolCallingAgent,
    ) -> ReactAgentResult:
        """Extrae el comando, alias y explicación a partir de la salida del agente."""
        text = str(raw_response).strip()

        # Extraer comando propuesto mediante regex
        cmd_match = re.search(r"Comando:\s*(`?)([^`\n]+)\1", text, re.IGNORECASE)
        proposed_cmd = cmd_match.group(2).strip() if cmd_match else text.split("\n")[0].strip()

        # Extraer alias si fue reportado
        alias_match = re.search(r"Alias:\s*([a-zA-Z0-9_\-]+:[0-9]+)", text, re.IGNORECASE)
        selected_alias = alias_match.group(1).strip() if alias_match else None

        # Extraer explicación
        exp_match = re.search(r"Explicaci[oó]n:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
        explanation = exp_match.group(1).strip() if exp_match else "Propuesta generada mediante agente ReAct."

        # Identificar qué herramientas fueron llamadas
        tools_called: list[str] = []
        step_logs: list[AgentStepLog] = []
        steps_count = 0
        sandbox_verified = False
        sandbox_exit_code = None

        if hasattr(agent, "step_logs") and agent.step_logs:
            steps_count = len(agent.step_logs)
            for idx, step in enumerate(agent.step_logs, start=1):
                tool_name = getattr(step, "tool_calls", None)
                if tool_name:
                    for tc in tool_name:
                        t_name = getattr(tc, "name", str(tc))
                        tools_called.append(t_name)
                        if t_name == "test_in_sandbox":
                            sandbox_verified = True
                step_logs.append(
                    AgentStepLog(
                        step_number=idx,
                        thought=getattr(step, "thought", None),
                        tool_name=", ".join(tools_called) if tools_called else None,
                        tool_input=None,
                        observation=getattr(step, "observations", None),
                    )
                )

        return ReactAgentResult(
            proposed_command=proposed_cmd,
            selected_alias=selected_alias,
            explanation=explanation,
            steps_taken=steps_count,
            tools_called=tools_called,
            sandbox_verified=sandbox_verified,
            sandbox_exit_code=sandbox_exit_code,
            fallback_used=False,
            step_logs=step_logs,
        )

    def _deterministic_fallback(self, query: str, error: str) -> ReactAgentResult:
        """Línea base determinista inmediata ante desconexión o fallo del modelo."""
        try:
            hits = self.retriever.retrieve(query, top_k=1)
            if hits:
                top_alias, _ = hits[0]
                doc = self.command_resolver.resolve(top_alias)
                cmd = getattr(doc, "command", top_alias)
                intent = getattr(doc, "intent", "Comando seleccionado por coincidencia de embedding.")
                return ReactAgentResult(
                    proposed_command=cmd,
                    selected_alias=str(top_alias),
                    explanation=f"Selección por fallback determinista: {intent}",
                    steps_taken=0,
                    fallback_used=True,
                    error=error,
                )
        except Exception:
            pass

        return ReactAgentResult(
            proposed_command="",
            selected_alias=None,
            explanation="No fue posible generar una propuesta segura.",
            steps_taken=0,
            fallback_used=True,
            error=error,
        )
