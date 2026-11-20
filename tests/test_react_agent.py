"""Pruebas unitarias para el módulo del agente ReAct (smolagents)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from semantic_search_engine.agent.models import ReactAgentResult
from semantic_search_engine.agent.service import AgentService
from semantic_search_engine.agent.smol_agent import ReactCommandAgent
from semantic_search_engine.agent.tools import (
    InspectCommandSyntaxTool,
    SearchCandidatesTool,
    TestInSandboxTool,
)
from semantic_search_engine.llm.ollama_assistant import CandidateOption
from semantic_search_engine.sandbox.models import SandboxExecutionResult


class DummyDoc:
    def __init__(self, command: str, intent: str, example: str):
        self.command = command
        self.intent = intent
        self.example = example


class TestAgentTools(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_retriever = MagicMock()
        self.mock_resolver = MagicMock()
        self.mock_sandbox = MagicMock()

    def test_search_candidates_tool(self) -> None:
        self.mock_retriever.retrieve.return_value = [
            ("filesystem:1871", 0.85),
            ("filesystem:1868", 0.72),
        ]
        self.mock_resolver.resolve.side_effect = lambda alias: {
            "filesystem:1871": DummyDoc("mkdir -p", "Crear directorios padre", "mkdir -p a/b"),
            "filesystem:1868": DummyDoc("mkdir", "Crear directorios", "mkdir dir"),
        }[alias]

        tool = SearchCandidatesTool(self.mock_retriever, self.mock_resolver)
        out = tool(query="crear carpetas", top_k=2)

        self.assertIn("filesystem:1871", out)
        self.assertIn("mkdir -p", out)
        self.assertIn("Score: 0.850", out)

    def test_inspect_command_syntax_tool(self) -> None:
        self.mock_resolver.resolve.return_value = DummyDoc(
            "mkdir [OPCIONES] DIRECTPRIO...",
            "Crear los directorios indicados",
            "mkdir -p /ruta/anidada",
        )

        tool = InspectCommandSyntaxTool(self.mock_resolver)
        out = tool(alias="filesystem:1871")

        self.assertIn("Alias: filesystem:1871", out)
        self.assertIn("mkdir [OPCIONES]", out)
        self.assertIn("mkdir -p /ruta/anidada", out)

    def test_sandbox_test_tool(self) -> None:
        self.mock_sandbox.run.return_value = SandboxExecutionResult(
            command="mkdir -p a/b",
            exit_code=0,
            stdout="",
            stderr="",
            duration_ms=12.5,
            timed_out=False,
            created_directories=["a", "a/b"],
            created_files=[],
            backend="isolated_tempdir",
        )

        tool = TestInSandboxTool(self.mock_sandbox)
        out = tool(command="mkdir -p a/b")

        self.assertIn("ÉXITO (Exit code: 0)", out)
        self.assertIn("Directorios creados: a, a/b", out)


class TestReactCommandAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_retriever = MagicMock()
        self.mock_resolver = MagicMock()
        self.mock_sandbox = MagicMock()

    def test_deterministic_fallback_when_offline(self) -> None:
        self.mock_retriever.retrieve.return_value = [("filesystem:1871", 0.88)]
        self.mock_resolver.resolve.return_value = DummyDoc("mkdir -p a/b", "Crear árbol", "mkdir -p a/b")

        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            sandbox=self.mock_sandbox,
            api_base="http://127.0.0.1:9999/v1",  # Puerto inválido para forzar error
        )

        # Cuando no hay conexión a Ollama, debe recurrir inmediatamente al fallback determinista
        res = agent.run("crear carpetas aunque no existan")
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.selected_alias, "filesystem:1871")
        self.assertEqual(res.proposed_command, "mkdir -p a/b")
        self.assertIn("fallback determinista", res.explanation)

    def test_agent_service_compatibility(self) -> None:
        mock_agent = MagicMock()
        mock_agent.run.return_value = ReactAgentResult(
            proposed_command="mkdir -p target/dir",
            selected_alias="filesystem:1871",
            explanation="Usa -p para crear directorios padre",
            steps_taken=2,
            sandbox_verified=True,
            fallback_used=False,
        )

        service = AgentService(mock_agent)
        candidates = [
            CandidateOption(index=1, alias="filesystem:1871", command="mkdir -p", intent="crear padres", example=None, score=0.8),
            CandidateOption(index=2, alias="filesystem:1868", command="mkdir", intent="crear", example=None, score=0.6),
        ]

        selection = service.select_and_synthesize(
            query="crear directorios padres",
            step_task="crear directorios",
            candidates=candidates,
        )

        self.assertEqual(selection.selected_alias, "filesystem:1871")
        self.assertEqual(selection.selected_index, 1)
        self.assertEqual(selection.confidence, "high")
        self.assertEqual(selection.assembled_command, "mkdir -p target/dir")


if __name__ == "__main__":
    unittest.main()
