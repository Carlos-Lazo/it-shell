"""Pruebas unitarias para el módulo del agente ReAct (smolagents)."""

from __future__ import annotations

import io
import json
import unittest
from unittest.mock import MagicMock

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
        self.assertTrue(tool.last_attempted)
        self.assertEqual(tool.last_execution, self.mock_sandbox.run.return_value)


class TestReactCommandAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_retriever = MagicMock()
        self.mock_resolver = MagicMock()
        self.mock_sandbox = MagicMock()

    def test_structured_response_selects_only_retrieved_alias(self) -> None:
        self.mock_retriever.retrieve.return_value = [
            ("filesystem:1871", 0.88),
            ("filesystem:1868", 0.72),
        ]
        self.mock_resolver.resolve.side_effect = {
            "filesystem:1871": DummyDoc(
                "mkdir [OPCIONES] DIRECTORIO",
                "Crear directorios padre",
                "mkdir -p a/b",
            ),
            "filesystem:1868": DummyDoc(
                "mkdir DIRECTORIO",
                "Crear directorios",
                "mkdir dir",
            ),
        }.__getitem__
        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            sandbox=self.mock_sandbox,
        )
        agent._request_selection = MagicMock(
            return_value=(
                '{"selected_index":1,'
                '"explanation":"Crea los directorios padres."}'
            )
        )

        result = agent.run("create nested directories")

        self.assertFalse(result.fallback_used)
        self.assertTrue(result.structured_response_valid)
        self.assertTrue(result.model_selection_valid)
        self.assertEqual(result.proposed_command, "mkdir [OPCIONES] DIRECTORIO")
        self.assertEqual(result.selected_alias, "filesystem:1871")
        self.assertEqual(result.model_call_count, 1)
        self.assertEqual(
            result.candidate_aliases,
            ["filesystem:1871", "filesystem:1868"],
        )
        self.mock_retriever.retrieve.assert_called_once_with(
            "create nested directories",
            top_k=5,
        )
        self.mock_sandbox.run.assert_not_called()

    def test_invalid_json_uses_top_candidate_fallback(self) -> None:
        self.mock_retriever.retrieve.return_value = [("filesystem:1871", 0.88)]
        self.mock_resolver.resolve.return_value = DummyDoc(
            "mkdir -p [DIRECTORIO]",
            "Crear árbol",
            "mkdir -p a/b",
        )
        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            sandbox=self.mock_sandbox,
        )
        agent._request_selection = MagicMock(return_value="not json")

        result = agent.run("create nested directories")

        self.assertTrue(result.fallback_used)
        self.assertFalse(result.structured_response_valid)
        self.assertEqual(result.fallback_reason, "invalid_json")
        self.assertEqual(result.model_call_count, 1)
        self.assertEqual(result.selected_alias, "filesystem:1871")
        self.assertEqual(result.proposed_command, "mkdir -p [DIRECTORIO]")

    def test_out_of_range_index_is_rejected(self) -> None:
        self.mock_retriever.retrieve.return_value = [("filesystem:1871", 0.88)]
        self.mock_resolver.resolve.return_value = DummyDoc(
            "mkdir -p [DIRECTORIO]",
            "Crear árbol",
            "mkdir -p a/b",
        )
        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            sandbox=self.mock_sandbox,
        )
        agent._request_selection = MagicMock(
            return_value=(
                '{"selected_index":9,'
                '"explanation":"Out of range index"}'
            )
        )

        result = agent.run("create nested directories")

        self.assertTrue(result.fallback_used)
        self.assertTrue(result.structured_response_valid)
        self.assertFalse(result.model_selection_valid)
        self.assertEqual(result.fallback_reason, "index_not_in_candidates")
        self.assertEqual(result.selected_alias, "filesystem:1871")

    def test_ollama_error_is_one_call_and_falls_back(self) -> None:
        self.mock_retriever.retrieve.return_value = [("filesystem:1871", 0.88)]
        self.mock_resolver.resolve.return_value = DummyDoc(
            "mkdir -p [DIRECTORIO]",
            "Crear árbol",
            "mkdir -p a/b",
        )
        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            sandbox=self.mock_sandbox,
        )
        agent._request_selection = MagicMock(side_effect=TimeoutError("timeout"))

        result = agent.run("create nested directories")

        agent._request_selection.assert_called_once()
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.fallback_reason, "ollama_request_failed")
        self.assertEqual(result.model_call_count, 1)

    def test_abstain_null_alias_uses_top_candidate_fallback(self) -> None:
        self.mock_retriever.retrieve.return_value = [("filesystem:1871", 0.88)]
        self.mock_resolver.resolve.return_value = DummyDoc(
            "mkdir -p [DIRECTORIO]",
            "Crear árbol",
            "mkdir -p a/b",
        )
        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            sandbox=self.mock_sandbox,
        )
        agent._request_selection = MagicMock(
            return_value='{"selected_index":null,"explanation":"Ninguno aplica."}'
        )

        result = agent.run("create nested directories")

        self.assertTrue(result.fallback_used)
        self.assertTrue(result.structured_response_valid)
        self.assertFalse(result.model_selection_valid)
        self.assertEqual(result.fallback_reason, "model_abstained")
        self.assertEqual(result.selected_alias, "filesystem:1871")
        self.assertEqual(result.model_call_count, 1)

    def test_num_thread_is_forwarded_to_ollama_options(self) -> None:
        captured: dict[str, object] = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return b'{"message":{"content":"{\\"selected_alias\\":null,\\"explanation\\":\\"none\\"}"}}'

        def fake_urlopen(req, timeout=30.0):
            import json as _json

            captured["payload"] = _json.loads(req.data.decode("utf-8"))
            return FakeResponse()

        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            sandbox=self.mock_sandbox,
            num_thread=24,
        )
        with unittest.mock.patch(
            "semantic_search_engine.agent.smol_agent.urlopen",
            side_effect=fake_urlopen,
        ):
            agent._request_selection("list files", [])

        self.assertEqual(captured["payload"]["options"]["num_thread"], 24)

    def test_gemini_request_uses_structured_json_and_records_usage(self) -> None:
        captured: dict[str, object] = {}
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    '{"selected_index":1,'
                                    '"explanation":"Matches the request."}'
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 150,
                "candidatesTokenCount": 12,
            },
        }

        def fake_urlopen(request, timeout=30.0):
            captured["url"] = request.full_url
            captured["headers"] = request.headers
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return io.BytesIO(json.dumps(payload).encode("utf-8"))

        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            model_id="gemini-3.8-flash",
            provider="gemini",
            gemini_api_key="test-key",
        )
        with unittest.mock.patch(
            "semantic_search_engine.agent.smol_agent.urlopen",
            side_effect=fake_urlopen,
        ):
            content = agent._request_selection("list files", [])

        self.assertIn("gemini-3.8-flash:generateContent", captured["url"])
        self.assertEqual(captured["headers"]["X-goog-api-key"], "test-key")
        self.assertEqual(captured["payload"]["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(agent.input_tokens, 150)
        self.assertEqual(agent.output_tokens, 12)
        self.assertIn('"selected_index":1', content)

    def test_gemini_zero_selection_is_normalized_to_abstention(self) -> None:
        self.mock_retriever.retrieve.return_value = [("filesystem:1871", 0.88)]
        self.mock_resolver.resolve.return_value = DummyDoc(
            "mkdir -p [DIRECTORIO]",
            "Crear árbol",
            "mkdir -p a/b",
        )
        agent = ReactCommandAgent(
            retriever=self.mock_retriever,
            command_resolver=self.mock_resolver,
            provider="gemini",
            gemini_api_key="test-key",
        )
        agent._request_selection = MagicMock(
            return_value='{"selected_index":0,"explanation":"No match."}'
        )

        result = agent.run("request unrelated to directories")

        self.assertEqual(result.fallback_reason, "model_abstained")
        self.assertTrue(result.structured_response_valid)

    def test_gemini_requires_api_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            ReactCommandAgent(
                retriever=self.mock_retriever,
                command_resolver=self.mock_resolver,
                provider="gemini",
            )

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
