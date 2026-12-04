"""Pruebas unitarias para el script de evaluación ReAct (evaluate_react_pipeline)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from evaluation.evaluate_react_pipeline import (
    MockReactAgent,
    compute_metrics,
    evaluate_query,
    generate_markdown_report,
    main,
    proposed_base_command,
)
from semantic_search_engine.agent.models import ReactAgentResult


class TestEvaluateReactPipeline(unittest.TestCase):
    def test_proposed_base_command_handles_paths_wrappers_and_invalid_shell(self) -> None:
        self.assertEqual(proposed_base_command("/usr/bin/mkdir -p a/b"), "mkdir")
        self.assertEqual(proposed_base_command("sudo -u nobody rm target"), "rm")
        self.assertEqual(proposed_base_command("env LC_ALL=C grep -i error file"), "grep")
        self.assertIsNone(proposed_base_command("echo 'unterminated"))

    def test_compute_metrics_empty(self) -> None:
        metrics = compute_metrics([])
        self.assertEqual(metrics["queries"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["correct_selections"], 0)
        self.assertEqual(metrics["structured_response_valid_count"], 0)
        self.assertEqual(metrics["model_selected_query_count"], 0)
        self.assertEqual(metrics["sandbox_execution_success_count"], 0)

    def test_compute_metrics_calculation(self) -> None:
        records = [
            {
                "selected_command_correct": True,
                "proposed_command_correct": True,
                "model_call_count": 1,
                "structured_response_valid": True,
                "model_selection_valid": True,
                "final_command_sandbox_attempted": True,
                "final_command_sandbox_success": True,
                "fallback_used": False,
                "latency_s": 1.5,
                "sandbox_execution_latency_s": 0.1,
                "end_to_end_latency_s": 1.6,
                "fallback_reason": None,
                "input_tokens": 10,
                "output_tokens": 3,
            },
            {
                "selected_command_correct": False,
                "proposed_command_correct": False,
                "model_call_count": 1,
                "structured_response_valid": False,
                "model_selection_valid": False,
                "final_command_sandbox_attempted": True,
                "final_command_sandbox_success": False,
                "fallback_used": True,
                "latency_s": 0.5,
                "sandbox_execution_latency_s": 0.5,
                "end_to_end_latency_s": 1.0,
                "fallback_reason": "invalid_json",
                "input_tokens": 20,
                "output_tokens": 4,
            },
        ]
        metrics = compute_metrics(records, 1.0, 2.0)
        self.assertEqual(metrics["queries"], 2)
        self.assertEqual(metrics["correct_selections"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["correct_proposals"], 1)
        self.assertEqual(metrics["proposal_accuracy"], 0.5)
        self.assertEqual(metrics["model_call_count"], 2)
        self.assertEqual(metrics["structured_response_valid_count"], 1)
        self.assertEqual(metrics["structured_response_valid_rate"], 0.5)
        self.assertEqual(metrics["model_selection_valid_count"], 1)
        self.assertEqual(metrics["model_selection_accuracy"], 1.0)
        self.assertEqual(metrics["fallback_correct_count"], 0)
        self.assertEqual(metrics["fallback_reasons"], {"invalid_json": 1})
        self.assertEqual(metrics["sandbox_attempt_count"], 2)
        self.assertEqual(metrics["sandbox_attempt_rate"], 1.0)
        self.assertEqual(metrics["sandbox_execution_success_count"], 1)
        self.assertEqual(metrics["sandbox_execution_success_rate"], 0.5)
        self.assertEqual(metrics["fallback_count"], 1)
        self.assertEqual(metrics["fallback_rate"], 0.5)
        self.assertEqual(metrics["avg_latency_s"], 1.0)
        self.assertEqual(metrics["avg_sandbox_execution_latency_s"], 0.3)
        self.assertEqual(metrics["avg_end_to_end_latency_s"], 1.3)
        self.assertEqual(metrics["input_tokens_total"], 30)
        self.assertEqual(metrics["output_tokens_total"], 7)
        self.assertEqual(metrics["estimated_cost_usd"], 0.000044)

    def test_evaluate_query_correct_selection(self) -> None:
        mock_agent = MagicMock()
        mock_agent.run.return_value = ReactAgentResult(
            proposed_command="mkdir -p new/dir",
            selected_alias="filesystem:1871",
            explanation="Usa -p para crear directorios padres",
            steps_taken=0,
            fallback_used=False,
            structured_response_valid=True,
            model_selection_valid=True,
            model_call_count=1,
            candidate_aliases=["filesystem:1871"],
            input_tokens=110,
            output_tokens=9,
        )

        mock_resolver = MagicMock()
        mock_doc = MagicMock()
        mock_doc.command = "mkdir -p [DIRECTORIO]"
        mock_resolver.resolve.return_value = mock_doc

        query_item = {
            "id": "filesystem.mkdir::1",
            "query": "crear carpetas anidadas",
            "language": "es",
            "partition": "development",
            "category": "filesystem",
            "relevant_commands": ["mkdir"],
            "capability_id": "filesystem.mkdir",
            "expected_function": "Create nested directories",
            "required_inputs": ["directory path"],
            "acceptance_criteria": ["The nested path exists after the command."],
            "must_not_assume": ["an unspecified path"],
            "clarification_required_when": ["the directory path is missing"],
        }

        rec = evaluate_query(query_item, mock_agent, mock_resolver)
        self.assertTrue(rec["selected_command_correct"])
        self.assertTrue(rec["proposed_command_correct"])
        self.assertTrue(rec["retrieval_hit"])
        self.assertEqual(rec["selected_base_command"], "mkdir")
        self.assertTrue(rec["structured_response_valid"])
        self.assertTrue(rec["model_selection_valid"])
        self.assertFalse(rec["final_command_sandbox_attempted"])
        self.assertFalse(rec["fallback_used"])
        self.assertEqual(rec["input_tokens"], 110)
        self.assertEqual(rec["output_tokens"], 9)
        self.assertEqual(
            rec["task_context"]["acceptance_criteria"],
            ["The nested path exists after the command."],
        )
        self.assertEqual(rec["trace"]["schema_version"], 1)

    def test_evaluate_query_runs_final_proposal_and_records_exit_status(self) -> None:
        mock_agent = MagicMock()
        mock_agent.run.return_value = ReactAgentResult(
            proposed_command="mkdir -p a/b",
            selected_alias="filesystem:1871",
            explanation="",
            steps_taken=1,
        )
        mock_resolver = MagicMock()
        mock_doc = MagicMock()
        mock_doc.command = "mkdir -p"
        mock_resolver.resolve.return_value = mock_doc
        sandbox = MagicMock()
        sandbox.run.return_value = MagicMock(
            success=True,
            exit_code=0,
            timed_out=False,
            backend="bubblewrap",
            stdout="",
            stderr="",
        )

        record = evaluate_query(
            {
                "id": "filesystem.mkdir::1",
                "query": "create a nested directory",
                "language": "en",
                "partition": "development",
                "category": "filesystem",
                "relevant_commands": ["mkdir"],
            },
            mock_agent,
            mock_resolver,
            sandbox=sandbox,
        )

        sandbox.run.assert_called_once_with("mkdir -p a/b", timeout=2.0)
        self.assertTrue(record["final_command_sandbox_success"])
        self.assertEqual(record["final_command_sandbox_backend"], "bubblewrap")
        self.assertEqual(
            record["acceptance_criteria_status"],
            "not_automatically_evaluated",
        )

    def test_generate_markdown_report(self) -> None:
        metrics = compute_metrics(
            [
                {
                    "selected_command_correct": True,
                    "proposed_command_correct": True,
                    "model_call_count": 1,
                    "structured_response_valid": True,
                    "model_selection_valid": True,
                    "final_command_sandbox_attempted": True,
                    "final_command_sandbox_success": True,
                    "fallback_used": False,
                    "fallback_reason": None,
                    "latency_s": 1.2,
                    "sandbox_execution_latency_s": 0.1,
                    "end_to_end_latency_s": 1.3,
                    "input_tokens": 15,
                    "output_tokens": 5,
                }
            ],
            1.0,
            2.0,
        )
        report_data = {
            "metadata": {
                "model": "qwen2.5:1.5b",
                "provider": "ollama",
                "input_price_per_million_usd": 1.0,
                "output_price_per_million_usd": 2.0,
                "mock_mode": True,
                "evaluated_at": "2026-11-20T12:00:00Z",
                "total_queries": 2,
                "dev_queries": 1,
                "test_queries": 1,
                "sandbox_backend": "bubblewrap",
            },
            "overall_metrics": metrics,
            "partitions": {
                "development": {
                    "metrics": metrics,
                    "model_usage": {"gemini/gemini-3.1-flash-lite": 1},
                    "language_metrics": {"es": metrics},
                },
                "test": {
                    "metrics": metrics,
                    "model_usage": {"qwen2.5:1.5b": 1},
                    "language_metrics": {"en": metrics},
                },
            },
        }

        md = generate_markdown_report(report_data)
        self.assertIn(
            "# Evaluación de selección estructurada: qwen2.5:1.5b",
            md,
        )
        self.assertIn("Acierto del modelo, selecciones válidas sin fallback", md)
        self.assertIn("Respuesta JSON estructuralmente válida", md)
        self.assertIn("100.0%", md)
        self.assertIn("Tokens entrada / salida", md)
        self.assertIn("Costo API estimado", md)
        self.assertIn("gemini/gemini-3.1-flash-lite", md)

    def test_thread_safe_wrappers_and_configure_cpu_threads(self) -> None:
        import threading
        from evaluation.evaluate_react_pipeline import (
            _ThreadSafeResolver,
            _ThreadSafeRetriever,
            configure_cpu_threads,
        )

        configure_cpu_threads(2)
        lock = threading.Lock()
        retriever = MagicMock()
        retriever.retrieve.return_value = [("filesystem:1", 0.9)]
        resolver = MagicMock()
        resolver.resolve.return_value = "doc"

        ts_ret = _ThreadSafeRetriever(retriever, lock)
        ts_res = _ThreadSafeResolver(resolver, lock)

        self.assertEqual(ts_ret.retrieve("q", top_k=3), [("filesystem:1", 0.9)])
        self.assertEqual(ts_res.resolve("filesystem:1"), "doc")


if __name__ == "__main__":
    unittest.main()
