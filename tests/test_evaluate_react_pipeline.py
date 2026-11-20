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
)
from semantic_search_engine.agent.models import ReactAgentResult


class TestEvaluateReactPipeline(unittest.TestCase):
    def test_compute_metrics_empty(self) -> None:
        metrics = compute_metrics([])
        self.assertEqual(metrics["queries"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)

    def test_compute_metrics_calculation(self) -> None:
        records = [
            {
                "selected_command_correct": True,
                "sandbox_verified": True,
                "fallback_used": False,
                "steps_taken": 2,
                "latency_s": 1.5,
            },
            {
                "selected_command_correct": False,
                "sandbox_verified": False,
                "fallback_used": True,
                "steps_taken": 1,
                "latency_s": 0.5,
            },
        ]
        metrics = compute_metrics(records)
        self.assertEqual(metrics["queries"], 2)
        self.assertEqual(metrics["correct_selections"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["sandbox_verified_count"], 1)
        self.assertEqual(metrics["sandbox_verified_rate"], 0.5)
        self.assertEqual(metrics["fallback_count"], 1)
        self.assertEqual(metrics["fallback_rate"], 0.5)
        self.assertEqual(metrics["avg_steps"], 1.5)
        self.assertEqual(metrics["avg_latency_s"], 1.0)

    def test_evaluate_query_correct_selection(self) -> None:
        mock_agent = MagicMock()
        mock_agent.run.return_value = ReactAgentResult(
            proposed_command="mkdir -p new/dir",
            selected_alias="filesystem:1871",
            explanation="Usa -p para crear directorios padres",
            steps_taken=2,
            tools_called=["search_candidates", "test_in_sandbox"],
            sandbox_verified=True,
            sandbox_exit_code=0,
            fallback_used=False,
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
        }

        rec = evaluate_query(query_item, mock_agent, mock_resolver)
        self.assertTrue(rec["selected_command_correct"])
        self.assertEqual(rec["selected_base_command"], "mkdir")
        self.assertTrue(rec["sandbox_verified"])
        self.assertFalse(rec["fallback_used"])

    def test_generate_markdown_report(self) -> None:
        report_data = {
            "metadata": {
                "model": "qwen2.5:1.5b",
                "mock_mode": True,
                "evaluated_at": "2026-11-20T12:00:00Z",
                "total_queries": 2,
                "dev_queries": 1,
                "test_queries": 1,
            },
            "overall_metrics": {
                "queries": 2,
                "correct_selections": 2,
                "accuracy": 1.0,
                "sandbox_verified_rate": 1.0,
                "avg_steps": 2.0,
                "avg_latency_s": 1.2,
                "fallback_rate": 0.0,
            },
            "partitions": {
                "development": {
                    "metrics": {
                        "queries": 1,
                        "accuracy": 1.0,
                        "sandbox_verified_rate": 1.0,
                        "avg_steps": 2.0,
                        "avg_latency_s": 1.2,
                        "fallback_rate": 0.0,
                    },
                    "language_metrics": {
                        "es": {
                            "queries": 1,
                            "accuracy": 1.0,
                            "sandbox_verified_rate": 1.0,
                            "avg_latency_s": 1.2,
                        }
                    },
                },
                "test": {
                    "metrics": {
                        "queries": 1,
                        "accuracy": 1.0,
                        "sandbox_verified_rate": 1.0,
                        "avg_steps": 2.0,
                        "avg_latency_s": 1.2,
                        "fallback_rate": 0.0,
                    },
                    "language_metrics": {
                        "en": {
                            "queries": 1,
                            "accuracy": 1.0,
                            "sandbox_verified_rate": 1.0,
                            "avg_latency_s": 1.2,
                        }
                    },
                },
            },
        }

        md = generate_markdown_report(report_data)
        self.assertIn("# Evaluación de Agente ReAct: qwen2.5:1.5b", md)
        self.assertIn("100.0%", md)


if __name__ == "__main__":
    unittest.main()
