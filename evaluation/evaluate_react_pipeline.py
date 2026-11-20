#!/usr/bin/env python3
"""Evalúa el agente ReAct con smolagents y verificación en sandbox sobre plain_source.yaml."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time

# Asegurar carga offline inmediata de embeddings si están cacheados
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from evaluation.evaluate_capacity_retrieval import (
    load_capacity_queries,
    load_source_commands,
    sha256_file,
)
from semantic_search_engine.agent.models import ReactAgentResult
from semantic_search_engine.agent.smol_agent import ReactCommandAgent
from semantic_search_engine.pipeline_builder_service.command_resolver import CommandResolver
from semantic_search_engine.retrieval_service.retriever import (
    FaissRetriever,
    SentenceTransformerEncoder,
)
from semantic_search_engine.sandbox.runner import AutoSandbox

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAPACITIES = ROOT / "evaluation/capacity/plain_source.yaml"
DEFAULT_CORPUS = ROOT / "dataset_builder/corpus"
DEFAULT_INDEX = ROOT / "dataset_builder/indexer/artifacts/bge-m3/index.faiss"
DEFAULT_ALIASES = ROOT / "dataset_builder/indexer/artifacts/bge-m3/aliases.npy"
DEFAULT_OUTPUT = ROOT / "evaluation/capacity/react_pipeline_evaluation.json"
DEFAULT_MD_OUTPUT = ROOT / "evaluation/capacity/react_pipeline_report.md"
BGE_MODEL = "BAAI/bge-m3"


class MockReactAgent:
    """Mock agent para pruebas unitarias y entornos sin daemon de Ollama."""

    def __init__(self, retriever: Any, command_resolver: Any, model_id: str = "mock"):
        self.retriever = retriever
        self.command_resolver = command_resolver
        self.model_id = model_id

    def run(self, query: str) -> ReactAgentResult:
        hits = self.retriever.retrieve(query, top_k=3)
        if not hits:
            return ReactAgentResult(
                proposed_command="",
                selected_alias=None,
                explanation="No se encontraron candidatos",
                steps_taken=1,
                tools_called=["search_candidates"],
                fallback_used=True,
            )

        top_alias, _ = hits[0]
        doc = self.command_resolver.resolve(top_alias)
        cmd = getattr(doc, "command", top_alias)
        return ReactAgentResult(
            proposed_command=cmd,
            selected_alias=top_alias,
            explanation=f"Selección simulada: {cmd}",
            steps_taken=2,
            tools_called=["search_candidates", "test_in_sandbox"],
            sandbox_verified=True,
            sandbox_exit_code=0,
            fallback_used=False,
        )


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "queries": 0,
            "accuracy": 0.0,
            "sandbox_verified_rate": 0.0,
            "fallback_rate": 0.0,
            "avg_steps": 0.0,
            "avg_latency_s": 0.0,
        }

    correct_count = sum(1 for r in records if r["selected_command_correct"])
    verified_count = sum(1 for r in records if r["sandbox_verified"])
    fallback_count = sum(1 for r in records if r["fallback_used"])
    total_steps = sum(r["steps_taken"] for r in records)
    total_latency = sum(r["latency_s"] for r in records)

    return {
        "queries": total,
        "correct_selections": correct_count,
        "accuracy": round(correct_count / total, 4),
        "sandbox_verified_count": verified_count,
        "sandbox_verified_rate": round(verified_count / total, 4),
        "fallback_count": fallback_count,
        "fallback_rate": round(fallback_count / total, 4),
        "avg_steps": round(total_steps / total, 2),
        "avg_latency_s": round(total_latency / total, 2),
    }


def evaluate_query(
    query_item: dict[str, Any],
    agent: Any,
    command_resolver: Any,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    res = agent.run(query_item["query"])
    elapsed_s = time.perf_counter() - started_at

    # Determinar comando base
    base_command = None
    if res.selected_alias:
        try:
            doc = command_resolver.resolve(res.selected_alias)
            base_command = getattr(doc, "command", "").split()[0]
        except Exception:
            pass

    if not base_command and res.proposed_command:
        base_command = res.proposed_command.split()[0]

    relevant = query_item.get("relevant_commands", [])
    is_correct = bool(base_command and base_command in relevant)

    return {
        "id": query_item["id"],
        "query": query_item["query"],
        "language": query_item["language"],
        "partition": query_item["partition"],
        "category": query_item["category"],
        "relevant_commands": relevant,
        "proposed_command": res.proposed_command,
        "selected_alias": res.selected_alias,
        "selected_base_command": base_command,
        "selected_command_correct": is_correct,
        "explanation": res.explanation,
        "steps_taken": res.steps_taken,
        "tools_called": res.tools_called,
        "sandbox_verified": res.sandbox_verified,
        "sandbox_exit_code": res.sandbox_exit_code,
        "fallback_used": res.fallback_used,
        "latency_s": round(elapsed_s, 2),
    }


def generate_markdown_report(report_data: dict[str, Any]) -> str:
    meta = report_data["metadata"]
    dev = report_data["partitions"]["development"]["metrics"]
    test = report_data["partitions"]["test"]["metrics"]
    overall = report_data["overall_metrics"]

    lines = [
        f"# Evaluación de Agente ReAct: {meta['model']}",
        "",
        f"- **Fecha:** {meta['evaluated_at']}",
        f"- **Modelo:** `{meta['model']}` (Ollama)",
        f"- **Total consultas evaluadas:** {meta['total_queries']} ({meta['dev_queries']} dev, {meta['test_queries']} test)",
        f"- **Modo mock:** `{meta['mock_mode']}`",
        "",
        "## Resumen General",
        "",
        "| Métrica | Global | Development | Test |",
        "|---|---:|---:|---:|",
        f"| Consultas | {overall['queries']} | {dev['queries']} | {test['queries']} |",
        f"| Acierto de comando | **{overall['accuracy']*100:.1f}%** ({overall['correct_selections']}/{overall['queries']}) | {dev['accuracy']*100:.1f}% | **{test['accuracy']*100:.1f}%** |",
        f"| Verificación en Sandbox | {overall['sandbox_verified_rate']*100:.1f}% | {dev['sandbox_verified_rate']*100:.1f}% | {test['sandbox_verified_rate']*100:.1f}% |",
        f"| Pasos promedio ReAct | {overall['avg_steps']} | {dev['avg_steps']} | {test['avg_steps']} |",
        f"| Latencia media por query | {overall['avg_latency_s']}s | {dev['avg_latency_s']}s | {test['avg_latency_s']}s |",
        f"| Tasa de fallback | {overall['fallback_rate']*100:.1f}% | {dev['fallback_rate']*100:.1f}% | {test['fallback_rate']*100:.1f}% |",
        "",
        "## Desglose por Idioma",
        "",
        "| Partición / Idioma | Consultas | Acierto | Verif. Sandbox | Latencia Media |",
        "|---|---:|---:|---:|---:|",
    ]

    for part_name in ["development", "test"]:
        part = report_data["partitions"][part_name]
        for lang in ["en", "es"]:
            if lang in part["language_metrics"]:
                lm = part["language_metrics"][lang]
                lines.append(
                    f"| {part_name} / {lang} | {lm['queries']} | **{lm['accuracy']*100:.1f}%** | {lm['sandbox_verified_rate']*100:.1f}% | {lm['avg_latency_s']}s |"
                )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacities", type=Path, default=DEFAULT_CAPACITIES)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--aliases", type=Path, default=DEFAULT_ALIASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MD_OUTPUT)
    parser.add_argument("--model", default="qwen2.5:1.5b", help="Modelo para ReAct (ej. qwen2.5:1.5b o qwen2.5-coder:1.5b)")
    parser.add_argument("--partition", choices=("all", "development", "test"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="Límite máximo de consultas a evaluar")
    parser.add_argument("--mock", action="store_true", help="Usa MockReactAgent para pruebas sin daemon")
    args = parser.parse_args()

    aliases = np.load(args.aliases, allow_pickle=False).astype(str)
    queries = load_capacity_queries(args.capacities, args.corpus, set(aliases))

    if args.partition != "all":
        queries = [q for q in queries if q["partition"] == args.partition]

    if args.limit and args.limit > 0:
        queries = queries[:args.limit]

    print(f"[Evaluator] Iniciando evaluación ReAct con modelo: {args.model}")
    print(f"[Evaluator] Total de consultas a procesar: {len(queries)} (partición: {args.partition})")

    encoder = SentenceTransformerEncoder(BGE_MODEL)
    retriever = FaissRetriever(args.index, args.aliases, encoder)
    resolver = CommandResolver(args.corpus)
    sandbox = AutoSandbox()

    if args.mock:
        agent = MockReactAgent(retriever, resolver, model_id=args.model)
    else:
        agent = ReactCommandAgent(
            retriever=retriever,
            command_resolver=resolver,
            sandbox=sandbox,
            model_id=args.model,
        )

    records: list[dict[str, Any]] = []
    for idx, q in enumerate(queries, start=1):
        rec = evaluate_query(q, agent, resolver)
        records.append(rec)
        status_sym = "✓" if rec["selected_command_correct"] else "✗"
        print(f"[{idx}/{len(queries)}] {status_sym} ({rec['language']}/{rec['partition']}) {rec['query'][:40]}... -> {rec['selected_base_command']} ({rec['latency_s']}s)")

    dev_records = [r for r in records if r["partition"] == "development"]
    test_records = [r for r in records if r["partition"] == "test"]

    def partition_summary(part_recs: list[dict[str, Any]]) -> dict[str, Any]:
        en_recs = [r for r in part_recs if r["language"] == "en"]
        es_recs = [r for r in part_recs if r["language"] == "es"]
        return {
            "metrics": compute_metrics(part_recs),
            "language_metrics": {
                "en": compute_metrics(en_recs),
                "es": compute_metrics(es_recs),
            },
            "queries": part_recs,
        }

    report = {
        "schema_version": 1,
        "kind": "react_pipeline_evaluation",
        "metadata": {
            "model": args.model,
            "mock_mode": args.mock,
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_queries": len(records),
            "dev_queries": len(dev_records),
            "test_queries": len(test_records),
        },
        "overall_metrics": compute_metrics(records),
        "partitions": {
            "development": partition_summary(dev_records),
            "test": partition_summary(test_records),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Evaluator] Reporte JSON guardado en: {args.output}")

    md_report = generate_markdown_report(report)
    args.markdown_output.write_text(md_report, encoding="utf-8")
    print(f"[Evaluator] Reporte Markdown guardado en: {args.markdown_output}")


if __name__ == "__main__":
    main()
