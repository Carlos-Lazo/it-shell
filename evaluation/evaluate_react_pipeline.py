#!/usr/bin/env python3
"""Evalúa la selección estructurada de comandos sobre plain_source.yaml."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import urlopen

# Asegurar carga offline inmediata de embeddings si están cacheados
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from collections import Counter, defaultdict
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
from semantic_search_engine.agent.providers import (
    GEMINI_FAILOVER_POLICY,
    gemini_fallback_model_ids,
)
from semantic_search_engine.agent.smol_agent import (
    PROTOCOL_VERSION,
    SYSTEM_PROMPT,
    ReactCommandAgent,
)
from semantic_search_engine.pipeline_builder_service.command_resolver import CommandResolver
from semantic_search_engine.retrieval_service.bm25_search import HybridBM25Retriever
from semantic_search_engine.retrieval_service.retriever import (
    CommandDeduplicatingRetriever,
    FaissRetriever,
    SentenceTransformerEncoder,
)
from semantic_search_engine.sandbox.runner import AutoSandbox, SandboxRunner

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAPACITIES = ROOT / "evaluation/capacity/plain_source.yaml"
DEFAULT_CORPUS = ROOT / "dataset_builder/corpus"
DEFAULT_INDEX = ROOT / "dataset_builder/indexer/artifacts/bge-m3/index.faiss"
DEFAULT_ALIASES = ROOT / "dataset_builder/indexer/artifacts/bge-m3/aliases.npy"
DEFAULT_BM25_INDEX = (
    ROOT / "dataset_builder/indexer/artifacts/bm25_debian12_enriched_paraphrases_lucene9"
)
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
            steps_taken=0,
            fallback_used=False,
            structured_response_valid=True,
            model_selection_valid=True,
            candidate_aliases=[alias for alias, _ in hits],
        )


def ollama_metadata(base_url: str, model_name: str) -> dict[str, Any]:
    try:
        with urlopen(f"{base_url.rstrip('/')}/api/version", timeout=3) as response:
            version_payload = json.load(response)
        with urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=3) as response:
            tags_payload = json.load(response)
    except Exception as error:
        raise RuntimeError(f"Could not inspect local Ollama at {base_url}: {error}") from error

    model = next(
        (entry for entry in tags_payload.get("models", []) if entry.get("name") == model_name),
        None,
    )
    if model is None:
        available = ", ".join(
            entry.get("name", "<unnamed>")
            for entry in tags_payload.get("models", [])
        )
        raise RuntimeError(
            f"Model {model_name!r} is not available in Ollama. Available: {available}"
        )
    return {
        "version": version_payload.get("version"),
        "model": model.get("name"),
        "digest": model.get("digest"),
        "size_bytes": model.get("size"),
    }


def compute_metrics(
    records: list[dict[str, Any]],
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "queries": 0,
            "correct_selections": 0,
            "accuracy": 0.0,
            "correct_proposals": 0,
            "proposal_accuracy": 0.0,
            "retrieval_hit_count": 0,
            "retrieval_hit_rate": 0.0,
            "model_accuracy_given_retrieval_hit": 0.0,
            "model_call_count": 0,
            "provider_request_count": 0,
            "structured_response_valid_count": 0,
            "structured_response_valid_rate": 0.0,
            "model_selection_valid_count": 0,
            "model_selection_valid_rate": 0.0,
            "model_selected_query_count": 0,
            "model_selected_correct_count": 0,
            "model_selection_accuracy": 0.0,
            "fallback_correct_count": 0,
            "fallback_selection_accuracy": 0.0,
            "sandbox_attempt_count": 0,
            "sandbox_attempt_rate": 0.0,
            "sandbox_execution_success_count": 0,
            "sandbox_execution_success_rate": 0.0,
            "fallback_count": 0,
            "fallback_rate": 0.0,
            "fallback_reasons": {},
            "avg_latency_s": 0.0,
            "avg_sandbox_execution_latency_s": 0.0,
            "avg_end_to_end_latency_s": 0.0,
            "input_tokens_total": 0,
            "output_tokens_total": 0,
            "estimated_cost_usd": 0.0
            if input_price_per_million is not None
            and output_price_per_million is not None
            else None,
        }

    correct_count = sum(1 for r in records if r["selected_command_correct"])
    correct_proposal_count = sum(
        1 for r in records if r["proposed_command_correct"]
    )
    retrieval_hit_count = sum(1 for r in records if r.get("retrieval_hit"))
    retrieval_hit_correct_count = sum(
        1 for r in records if r.get("retrieval_hit") and r["selected_command_correct"]
    )
    sandbox_attempt_count = sum(
        1 for r in records if r["final_command_sandbox_attempted"]
    )
    sandbox_success_count = sum(
        1 for r in records if r["final_command_sandbox_success"]
    )
    fallback_count = sum(1 for r in records if r["fallback_used"])
    model_attempts = [r for r in records if r["model_call_count"] > 0]
    model_selections = [
        r
        for r in model_attempts
        if r["model_selection_valid"] and not r["fallback_used"]
    ]
    fallback_records = [r for r in records if r["fallback_used"]]
    valid_response_count = sum(
        1 for r in model_attempts if r["structured_response_valid"]
    )
    valid_selection_count = sum(
        1 for r in model_attempts if r["model_selection_valid"]
    )
    model_correct_count = sum(
        1 for r in model_selections if r["selected_command_correct"]
    )
    fallback_correct_count = sum(
        1 for r in fallback_records if r["selected_command_correct"]
    )
    total_latency = sum(r["latency_s"] for r in records)
    input_tokens_total = sum(r.get("input_tokens") or 0 for r in records)
    output_tokens_total = sum(r.get("output_tokens") or 0 for r in records)
    provider_request_count = sum(
        r.get("provider_request_count", 0) for r in records
    )
    fallback_reasons = Counter(
        r["fallback_reason"] or "unspecified"
        for r in fallback_records
    )
    estimated_cost = None
    if (
        input_price_per_million is not None
        and output_price_per_million is not None
    ):
        estimated_cost = round(
            (
                input_tokens_total * input_price_per_million
                + output_tokens_total * output_price_per_million
            )
            / 1_000_000,
            6,
        )

    return {
        "queries": total,
        "correct_selections": correct_count,
        "accuracy": round(correct_count / total, 4),
        "correct_proposals": correct_proposal_count,
        "proposal_accuracy": round(correct_proposal_count / total, 4),
        "retrieval_hit_count": retrieval_hit_count,
        "retrieval_hit_rate": round(retrieval_hit_count / total, 4),
        "model_accuracy_given_retrieval_hit": round(
            retrieval_hit_correct_count / retrieval_hit_count, 4
        ) if retrieval_hit_count else 0.0,
        "model_call_count": len(model_attempts),
        "provider_request_count": provider_request_count,
        "structured_response_valid_count": valid_response_count,
        "structured_response_valid_rate": round(
            valid_response_count / len(model_attempts), 4
        ) if model_attempts else 0.0,
        "model_selection_valid_count": valid_selection_count,
        "model_selection_valid_rate": round(
            valid_selection_count / len(model_attempts), 4
        ) if model_attempts else 0.0,
        "model_selected_query_count": len(model_selections),
        "model_selected_correct_count": model_correct_count,
        "model_selection_accuracy": round(
            model_correct_count / len(model_selections), 4
        ) if model_selections else 0.0,
        "fallback_correct_count": fallback_correct_count,
        "fallback_selection_accuracy": round(
            fallback_correct_count / len(fallback_records), 4
        ) if fallback_records else 0.0,
        "sandbox_attempt_count": sandbox_attempt_count,
        "sandbox_attempt_rate": round(sandbox_attempt_count / total, 4),
        "sandbox_execution_success_count": sandbox_success_count,
        "sandbox_execution_success_rate": round(sandbox_success_count / total, 4),
        "fallback_count": fallback_count,
        "fallback_rate": round(fallback_count / total, 4),
        "fallback_reasons": dict(sorted(fallback_reasons.items())),
        "avg_latency_s": round(total_latency / total, 2),
        "avg_sandbox_execution_latency_s": round(
            sum(record["sandbox_execution_latency_s"] for record in records) / total,
            2,
        ),
        "avg_end_to_end_latency_s": round(
            sum(record["end_to_end_latency_s"] for record in records) / total,
            2,
        ),
        "input_tokens_total": input_tokens_total,
        "output_tokens_total": output_tokens_total,
        "estimated_cost_usd": estimated_cost,
    }


def proposed_base_command(command: str) -> str | None:
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return None
    while tokens:
        token = tokens.pop(0)
        if token == "sudo":
            while tokens and tokens[0].startswith("-"):
                option = tokens.pop(0)
                if option in {"-u", "-g", "-h", "-p", "-C", "-T"} and tokens:
                    tokens.pop(0)
            continue
        if token == "env":
            while tokens and (
                tokens[0].startswith("-")
                or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0])
            ):
                tokens.pop(0)
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", token):
            continue
        return Path(token).name
    return None


def evaluate_query(
    query_item: dict[str, Any],
    agent: Any,
    command_resolver: Any,
    sandbox: SandboxRunner | None = None,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    res = agent.run(query_item["query"])
    agent_elapsed_s = time.perf_counter() - started_at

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
    relevant_set = set(relevant)
    retrieval_hit = False
    for alias in res.candidate_aliases:
        try:
            cand_doc = command_resolver.resolve(alias)
            cand_cmd = str(getattr(cand_doc, "command", "")).split(maxsplit=1)
            if cand_cmd and cand_cmd[0] in relevant_set:
                retrieval_hit = True
                break
        except Exception:
            continue
    proposal_base_command = proposed_base_command(res.proposed_command)
    proposal_is_correct = bool(
        proposal_base_command and proposal_base_command in relevant
    )
    sandbox_result = None
    sandbox_started_at = time.perf_counter()
    if sandbox is not None and res.proposed_command.strip():
        sandbox_result = sandbox.run(res.proposed_command, timeout=2.0)
    sandbox_elapsed_s = time.perf_counter() - sandbox_started_at
    end_to_end_elapsed_s = agent_elapsed_s + sandbox_elapsed_s

    return {
        "id": query_item["id"],
        "query": query_item["query"],
        "language": query_item["language"],
        "partition": query_item["partition"],
        "category": query_item["category"],
        "capability_id": query_item.get("capability_id"),
        "relevant_commands": relevant,
        "task_context": {
            "expected_function": query_item.get("expected_function", ""),
            "required_inputs": query_item.get("required_inputs", []),
            "acceptance_criteria": query_item.get("acceptance_criteria", []),
            "must_not_assume": query_item.get("must_not_assume", []),
            "clarification_required_when": query_item.get(
                "clarification_required_when", []
            ),
        },
        "proposed_command": res.proposed_command,
        "selected_alias": res.selected_alias,
        "selected_base_command": base_command,
        "selected_command_correct": is_correct,
        "proposed_base_command": proposal_base_command,
        "proposed_command_correct": proposal_is_correct,
        "retrieval_hit": retrieval_hit,
        "explanation": res.explanation,
        "model_id": res.model_id,
        "model_call_count": res.model_call_count,
        "provider_request_count": res.provider_request_count,
        "structured_response_valid": res.structured_response_valid,
        "model_selection_valid": res.model_selection_valid,
        "fallback_reason": res.fallback_reason,
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "candidate_aliases": res.candidate_aliases,
        "final_command_sandbox_attempted": sandbox_result is not None,
        "final_command_sandbox_success": bool(
            sandbox_result and sandbox_result.success
        ),
        "final_command_sandbox_exit_code": (
            sandbox_result.exit_code if sandbox_result else None
        ),
        "final_command_sandbox_timed_out": (
            sandbox_result.timed_out if sandbox_result else False
        ),
        "final_command_sandbox_backend": (
            sandbox_result.backend if sandbox_result else None
        ),
        "final_command_sandbox_stdout": (
            sandbox_result.stdout[:500] if sandbox_result else ""
        ),
        "final_command_sandbox_stderr": (
            sandbox_result.stderr[:500] if sandbox_result else ""
        ),
        "acceptance_criteria_status": "not_automatically_evaluated",
        "fallback_used": res.fallback_used,
        "agent_error": res.error,
        "trace": {
            "schema_version": 1,
            "model_provider": res.model_provider,
            "model_id": res.model_id,
            "steps_taken": res.steps_taken,
            "tools_called": res.tools_called,
            "candidate_details": res.candidate_details,
            "step_logs": res.to_dict()["step_logs"],
            "raw_model_response": res.raw_model_response,
        },
        "latency_s": round(agent_elapsed_s, 2),
        "sandbox_execution_latency_s": round(sandbox_elapsed_s, 2),
        "end_to_end_latency_s": round(end_to_end_elapsed_s, 2),
    }


def generate_markdown_report(report_data: dict[str, Any]) -> str:
    meta = report_data["metadata"]
    dev = report_data["partitions"]["development"]["metrics"]
    test = report_data["partitions"]["test"]["metrics"]
    overall = report_data["overall_metrics"]

    lines = [
        f"# Evaluación de selección estructurada: {meta['model']}",
        "",
        f"- **Fecha:** {meta['evaluated_at']}",
        f"- **Modelo:** `{meta['model']}` ({meta['provider']})",
        *(
            [f"- **Modelos de respaldo:** {', '.join(meta['model_fallbacks'])}"]
            if meta.get("model_fallbacks")
            else []
        ),
        f"- **Total consultas evaluadas:** {meta['total_queries']} ({meta['dev_queries']} dev, {meta['test_queries']} test)",
        f"- **Modo mock:** `{meta['mock_mode']}`",
        f"- **Sandbox requerido:** `{meta['sandbox_backend']}`",
        "- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.",
        "- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.",
        "",
        "## Resumen General",
        "",
        "| Métrica | Global | Development | Test |",
        "|---|---:|---:|---:|",
        f"| Consultas | {overall['queries']} | {dev['queries']} | {test['queries']} |",
        f"| Acierto de comando total (incluye fallback) | **{overall['accuracy']*100:.1f}%** ({overall['correct_selections']}/{overall['queries']}) | {dev['accuracy']*100:.1f}% | **{test['accuracy']*100:.1f}%** |",
        f"| Recall@K del retriever (comando en candidatos) | **{overall['retrieval_hit_rate']*100:.1f}%** ({overall['retrieval_hit_count']}/{overall['queries']}) | {dev['retrieval_hit_rate']*100:.1f}% | **{test['retrieval_hit_rate']*100:.1f}%** |",
        f"| Acierto dado retrieval exitoso | **{overall['model_accuracy_given_retrieval_hit']*100:.1f}%** | {dev['model_accuracy_given_retrieval_hit']*100:.1f}% | **{test['model_accuracy_given_retrieval_hit']*100:.1f}%** |",
        f"| Acierto del modelo, selecciones válidas sin fallback | **{overall['model_selection_accuracy']*100:.1f}%** ({overall['model_selected_correct_count']}/{overall['model_selected_query_count']}) | {dev['model_selection_accuracy']*100:.1f}% ({dev['model_selected_correct_count']}/{dev['model_selected_query_count']}) | **{test['model_selection_accuracy']*100:.1f}%** ({test['model_selected_correct_count']}/{test['model_selected_query_count']}) |",
        f"| Respuesta JSON estructuralmente válida | {overall['structured_response_valid_rate']*100:.1f}% ({overall['structured_response_valid_count']}/{overall['model_call_count']}) | {dev['structured_response_valid_rate']*100:.1f}% | {test['structured_response_valid_rate']*100:.1f}% |",
        f"| Selección válida dentro de candidatos | {overall['model_selection_valid_rate']*100:.1f}% ({overall['model_selection_valid_count']}/{overall['model_call_count']}) | {dev['model_selection_valid_rate']*100:.1f}% | {test['model_selection_valid_rate']*100:.1f}% |",
        f"| Acierto del fallback | {overall['fallback_selection_accuracy']*100:.1f}% ({overall['fallback_correct_count']}/{overall['fallback_count']}) | {dev['fallback_selection_accuracy']*100:.1f}% | {test['fallback_selection_accuracy']*100:.1f}% |",
        f"| Comando final terminó en sandbox (exit 0) | {overall['sandbox_execution_success_rate']*100:.1f}% ({overall['sandbox_execution_success_count']}/{overall['queries']}) | {dev['sandbox_execution_success_rate']*100:.1f}% | {test['sandbox_execution_success_rate']*100:.1f}% |",
        f"| Fallback | {overall['fallback_rate']*100:.1f}% ({overall['fallback_count']}/{overall['queries']}) | {dev['fallback_rate']*100:.1f}% | {test['fallback_rate']*100:.1f}% |",
        f"| Latencia media por query | {overall['avg_latency_s']}s | {dev['avg_latency_s']}s | {test['avg_latency_s']}s |",
        f"| Latencia media total (incluye sandbox final) | {overall['avg_end_to_end_latency_s']}s | {dev['avg_end_to_end_latency_s']}s | {test['avg_end_to_end_latency_s']}s |",
        f"| Tokens entrada / salida | {overall['input_tokens_total']} / {overall['output_tokens_total']} | {dev['input_tokens_total']} / {dev['output_tokens_total']} | {test['input_tokens_total']} / {test['output_tokens_total']} |",
        f"| Solicitudes enviadas al proveedor (incluye reintentos) | {overall['provider_request_count']} | {dev['provider_request_count']} | {test['provider_request_count']} |",
        "",
        "Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.",
        "",
    ]
    if overall["estimated_cost_usd"] is not None:
        lines.append(
            f"- **Costo API estimado:** ${overall['estimated_cost_usd']:.6f} USD "
            f"(entrada ${meta['input_price_per_million_usd']}/1M tokens; "
            f"salida ${meta['output_price_per_million_usd']}/1M tokens)."
        )
    lines.extend(["", "### Causas del fallback", "", "| Causa | Consultas |", "|---|---:|"])
    for reason, count in overall["fallback_reasons"].items():
        lines.append(f"| `{reason}` | {count} |")

    lines.extend(["", "### Modelos usados por consulta", "", "| Partición | Modelo usado | Consultas |", "|---|---|---:|"])
    for part_name in ("development", "test"):
        for used_model, count in report_data["partitions"][part_name][
            "model_usage"
        ].items():
            lines.append(f"| {part_name} | `{used_model}` | {count} |")

    lines.extend([
        "",
        "## Desglose por Idioma",
        "",
        "| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for part_name in ["development", "test"]:
        part = report_data["partitions"][part_name]
        for lang in ["en", "es"]:
            if lang in part["language_metrics"]:
                lm = part["language_metrics"][lang]
                lines.append(
                    f"| {part_name} / {lang} | {lm['queries']} | **{lm['accuracy']*100:.1f}%** | {lm['model_selection_accuracy']*100:.1f}% ({lm['model_selected_correct_count']}/{lm['model_selected_query_count']}) | {lm['fallback_rate']*100:.1f}% | {lm['sandbox_execution_success_rate']*100:.1f}% | {lm['avg_latency_s']}s |"
                )

    lines.append("")
    return "\n".join(lines)


def checkpoint_fingerprint(
    *,
    model: str,
    provider: str,
    api_base_fingerprint: str,
    ollama: dict[str, Any] | None,
    sandbox_backend: str,
    capacities_path: Path,
    corpus_dir: Path,
    index_path: Path,
    aliases_path: Path,
    partition: str,
    limit: int | None,
    model_timeout: float,
    candidate_count: int = 5,
    mock: bool,
    retrieval_mode: str = "dense",
    hybrid_alpha: float = 0.5,
    deduplicate_commands: bool = False,
    over_retrieve_k: int = 50,
    model_fallbacks: tuple[str, ...] = (),
) -> str:
    corpus_hashes = {
        path.relative_to(corpus_dir).as_posix(): sha256_file(path)
        for path in sorted(corpus_dir.glob("*.yaml"))
    }
    inputs = {
        "model": model,
        "model_fallbacks": model_fallbacks,
        "model_failover_policy": (
            GEMINI_FAILOVER_POLICY if provider == "gemini" else None
        ),
        "provider": provider,
        "api_base_sha256": api_base_fingerprint,
        "ollama": ollama,
        "sandbox_backend": sandbox_backend,
        "capacities_sha256": sha256_file(capacities_path),
        "corpus_sha256": corpus_hashes,
        "index_sha256": sha256_file(index_path),
        "aliases_sha256": sha256_file(aliases_path),
        "partition": partition,
        "limit": limit,
        "mock": mock,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "candidate_count": candidate_count,
        "include_example": True,
        "response_format": "json",
        "max_output_tokens": 128 if provider == "ollama" else 256,
        "sandbox_timeout_seconds": 2.0,
        "model_timeout_seconds": model_timeout,
        "protocol_version": PROTOCOL_VERSION,
        "retrieval_mode": retrieval_mode,
        "hybrid_alpha": hybrid_alpha,
        "deduplicate_commands": deduplicate_commands,
        "over_retrieve_k": over_retrieve_k,
    }
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True).encode("utf-8")
    ).hexdigest()


def save_checkpoint(path: Path, fingerprint: str, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(
        json.dumps({
            "run_fingerprint": fingerprint,
            "records": records,
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_path.replace(path)


class _ThreadSafeRetriever:
    def __init__(self, retriever: Any, lock: threading.Lock):
        self._retriever = retriever
        self._lock = lock

    def retrieve(self, query: str, top_k: int = 5) -> Any:
        with self._lock:
            return self._retriever.retrieve(query, top_k=top_k)


class _ThreadSafeResolver:
    def __init__(self, resolver: Any, lock: threading.Lock):
        self._resolver = resolver
        self._lock = lock

    def resolve(self, alias: str, retrieval_score: float = 0.0) -> Any:
        with self._lock:
            return self._resolver.resolve(alias, retrieval_score=retrieval_score)


def configure_cpu_threads(threads: int | None) -> None:
    if not threads or threads <= 0:
        return
    try:
        faiss.omp_set_num_threads(threads)
    except Exception:
        pass
    try:
        import torch

        torch.set_num_threads(threads)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacities", type=Path, default=DEFAULT_CAPACITIES)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--aliases", type=Path, default=DEFAULT_ALIASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MD_OUTPUT)
    parser.add_argument(
        "--model",
        help="ID del modelo en el proveedor elegido",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "gemini", "litellm"),
        default="ollama",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument(
        "--api-base",
        help="URL base opcional para un endpoint personalizado de LiteLLM",
    )
    parser.add_argument(
        "--api-key-env",
        help="Variable de entorno que contiene la clave API (no se guarda en el reporte)",
    )
    parser.add_argument("--model-timeout", type=float, default=120.0)
    parser.add_argument(
        "--input-price-per-million",
        type=float,
        help="Precio USD por millón de tokens de entrada para estimar costo externo",
    )
    parser.add_argument(
        "--output-price-per-million",
        type=float,
        help="Precio USD por millón de tokens de salida para estimar costo externo",
    )
    parser.add_argument("--threads", type=int, default=None, help="Hilos de CPU para PyTorch/FAISS")
    parser.add_argument("--num-thread", type=int, default=None, help="Parámetro num_thread enviado a Ollama")
    parser.add_argument("--workers", type=int, default=1, help="Cantidad de workers concurrentes para evaluar consultas")
    parser.add_argument("--candidate-count", type=int, default=5, help="Cantidad de candidatos entregados al modelo (por defecto: 5)")
    parser.add_argument("--retrieval-mode", choices=("dense", "hybrid_rrf"), default="dense", help="Estrategia de retrieval (dense o hybrid_rrf con BM25 paráfrasis)")
    parser.add_argument("--bm25-index", type=Path, default=DEFAULT_BM25_INDEX, help="Ruta al índice BM25 Lucene para modo hybrid_rrf")
    parser.add_argument("--hybrid-alpha", type=float, default=0.5, help="Peso dense vs BM25 en RRF (0.5 = igual peso)")
    parser.add_argument("--deduplicate-commands", action="store_true", help="Deduplica candidatos por comando base manteniendo el mejor score")
    parser.add_argument("--over-retrieve-k", type=int, default=50, help="Pool inicial antes de RRF/deduplicación")
    parser.add_argument("--partition", choices=("all", "development", "test"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="Límite máximo de consultas a evaluar")
    parser.add_argument("--mock", action="store_true", help="Usa MockReactAgent para pruebas sin daemon")
    parser.add_argument("--no-sandbox", action="store_true", default=False, help="Deshabilita sandbox (Horizonte A: solo sugerencia de comando, sin ejecución)")
    parser.add_argument("--checkpoint", type=Path, help="Ruta del checkpoint reanudable")
    args = parser.parse_args()
    if args.model_timeout <= 0:
        parser.error("--model-timeout must be positive")
    if (args.input_price_per_million is None) != (
        args.output_price_per_million is None
    ):
        parser.error(
            "--input-price-per-million and --output-price-per-million "
            "must be provided together"
        )
    for price in (args.input_price_per_million, args.output_price_per_million):
        if price is not None and price < 0:
            parser.error("Token prices must be non-negative")
    if args.provider == "ollama" and args.input_price_per_million is not None:
        parser.error("Token price options apply only to external API providers")
    if args.threads is not None and args.threads <= 0:
        parser.error("--threads must be positive")
    if args.num_thread is not None and args.num_thread <= 0:
        parser.error("--num-thread must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.candidate_count <= 0:
        parser.error("--candidate-count must be positive")
    if not 0.0 <= args.hybrid_alpha <= 1.0:
        parser.error("--hybrid-alpha must be between 0.0 and 1.0")
    if args.over_retrieve_k <= 0:
        parser.error("--over-retrieve-k must be positive")

    default_models = {
        "ollama": "qwen2.5:1.5b",
        "gemini": "gemini-3.8-flash",
    }
    model_id = args.model or default_models.get(args.provider)
    if not model_id:
        parser.error("--model is required for the litellm provider")
    if args.provider == "gemini" and "/" not in model_id:
        model_id = f"gemini/{model_id}"
    api_base = (
        args.ollama_url
        if args.provider == "ollama"
        else args.api_base
    )
    key_env = args.api_key_env or (
        "GEMINI_API_KEY"
        if args.provider == "gemini"
        else "MODEL_API_KEY"
    )
    api_key = os.environ.get(key_env) if args.provider != "ollama" else None
    if args.provider != "ollama" and not args.mock and not api_key:
        parser.error(f"--provider {args.provider} requires {key_env} in the environment")

    configure_cpu_threads(args.threads)

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive when provided")
    aliases = np.load(args.aliases, allow_pickle=False).astype(str)
    index = faiss.read_index(str(args.index))
    if (
        index.d != 1024
        or index.ntotal != len(aliases)
        or len(set(aliases)) != len(aliases)
    ):
        raise ValueError(
            "Expected an aligned BGE-M3 1024-d FAISS index and unique aliases"
        )
    queries = load_capacity_queries(args.capacities, args.corpus, set(aliases))
    if len(queries) != 122:
        raise ValueError(f"Expected 122 reviewed capacity queries, got {len(queries)}")

    if args.partition != "all":
        queries = [q for q in queries if q["partition"] == args.partition]

    if args.limit and args.limit > 0:
        queries = queries[:args.limit]
    elif args.partition == "all":
        development_count = sum(q["partition"] == "development" for q in queries)
        test_count = sum(q["partition"] == "test" for q in queries)
        if (development_count, test_count) != (86, 36):
            raise ValueError(
                "Expected fixed capacity split of 86 development and 36 test"
            )

    ollama_info = (
        ollama_metadata(args.ollama_url, model_id)
        if args.provider == "ollama" and not args.mock
        else None
    )
    disable_sandbox = args.mock or args.no_sandbox
    sandbox = None if disable_sandbox else AutoSandbox(force_backend="bubblewrap")
    sandbox_backend = sandbox.backend_name if sandbox else ("not_used_mock" if args.mock else "disabled_no_sandbox")
    fingerprint = checkpoint_fingerprint(
        model=model_id,
        provider=args.provider,
        api_base_fingerprint=hashlib.sha256(
            (api_base or "").encode("utf-8")
        ).hexdigest(),
        ollama=ollama_info,
        sandbox_backend=sandbox_backend,
        capacities_path=args.capacities,
        corpus_dir=args.corpus,
        index_path=args.index,
        aliases_path=args.aliases,
        partition=args.partition,
        limit=args.limit,
        model_timeout=args.model_timeout,
        candidate_count=args.candidate_count,
        mock=args.mock,
        retrieval_mode=args.retrieval_mode,
        hybrid_alpha=args.hybrid_alpha,
        deduplicate_commands=args.deduplicate_commands,
        over_retrieve_k=args.over_retrieve_k,
        model_fallbacks=(
            gemini_fallback_model_ids(model_id)
            if args.provider == "gemini"
            else ()
        ),
    )
    checkpoint_path = args.checkpoint or args.output.with_suffix(
        args.output.suffix + ".partial.json"
    )
    records: list[dict[str, Any]] = []
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("run_fingerprint") != fingerprint:
            raise ValueError(
                f"Checkpoint inputs do not match this run: {checkpoint_path}. "
                "Move it aside before starting a new evaluation."
            )
        records = checkpoint.get("records", [])
        completed_ids = [record["id"] for record in records]
        if len(set(completed_ids)) != len(completed_ids):
            raise ValueError(f"Checkpoint contains duplicate query records: {checkpoint_path}")

    print(
        f"[Evaluator] Iniciando evaluación con "
        f"{args.provider}/{model_id}"
    )
    print(
        f"[Evaluator] Total de consultas: {len(queries)} "
        f"(partición: {args.partition}); ya completadas: {len(records)}"
    )
    if sandbox:
        print(f"[Evaluator] Backend sandbox obligatorio: {sandbox_backend}")

    encoder = SentenceTransformerEncoder(BGE_MODEL)
    resolver: Any = CommandResolver(args.corpus)
    if args.retrieval_mode == "hybrid_rrf":
        retriever: Any = HybridBM25Retriever.from_paths(
            args.bm25_index,
            args.index,
            args.aliases,
            encoder,
            top_k=max(args.candidate_count, args.over_retrieve_k),
            alpha=args.hybrid_alpha,
            fusion_mode="rrf",
            over_retrieve_k=args.over_retrieve_k,
        )
    else:
        retriever = FaissRetriever(args.index, args.aliases, encoder)
    if args.deduplicate_commands:
        retriever = CommandDeduplicatingRetriever(
            retriever,
            resolver,
            over_retrieve_k=args.over_retrieve_k,
        )
    if args.workers > 1:
        retrieval_lock = threading.Lock()
        retriever = _ThreadSafeRetriever(retriever, retrieval_lock)
        resolver = _ThreadSafeResolver(resolver, retrieval_lock)

    if args.mock:
        agent = MockReactAgent(retriever, resolver, model_id=model_id)
    else:
        agent = ReactCommandAgent(
            retriever=retriever,
            command_resolver=resolver,
            sandbox=sandbox,
            model_id=model_id,
            api_base=api_base or "",
            timeout=args.model_timeout,
            num_thread=args.num_thread,
            candidate_count=args.candidate_count,
            provider=args.provider,
            api_key=api_key,
        )

    def _log_record(idx: int, rec: dict[str, Any]) -> None:
        status_sym = "✓" if rec["selected_command_correct"] else "✗"
        sandbox_status = (
            f"sandbox_exit={rec['final_command_sandbox_exit_code']}"
            if rec["final_command_sandbox_attempted"]
            else "sandbox_not_run"
        )
        selection_source = (
            f"fallback:{rec['fallback_reason']}"
            if rec["fallback_used"]
            else "model"
        )
        response_status = (
            "valid"
            if rec["structured_response_valid"]
            else "invalid"
            if rec["model_call_count"]
            else "not_attempted"
        )
        print(
            f"[{idx}/{len(queries)}] {status_sym} "
            f"({rec['language']}/{rec['partition']}) "
            f"{rec['query'][:40]}... -> {rec['selected_base_command']} "
            f"(model={rec.get('model_id') or 'no-response'}, "
            f"provider_requests={rec['provider_request_count']}, "
            f"command={'correct' if rec['selected_command_correct'] else 'incorrect'}, "
            f"source={selection_source}, json={response_status}, "
            f"{rec['latency_s']}s, {sandbox_status})",
            flush=True,
        )

    processed_ids = {record["id"] for record in records}
    pending_items = [
        (idx, q)
        for idx, q in enumerate(queries, start=1)
        if q["id"] not in processed_ids
    ]

    if args.workers == 1:
        for idx, q in pending_items:
            rec = evaluate_query(q, agent, resolver, sandbox=sandbox)
            records.append(rec)
            processed_ids.add(q["id"])
            save_checkpoint(checkpoint_path, fingerprint, records)
            _log_record(idx, rec)
    else:
        records_by_id = {record["id"]: record for record in records}
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_item = {
                executor.submit(evaluate_query, q, agent, resolver, sandbox=sandbox): (idx, q)
                for idx, q in pending_items
            }
            for future in as_completed(future_to_item):
                idx, q = future_to_item[future]
                rec = future.result()
                records_by_id[q["id"]] = rec
                ordered_records = [
                    records_by_id[item["id"]]
                    for item in queries
                    if item["id"] in records_by_id
                ]
                records = ordered_records
                save_checkpoint(checkpoint_path, fingerprint, records)
                _log_record(idx, rec)

    dev_records = [r for r in records if r["partition"] == "development"]
    test_records = [r for r in records if r["partition"] == "test"]

    def partition_summary(part_recs: list[dict[str, Any]]) -> dict[str, Any]:
        en_recs = [r for r in part_recs if r["language"] == "en"]
        es_recs = [r for r in part_recs if r["language"] == "es"]
        return {
            "metrics": compute_metrics(
                part_recs,
                args.input_price_per_million,
                args.output_price_per_million,
            ),
            "model_usage": dict(
                sorted(
                    Counter(
                        record.get("model_id") or "no_model_response"
                        for record in part_recs
                    ).items()
                )
            ),
            "language_metrics": {
                "en": compute_metrics(
                    en_recs,
                    args.input_price_per_million,
                    args.output_price_per_million,
                ),
                "es": compute_metrics(
                    es_recs,
                    args.input_price_per_million,
                    args.output_price_per_million,
                ),
            },
            "queries": part_recs,
        }

    report = {
        "schema_version": 3,
        "kind": "structured_command_selection_evaluation",
        "metadata": {
            "model": model_id,
            "provider": args.provider,
            "model_fallbacks": (
                list(gemini_fallback_model_ids(model_id))
                if args.provider == "gemini"
                else []
            ),
            "model_failover_policy": (
                GEMINI_FAILOVER_POLICY if args.provider == "gemini" else None
            ),
            "api_key_env": key_env if args.provider != "ollama" else None,
            "api_base_sha256": hashlib.sha256(
                (api_base or "").encode("utf-8")
            ).hexdigest(),
            "mock_mode": args.mock,
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_queries": len(records),
            "dev_queries": len(dev_records),
            "test_queries": len(test_records),
            "partition_requested": args.partition,
            "ollama": ollama_info,
            "input_price_per_million_usd": args.input_price_per_million,
            "output_price_per_million_usd": args.output_price_per_million,
            "sandbox_backend": sandbox_backend,
            "sandbox_timeout_seconds": 2.0,
            "model_timeout_seconds": args.model_timeout,
            "selection_mode": "single_turn_structured_json",
            "candidate_count": args.candidate_count,
            "retrieval_mode": args.retrieval_mode,
            "hybrid_alpha": args.hybrid_alpha,
            "deduplicate_commands": args.deduplicate_commands,
            "over_retrieve_k": args.over_retrieve_k,
            "protocol_version": PROTOCOL_VERSION,
            "acceptance_criteria_status": (
                "run evaluation/evaluate_functional_judge.py separately; "
                "sandbox success alone does not establish task completion"
            ),
            "provenance": {
                "capacities_sha256": sha256_file(args.capacities),
                "index_sha256": sha256_file(args.index),
                "aliases_sha256": sha256_file(args.aliases),
                "corpus_sha256": {
                    path.relative_to(args.corpus).as_posix(): sha256_file(path)
                    for path in sorted(args.corpus.glob("*.yaml"))
                },
                "embedding_model": BGE_MODEL,
            },
        },
        "overall_metrics": compute_metrics(
            records,
            args.input_price_per_million,
            args.output_price_per_million,
        ),
        "partitions": {
            "development": partition_summary(dev_records),
            "test": partition_summary(test_records),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_temp = args.output.with_name(args.output.name + ".tmp")
    output_temp.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    output_temp.replace(args.output)
    print(f"\n[Evaluator] Reporte JSON guardado en: {args.output}")

    md_report = generate_markdown_report(report)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_temp = args.markdown_output.with_name(args.markdown_output.name + ".tmp")
    markdown_temp.write_text(md_report, encoding="utf-8")
    markdown_temp.replace(args.markdown_output)
    checkpoint_path.unlink(missing_ok=True)
    print(f"[Evaluator] Reporte Markdown guardado en: {args.markdown_output}")


if __name__ == "__main__":
    main()
