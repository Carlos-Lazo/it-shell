"""Herramientas (smolagents.Tool) para el agente ReAct de IT-Shell."""

from __future__ import annotations

import json
from typing import Any

from smolagents import Tool

from semantic_search_engine.sandbox.models import (
    SandboxExecutionResult,
    SandboxFixture,
)
from semantic_search_engine.sandbox.runner import AutoSandbox, SandboxRunner


class SearchCandidatesTool(Tool):
    """Herramienta para buscar candidatos densos en el índice vectorial FAISS/BGE-M3."""

    name = "search_candidates"
    description = (
        "Busca comandos CLI candidatos en el índice vectorial a partir de una descripción en lenguaje natural. "
        "Devuelve una lista clasificada con alias, comando base, intención y score de similitud."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "Texto de búsqueda o descripción de la tarea técnica (en inglés o español).",
        },
        "top_k": {
            "type": "integer",
            "description": "Cantidad de candidatos a recuperar (por defecto: 5, máximo: 10).",
            "default": 5,
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, retriever: Any, command_resolver: Any):
        super().__init__()
        self.retriever = retriever
        self.command_resolver = command_resolver

    def forward(self, query: str, top_k: int = 5) -> str:
        k = max(1, min(int(top_k or 5), 10))
        try:
            hits = self.retriever.retrieve(query, top_k=k)
        except Exception as exc:
            return f"Error al consultar el índice: {exc}"

        if not hits:
            return "No se encontraron candidatos para la búsqueda indicada."

        lines = [f"Resultados ({len(hits)} candidatos):"]
        for rank, (alias, score) in enumerate(hits, start=1):
            try:
                doc = self.command_resolver.resolve(alias)
                cmd = doc.command if hasattr(doc, "command") else str(alias)
                intent = doc.intent if hasattr(doc, "intent") else ""
            except Exception:
                cmd = str(alias)
                intent = ""
            lines.append(f"{rank}. Alias: {alias} | Comando: {cmd} | Intent: {intent} (Score: {score:.3f})")

        return "\n".join(lines)


class InspectCommandSyntaxTool(Tool):
    """Herramienta para inspeccionar la documentación curada del corpus YAML."""

    name = "inspect_command_syntax"
    description = (
        "Recupera la documentación estructurada de un comando a partir de su alias (ej. 'filesystem:1871'). "
        "Devuelve el comando base, la intención exacta y el ejemplo representativo del manual."
    )
    inputs = {
        "alias": {
            "type": "string",
            "description": "Identificador exacto del comando en formato 'categoría:id' (ej. 'filesystem:1871', 'networking:1085').",
        }
    }
    output_type = "string"

    def __init__(self, command_resolver: Any):
        super().__init__()
        self.command_resolver = command_resolver

    def forward(self, alias: str) -> str:
        clean_alias = alias.strip().strip("'\"")
        try:
            doc = self.command_resolver.resolve(clean_alias)
        except Exception as exc:
            return f"No se pudo resolver el alias '{clean_alias}': {exc}"

        return (
            f"Alias: {clean_alias}\n"
            f"Comando documentado: {getattr(doc, 'command', 'N/A')}\n"
            f"Función esperada: {getattr(doc, 'intent', 'N/A')}\n"
            f"Ejemplo de uso: {getattr(doc, 'example', 'N/A')}"
        )


class TestInSandboxTool(Tool):
    """Herramienta para probar comandos en un entorno aislado y verificar sus efectos."""

    name = "test_in_sandbox"
    description = (
        "Ejecuta un comando en un sandbox descartable seguro (sin acceso a red, sistema de archivos de solo lectura y workspace temporal en RAM). "
        "Devuelve el código de salida, salida estándar, errores y qué archivos o directorios fueron creados/modificados."
    )
    inputs = {
        "command": {
            "type": "string",
            "description": "Comando CLI completo a ensayar (ej. 'mkdir -p a/b/c', 'touch file.txt', 'grep -i foo log.txt').",
        },
        "fixture_type": {
            "type": "string",
            "description": "Entorno inicial opcional: 'default' (vacío), 'sample_files' (crea data.txt y log.txt), o 'pattern_files'.",
            "default": "default",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, sandbox: SandboxRunner | None = None):
        super().__init__()
        self.sandbox = sandbox or AutoSandbox()
        self.last_execution: SandboxExecutionResult | None = None
        self.last_error: str | None = None
        self.last_attempted = False

    def forward(self, command: str, fixture_type: str = "default") -> str:
        self.last_execution = None
        self.last_error = None
        self.last_attempted = True
        clean_cmd = command.strip().strip("'\"")
        fixture = None

        if fixture_type == "sample_files":
            fixture = SandboxFixture(
                files={
                    "data.txt": "alpha 100\nbeta 200\ngamma 300\n",
                    "log.txt": "2026-11-20 ERROR connection timeout\n2026-11-20 INFO ok\n",
                }
            )
        elif fixture_type == "pattern_files":
            fixture = SandboxFixture(
                files={
                    "patterns.txt": "ERROR\nWARN\n",
                    "input.log": "2026-11-20 INFO ready\n2026-11-20 ERROR failed\n",
                }
            )

        try:
            res = self.sandbox.run(clean_cmd, fixture=fixture, timeout=2.0)
        except Exception as exc:
            self.last_error = str(exc)
            return f"Error al ejecutar en sandbox: {exc}"
        self.last_execution = res

        status_str = "ÉXITO (Exit code: 0)" if res.success else f"FALLÓ (Exit code: {res.exit_code})"
        if res.timed_out:
            status_str += " [TIMED OUT tras 2.0s]"

        details = [f"Resultado: {status_str}"]
        if res.stdout.strip():
            details.append(f"STDOUT: {res.stdout.strip()[:300]}")
        if res.stderr.strip():
            details.append(f"STDERR: {res.stderr.strip()[:300]}")
        if res.created_directories:
            details.append(f"Directorios creados: {', '.join(res.created_directories)}")
        if res.created_files:
            details.append(f"Archivos creados: {', '.join(res.created_files)}")
        if res.modified_files:
            details.append(f"Archivos modificados: {', '.join(res.modified_files)}")
        if res.deleted_files:
            details.append(f"Archivos eliminados: {', '.join(res.deleted_files)}")

        return "\n".join(details)
