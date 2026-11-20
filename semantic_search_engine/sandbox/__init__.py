"""Módulo de Sandbox para ejecución y verificación aislada de comandos CLI."""

from __future__ import annotations

from semantic_search_engine.sandbox.models import (
    SandboxExecutionResult,
    SandboxFixture,
)
from semantic_search_engine.sandbox.runner import (
    AutoSandbox,
    BubblewrapSandbox,
    IsolatedTempDirSandbox,
    SandboxRunner,
)

__all__ = [
    "AutoSandbox",
    "BubblewrapSandbox",
    "IsolatedTempDirSandbox",
    "SandboxExecutionResult",
    "SandboxFixture",
    "SandboxRunner",
]
