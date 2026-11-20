"""Data models for isolated command execution and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SandboxFixture:
    """Archivos y directorios iniciales a colocar en el entorno aislado."""
    files: dict[str, str | bytes] = field(default_factory=dict)
    directories: list[str] = field(default_factory=list)
    env_vars: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SandboxExecutionResult:
    """Resultado detallado de la ejecución aislada de un comando."""
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool
    created_files: list[str] = field(default_factory=list)
    created_directories: list[str] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    backend: str = "unknown"

    @property
    def success(self) -> bool:
        """Indica si el comando finalizó con código 0 y sin timeout."""
        return self.exit_code == 0 and not self.timed_out

    def to_summary_dict(self) -> dict[str, Any]:
        """Representación compacta para el prompt del agente o logs."""
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "success": self.success,
            "timed_out": self.timed_out,
            "stdout": self.stdout.strip()[:300],
            "stderr": self.stderr.strip()[:300],
            "created_files": self.created_files,
            "created_directories": self.created_directories,
            "modified_files": self.modified_files,
            "deleted_files": self.deleted_files,
        }
