"""Runners para ejecución aislada de comandos CLI (Bubblewrap y TempDir aislado)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Protocol

from semantic_search_engine.sandbox.models import (
    SandboxExecutionResult,
    SandboxFixture,
)


class SandboxRunner(Protocol):
    """Protocolo común para runners de sandboxing."""
    def run(
        self,
        command: str,
        fixture: SandboxFixture | None = None,
        timeout: float = 2.0,
    ) -> SandboxExecutionResult:
        ...


def _scan_filesystem(root: Path) -> dict[str, tuple[bool, int, float]]:
    """Escanea el árbol de directorios retornando {ruta_relativa: (es_dir, tam, mtime)}."""
    state: dict[str, tuple[bool, int, float]] = {}
    if not root.exists():
        return state

    for path in root.rglob("*"):
        try:
            rel_str = path.relative_to(root).as_posix()
            stat = path.stat()
            state[rel_str] = (path.is_dir(), stat.st_size, stat.st_mtime)
        except OSError:
            continue
    return state


def _compute_fs_diff(
    before: dict[str, tuple[bool, int, float]],
    after: dict[str, tuple[bool, int, float]],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Calcula diferencias: (created_files, created_dirs, modified_files, deleted_files)."""
    created_files: list[str] = []
    created_dirs: list[str] = []
    modified_files: list[str] = []
    deleted_files: list[str] = []

    for rel_path, (is_dir, size, mtime) in after.items():
        if rel_path not in before:
            if is_dir:
                created_dirs.append(rel_path)
            else:
                created_files.append(rel_path)
        else:
            prev_is_dir, prev_size, prev_mtime = before[rel_path]
            if not is_dir and (size != prev_size or mtime != prev_mtime):
                modified_files.append(rel_path)

    for rel_path, (is_dir, _, _) in before.items():
        if rel_path not in after:
            deleted_files.append(rel_path)

    return (
        sorted(created_files),
        sorted(created_dirs),
        sorted(modified_files),
        sorted(deleted_files),
    )


def _setup_fixture(workspace: Path, fixture: SandboxFixture | None) -> None:
    """Prepara los archivos y directorios iniciales de una prueba en el workspace."""
    if fixture is None:
        return

    for directory in fixture.directories:
        (workspace / directory).mkdir(parents=True, exist_ok=True)

    for file_rel_path, content in fixture.files.items():
        dest = workspace / file_rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dest.write_bytes(content)
        else:
            dest.write_text(content, encoding="utf-8")


class IsolatedTempDirSandbox:
    """Directorio temporal para pruebas; no constituye una frontera de seguridad del sistema operativo.

    Usar Bubblewrap para ejecutar propuestas generadas por el modelo.
    """

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir

    def run(
        self,
        command: str,
        fixture: SandboxFixture | None = None,
        timeout: float = 2.0,
    ) -> SandboxExecutionResult:
        started_at = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=self.base_dir, prefix="it_sandbox_") as tmpdir:
            workspace = Path(tmpdir)
            _setup_fixture(workspace, fixture)
            before_scan = _scan_filesystem(workspace)

            # Entorno aislado: HOME y TMPDIR apuntan al workspace descartable
            env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "HOME": str(workspace),
                "TMPDIR": str(workspace),
                "LC_ALL": "C.UTF-8",
                "LANG": "C.UTF-8",
            }
            if fixture and fixture.env_vars:
                env.update(fixture.env_vars)

            timed_out = False
            exit_code = -1
            stdout_str = ""
            stderr_str = ""

            try:
                proc = subprocess.run(
                    ["/bin/sh", "-c", command],
                    cwd=str(workspace),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                exit_code = proc.returncode
                stdout_str = proc.stdout
                stderr_str = proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = -1
                stdout_str = exc.stdout or "" if isinstance(exc.stdout, str) else ""
                stderr_str = exc.stderr or f"Command timed out after {timeout:.1f}s" if isinstance(exc.stderr, str) else ""
            except Exception as exc:
                exit_code = -1
                stderr_str = f"Execution error: {exc}"

            duration_ms = (time.perf_counter() - started_at) * 1000.0
            after_scan = _scan_filesystem(workspace)
            created_files, created_dirs, modified_files, deleted_files = _compute_fs_diff(
                before_scan, after_scan
            )

            return SandboxExecutionResult(
                command=command,
                exit_code=exit_code,
                stdout=stdout_str,
                stderr=stderr_str,
                duration_ms=duration_ms,
                timed_out=timed_out,
                created_files=created_files,
                created_directories=created_dirs,
                modified_files=modified_files,
                deleted_files=deleted_files,
                backend="isolated_tempdir",
            )


class BubblewrapSandbox:
    """Sandbox estricto basado en Bubblewrap (bwrap) con namespaces de usuario no privilegiados."""

    def __init__(self, bwrap_bin: str = "bwrap", base_dir: Path | None = None):
        self.bwrap_bin = bwrap_bin
        self.base_dir = base_dir

    @classmethod
    def is_available(cls, bwrap_bin: str = "bwrap") -> bool:
        """Verifica si el binario bwrap existe Y si el kernel permite crear namespaces de usuario."""
        bwrap_path = shutil.which(bwrap_bin)
        if not bwrap_path:
            return False

        try:
            # Prueba mínima de namespace (tarda ~10ms)
            probe_args = [
                bwrap_path,
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/bin", "/bin",
                "--ro-bind", "/lib", "/lib",
            ]
            for opt_path in ("/lib64",):
                if Path(opt_path).exists():
                    probe_args.extend(["--ro-bind", opt_path, opt_path])
            probe_args.extend([
                "--proc", "/proc",
                "--dev", "/dev",
                "--tmpfs", "/tmp",
                "--chdir", "/tmp",
                "--unshare-net",
                "--unshare-all",
                "/usr/bin/true",
            ])
            probe = subprocess.run(
                probe_args,
                capture_output=True,
                timeout=1.0,
            )
            return probe.returncode == 0
        except Exception:
            return False

    def run(
        self,
        command: str,
        fixture: SandboxFixture | None = None,
        timeout: float = 2.0,
    ) -> SandboxExecutionResult:
        started_at = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=self.base_dir, prefix="bwrap_sandbox_") as tmpdir:
            workspace = Path(tmpdir)
            _setup_fixture(workspace, fixture)
            before_scan = _scan_filesystem(workspace)

            # Construir argumentos de bwrap
            bwrap_args = [
                self.bwrap_bin,
                "--die-with-parent",
                "--unshare-all",
                "--unshare-net",  # Sin acceso a red
                "--proc", "/proc",
                "--dev", "/dev",
                "--tmpfs", "/tmp",
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/bin", "/bin",
                "--ro-bind", "/lib", "/lib",
            ]

            # Enlaces adicionales si existen en el anfitrión
            for opt_path in ["/lib64", "/etc/alternatives"]:
                if Path(opt_path).exists():
                    bwrap_args.extend(["--ro-bind", opt_path, opt_path])

            # Montar workspace mutable en /workspace
            bwrap_args.extend([
                "--bind", str(workspace), "/workspace",
                "--chdir", "/workspace",
                "--setenv", "HOME", "/workspace",
                "--setenv", "TMPDIR", "/tmp",
                "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
                "--setenv", "LC_ALL", "C.UTF-8",
                "--setenv", "LANG", "C.UTF-8",
            ])

            if fixture and fixture.env_vars:
                for k, v in fixture.env_vars.items():
                    bwrap_args.extend(["--setenv", k, v])

            bwrap_args.extend(["/bin/sh", "-c", command])

            timed_out = False
            exit_code = -1
            stdout_str = ""
            stderr_str = ""

            try:
                proc = subprocess.run(
                    bwrap_args,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                exit_code = proc.returncode
                stdout_str = proc.stdout
                stderr_str = proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = -1
                stdout_str = exc.stdout or "" if isinstance(exc.stdout, str) else ""
                stderr_str = exc.stderr or f"Command timed out after {timeout:.1f}s" if isinstance(exc.stderr, str) else ""
            except Exception as exc:
                exit_code = -1
                stderr_str = f"Execution error: {exc}"

            duration_ms = (time.perf_counter() - started_at) * 1000.0
            after_scan = _scan_filesystem(workspace)
            created_files, created_dirs, modified_files, deleted_files = _compute_fs_diff(
                before_scan, after_scan
            )

            return SandboxExecutionResult(
                command=command,
                exit_code=exit_code,
                stdout=stdout_str,
                stderr=stderr_str,
                duration_ms=duration_ms,
                timed_out=timed_out,
                created_files=created_files,
                created_directories=created_dirs,
                modified_files=modified_files,
                deleted_files=deleted_files,
                backend="bubblewrap",
            )


class AutoSandbox:
    """Usa Bubblewrap por defecto y falla cerrado si el aislamiento no está disponible."""

    def __init__(self, force_backend: str | None = None, base_dir: Path | None = None):
        self.base_dir = base_dir
        if force_backend in (None, "bubblewrap"):
            if not BubblewrapSandbox.is_available():
                raise RuntimeError(
                    "Bubblewrap was requested but is unavailable or cannot "
                    "create the required namespaces."
                )
            self._runner: SandboxRunner = BubblewrapSandbox(base_dir=base_dir)
        elif force_backend == "isolated_tempdir":
            self._runner = IsolatedTempDirSandbox(base_dir=base_dir)
        else:
            raise ValueError(f"Unknown sandbox backend: {force_backend}")

    @property
    def backend_name(self) -> str:
        return "bubblewrap" if isinstance(self._runner, BubblewrapSandbox) else "isolated_tempdir"

    def run(
        self,
        command: str,
        fixture: SandboxFixture | None = None,
        timeout: float = 2.0,
    ) -> SandboxExecutionResult:
        return self._runner.run(command, fixture=fixture, timeout=timeout)
