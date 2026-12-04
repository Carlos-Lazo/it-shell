"""Download and run a user-local Ollama service for cluster jobs."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import tarfile
import tempfile
import time
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


STARTUP_TIMEOUT_SECONDS = 90
REQUEST_TIMEOUT_SECONDS = 600


def _http_error_summary(error: HTTPError) -> str:
    content_type = (
        error.headers.get("Content-Type", "desconocido")
        if error.headers is not None
        else "desconocido"
    )
    body = error.read(512).decode("utf-8", errors="replace")
    if "html" in content_type.lower() or "<html" in body.lower():
        detail = "el servidor devolvió HTML; se omitió el cuerpo de la página"
    else:
        excerpt = " ".join(body.split())[:240]
        detail = f"respuesta: {excerpt}" if excerpt else "sin cuerpo de respuesta"
    return (
        f"HTTP {error.code} ({content_type}) en {error.geturl()}: {detail}"
    )


def default_runtime_dir() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "it-shell" / "ollama"


def _linux_architecture(machine: str | None = None) -> str:
    architecture = (machine or platform.machine()).lower()
    if architecture in {"x86_64", "amd64"}:
        return "amd64"
    if architecture in {"aarch64", "arm64"}:
        return "arm64"
    raise RuntimeError(f"Arquitectura Linux no soportada para Ollama: {architecture}")


def _extract_archive(response, destination: Path) -> None:
    with tarfile.open(fileobj=response, mode="r|gz") as archive:
        for member in archive:
            relative_path = PurePosixPath(member.name)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Ruta insegura en el archivo Ollama: {member.name}")
            target = destination.joinpath(*relative_path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(
                    f"Tipo de archivo no soportado en el paquete Ollama: {member.name}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"No se pudo leer del paquete Ollama: {member.name}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            target.chmod(member.mode & 0o755)


def download_ollama(runtime_dir: Path, machine: str | None = None) -> Path:
    """Download the official Linux archive and extract it under the user cache."""
    architecture = _linux_architecture(machine)
    install_dir = runtime_dir / f"ollama-linux-{architecture}"
    binary = install_dir / "bin" / "ollama"
    if binary.is_file():
        return binary

    runtime_dir.mkdir(parents=True, exist_ok=True)
    download_url = (
        f"https://ollama.com/download/ollama-linux-{architecture}.tgz"
    )
    with tempfile.TemporaryDirectory(
        prefix=".ollama-install-",
        dir=runtime_dir,
    ) as temporary_directory:
        staging_root = Path(temporary_directory)
        staging_dir = staging_root / "unpacked"
        staging_dir.mkdir()
        try:
            with urlopen(
                Request(download_url, headers={"User-Agent": "it-shell"}),
                timeout=REQUEST_TIMEOUT_SECONDS,
            ) as response:
                _extract_archive(response, staging_dir)
        except HTTPError as error:
            raise RuntimeError(
                f"No se pudo descargar Ollama: {_http_error_summary(error)}"
            ) from error
        except (TimeoutError, URLError) as error:
            raise RuntimeError(
                f"No se pudo descargar Ollama desde {download_url}: {error}"
            ) from error

        staged_binary = staging_dir / "bin" / "ollama"
        if not staged_binary.is_file():
            raise RuntimeError(
                f"El paquete descargado no contiene bin/ollama: {download_url}"
            )
        staged_binary.chmod(staged_binary.stat().st_mode | 0o111)
        try:
            os.replace(staging_dir, install_dir)
        except OSError:
            if not binary.is_file():
                raise
    return binary


def _local_ollama_host(base_url: str) -> str:
    parsed = urlparse(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "--manage-ollama solo puede iniciar Ollama en una URL local "
            "(localhost/127.0.0.1/::1)"
        )
    port = parsed.port or 11434
    hostname = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"{hostname}:{port}"


def _server_is_available(base_url: str) -> bool:
    try:
        with urlopen(f"{base_url}/api/tags", timeout=1):
            return True
    except (TimeoutError, URLError):
        return False


def _wait_for_server(
    base_url: str,
    process: subprocess.Popen,
    log_path: Path,
    timeout: int,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"El proceso Ollama terminó al iniciar. Revisa el log: {log_path}"
            )
        if _server_is_available(base_url):
            return
        time.sleep(1)
    raise RuntimeError(
        f"Ollama no abrió su API en {base_url} después de {timeout}s. "
        f"Revisa el log: {log_path}"
    )


def _installed_models(base_url: str) -> set[str]:
    with urlopen(f"{base_url}/api/tags", timeout=30) as response:
        payload = json.load(response)
    models = payload.get("models")
    if not isinstance(models, list):
        raise ValueError("La API de Ollama devolvió una lista de modelos inválida")
    return {
        model_name
        for model in models
        if isinstance(model, dict)
        for model_name in (model.get("name"), model.get("model"))
        if isinstance(model_name, str)
    }


def _pull_model(base_url: str, model: str) -> None:
    request = Request(
        f"{base_url}/api/pull",
        data=json.dumps({"name": model, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_status = None
    last_progress = -10
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Ollama devolvió un evento de descarga inválido")
                if event.get("error"):
                    raise RuntimeError(f"Ollama no pudo descargar {model}: {event['error']}")
                status = event.get("status")
                total = event.get("total")
                completed = event.get("completed")
                progress = (
                    int(completed * 100 / total)
                    if isinstance(completed, int)
                    and isinstance(total, int)
                    and total > 0
                    else None
                )
                if status != last_status or (
                    progress is not None and progress >= last_progress + 10
                ):
                    suffix = f" {progress}%" if progress is not None else ""
                    print(f"[Ollama] {status or 'Descargando modelo'}{suffix}")
                    last_status = status
                    if progress is not None:
                        last_progress = progress
    except HTTPError as error:
        raise RuntimeError(
            f"No se pudo descargar {model}: {_http_error_summary(error)}"
        ) from error
    except (TimeoutError, URLError) as error:
        raise RuntimeError(f"Falló la descarga del modelo {model}: {error}") from error


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def managed_ollama(
    base_url: str,
    model: str,
    runtime_dir: Path,
    startup_timeout: int = STARTUP_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """Start Ollama locally when needed, pull the model, and stop our process."""
    ollama_host = _local_ollama_host(base_url)
    normalized_url = base_url.rstrip("/")
    runtime_dir = runtime_dir.expanduser()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    process = None

    try:
        if not _server_is_available(normalized_url):
            binary = shutil.which("ollama")
            binary_path = Path(binary) if binary else download_ollama(runtime_dir)
            models_dir = runtime_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            environment = os.environ.copy()
            environment["OLLAMA_HOST"] = ollama_host
            environment["OLLAMA_MODELS"] = str(models_dir)
            log_path = runtime_dir / "ollama-serve.log"
            print(f"[Ollama] Iniciando servicio local; log: {log_path}")
            with log_path.open("ab") as log_file:
                process = subprocess.Popen(
                    [str(binary_path), "serve"],
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
            _wait_for_server(
                normalized_url,
                process,
                log_path,
                startup_timeout,
            )

        if model not in _installed_models(normalized_url):
            print(f"[Ollama] El modelo {model} no está descargado; iniciando descarga.")
            _pull_model(normalized_url, model)
        yield
    finally:
        if process is not None:
            _stop_process(process)
