import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from urllib.error import HTTPError, URLError
from unittest.mock import MagicMock, patch

from evaluation.ollama.ollama_runtime import (
    _extract_archive,
    _linux_architecture,
    download_ollama,
    managed_ollama,
)


def _archive_with_file(path: str, content: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo(path)
        info.size = len(content)
        info.mode = 0o644
        archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


class OllamaRuntimeTests(unittest.TestCase):
    def test_linux_architecture_mapping(self):
        self.assertEqual(_linux_architecture("x86_64"), "amd64")
        self.assertEqual(_linux_architecture("aarch64"), "arm64")
        with self.assertRaisesRegex(RuntimeError, "no soportada"):
            _linux_architecture("mips")

    def test_download_extracts_official_archive_to_user_cache(self):
        archive = _archive_with_file("bin/ollama", b"ollama-binary")
        with tempfile.TemporaryDirectory() as temporary_directory:
            runtime_dir = Path(temporary_directory)
            with patch(
                "evaluation.ollama.ollama_runtime.urlopen",
                return_value=io.BytesIO(archive),
            ) as mocked_urlopen:
                binary = download_ollama(runtime_dir, machine="x86_64")

            self.assertEqual(binary.read_bytes(), b"ollama-binary")
            self.assertTrue(os.access(binary, os.X_OK))
            request = mocked_urlopen.call_args.args[0]
            self.assertEqual(
                request.full_url,
                "https://ollama.com/download/ollama-linux-amd64.tgz",
            )

    def test_html_http_errors_are_reported_without_dumping_the_page(self):
        body = b"<html><body>" + b"proxy failure " * 1000 + b"</body></html>"
        error = HTTPError(
            "https://ollama.com/download/ollama-linux-amd64.tgz",
            403,
            "Forbidden",
            {"Content-Type": "text/html"},
            io.BytesIO(body),
        )
        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch(
                "evaluation.ollama.ollama_runtime.urlopen",
                side_effect=error,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "HTTP 403") as caught:
                download_ollama(Path(temporary_directory), machine="x86_64")

        message = str(caught.exception)
        self.assertIn("text/html", message)
        self.assertIn("se omitió el cuerpo", message)
        self.assertNotIn("<html>", message)
        self.assertLess(len(message), 300)

    def test_archive_rejects_paths_outside_extraction_directory(self):
        archive = _archive_with_file("../outside", b"unsafe")
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "Ruta insegura"):
                _extract_archive(io.BytesIO(archive), Path(temporary_directory))

    def test_managed_service_starts_pulls_model_and_stops_its_process(self):
        def tags_response():
            return io.BytesIO(b'{"models":[]}')

        pull_response = io.BytesIO(b'{"status":"success"}\n')
        responses = [
            URLError(ConnectionRefusedError("refused")),
            tags_response(),
            tags_response(),
            pull_response,
        ]

        def fake_urlopen(request, timeout=30):
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        process = MagicMock()
        process.poll.return_value = None
        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch("evaluation.ollama.ollama_runtime.urlopen", side_effect=fake_urlopen),
            patch("evaluation.ollama.ollama_runtime.shutil.which", return_value=None),
            patch(
                "evaluation.ollama.ollama_runtime.download_ollama",
                return_value=Path(temporary_directory) / "ollama",
            ),
            patch(
                "evaluation.ollama.ollama_runtime.subprocess.Popen",
                return_value=process,
            ) as mocked_popen,
            patch("evaluation.ollama.ollama_runtime.time.sleep"),
        ):
            with managed_ollama(
                "http://localhost:11434",
                "qwen2.5:3b",
                Path(temporary_directory),
                startup_timeout=2,
            ):
                pass

        process.terminate.assert_called_once()
        command = mocked_popen.call_args.args[0]
        self.assertEqual(command[-1], "serve")
        environment = mocked_popen.call_args.kwargs["env"]
        self.assertEqual(environment["OLLAMA_HOST"], "localhost:11434")
        self.assertEqual(
            environment["OLLAMA_MODELS"],
            str(Path(temporary_directory) / "models"),
        )

    def test_managed_service_rejects_remote_urls(self):
        with self.assertRaisesRegex(ValueError, "URL local"):
            with managed_ollama(
                "http://ollama.cluster:11434",
                "qwen2.5:3b",
                Path("/tmp/ollama-runtime-test"),
            ):
                pass

    def test_existing_service_and_model_are_reused(self):
        tags = json.dumps({"models": [{"name": "qwen2.5:3b"}]}).encode()
        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch(
                "evaluation.ollama.ollama_runtime.urlopen",
                side_effect=[io.BytesIO(tags), io.BytesIO(tags)],
            ),
            patch("evaluation.ollama.ollama_runtime.subprocess.Popen") as mocked_popen,
        ):
            with managed_ollama(
                "http://127.0.0.1:11434",
                "qwen2.5:3b",
                Path(temporary_directory),
            ):
                pass

        mocked_popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
