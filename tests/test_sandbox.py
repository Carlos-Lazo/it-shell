"""Pruebas unitarias para los runners del Sandbox (Bubblewrap e IsolatedTempDir)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from semantic_search_engine.sandbox.models import (
    SandboxExecutionResult,
    SandboxFixture,
)
from semantic_search_engine.sandbox.runner import (
    AutoSandbox,
    BubblewrapSandbox,
    IsolatedTempDirSandbox,
)


class TestIsolatedTempDirSandbox(unittest.TestCase):
    def setUp(self) -> None:
        self.sandbox = IsolatedTempDirSandbox()

    def test_basic_command_success(self) -> None:
        res = self.sandbox.run("echo 'hello sandbox'")
        self.assertTrue(res.success)
        self.assertEqual(res.exit_code, 0)
        self.assertIn("hello sandbox", res.stdout)
        self.assertFalse(res.timed_out)
        self.assertEqual(res.created_files, [])
        self.assertEqual(res.created_directories, [])

    def test_failing_command_exit_code(self) -> None:
        res = self.sandbox.run("ls /directorio_que_no_existe_12345")
        self.assertFalse(res.success)
        self.assertNotEqual(res.exit_code, 0)
        self.assertTrue(len(res.stderr) > 0)

    def test_directory_creation_detection(self) -> None:
        # Verifica creación de carpetas anidadas (mkdir -p)
        res = self.sandbox.run("mkdir -p a/b/c && touch a/b/c/nested.txt")
        self.assertTrue(res.success)
        self.assertIn("a", res.created_directories)
        self.assertIn("a/b", res.created_directories)
        self.assertIn("a/b/c", res.created_directories)
        self.assertEqual(res.created_files, ["a/b/c/nested.txt"])

    def test_fixture_setup_and_grep_filtering(self) -> None:
        # Prepara un archivo con líneas de prueba y busca con grep
        fixture = SandboxFixture(
            files={
                "data.log": "2026-11-20 INFO start\n2026-11-20 ERROR connection failed\n2026-11-20 INFO end\n",
                "patterns.txt": "ERROR\nFATAL\n",
            }
        )
        res = self.sandbox.run("grep -f patterns.txt data.log", fixture=fixture)
        self.assertTrue(res.success)
        self.assertIn("2026-11-20 ERROR connection failed", res.stdout)
        self.assertNotIn("INFO", res.stdout)

    def test_file_modification_detection(self) -> None:
        fixture = SandboxFixture(files={"config.ini": "port=8080\n"})
        res = self.sandbox.run("echo 'host=localhost' >> config.ini", fixture=fixture)
        self.assertTrue(res.success)
        self.assertIn("config.ini", res.modified_files)
        self.assertEqual(res.created_files, [])

    def test_file_deletion_detection(self) -> None:
        fixture = SandboxFixture(files={"obsolete.tmp": "delete me"})
        res = self.sandbox.run("rm obsolete.tmp", fixture=fixture)
        self.assertTrue(res.success)
        self.assertIn("obsolete.tmp", res.deleted_files)

    def test_timeout_expiration(self) -> None:
        res = self.sandbox.run("sleep 3", timeout=0.3)
        self.assertFalse(res.success)
        self.assertTrue(res.timed_out)


class TestAutoSandbox(unittest.TestCase):
    def test_auto_selection_and_execution(self) -> None:
        if not BubblewrapSandbox.is_available():
            self.skipTest("Bubblewrap namespaces are unavailable in this environment")
        sandbox = AutoSandbox()
        self.assertEqual(sandbox.backend_name, "bubblewrap")
        res = sandbox.run("echo 'auto backend works'")
        self.assertTrue(res.success)
        self.assertIn("auto backend works", res.stdout)

    def test_default_backend_fails_closed_without_bubblewrap(self) -> None:
        with patch.object(BubblewrapSandbox, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Bubblewrap"):
                AutoSandbox()

    def test_forced_tempdir_backend(self) -> None:
        sandbox = AutoSandbox(force_backend="isolated_tempdir")
        self.assertEqual(sandbox.backend_name, "isolated_tempdir")
        res = sandbox.run("mkdir test_dir")
        self.assertTrue(res.success)
        self.assertEqual(res.created_directories, ["test_dir"])

    def test_bubblewrap_backend_when_available(self) -> None:
        if not BubblewrapSandbox.is_available():
            self.skipTest("Bubblewrap namespaces are unavailable in this environment")
        sandbox = AutoSandbox(force_backend="bubblewrap")
        self.assertEqual(sandbox.backend_name, "bubblewrap")
        res = sandbox.run("mkdir -p a/b && touch a/b/check.txt")
        self.assertTrue(res.success)
        self.assertEqual(res.backend, "bubblewrap")
        self.assertEqual(res.created_files, ["a/b/check.txt"])

    def test_to_summary_dict(self) -> None:
        sandbox = AutoSandbox(force_backend="isolated_tempdir")
        res = sandbox.run("touch result.txt && echo 'ok'")
        summary = res.to_summary_dict()
        self.assertTrue(summary["success"])
        self.assertEqual(summary["created_files"], ["result.txt"])
        self.assertEqual(summary["stdout"], "ok")


if __name__ == "__main__":
    unittest.main()
