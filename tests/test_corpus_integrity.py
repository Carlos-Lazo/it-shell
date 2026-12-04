from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from dataset_builder.corpus.audit_sources import audit_sources
from dataset_builder.corpus.validate_corpus import validate_corpus, verify_manifest


class TestCorpusIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.corpus_dir = self.root / "corpus"
        self.corpus_dir.mkdir()
        self.corpus_path = self.corpus_dir / "filesystem.yaml"
        self.payload = {
            "category": "filesystem",
            "documents": [
                {"id": 1, "command": "ls", "intent": "list files"},
                {"id": 2, "command": "pwd", "intent": "show current directory"},
            ],
        }
        self._write_corpus()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_corpus(self) -> None:
        self.corpus_path.write_text(
            yaml.safe_dump(self.payload, sort_keys=False), encoding="utf-8"
        )

    def test_validates_schema_and_exact_alias_order(self) -> None:
        aliases_path = self.root / "aliases.npy"
        np.save(aliases_path, np.array(["filesystem:1", "filesystem:2"]))

        manifest = validate_corpus(
            self.corpus_dir,
            expected_documents=2,
            expected_categories=1,
            aliases_path=aliases_path,
        )

        self.assertEqual(manifest["corpus"]["documents"], 2)
        self.assertTrue(manifest["validation"]["aliases_match_corpus_in_order"])
        self.assertEqual(manifest["corpus"]["files"][0]["id_min"], 1)

    def test_rejects_empty_command(self) -> None:
        self.payload["documents"][0]["command"] = " "
        self._write_corpus()

        with self.assertRaisesRegex(ValueError, "empty or invalid command"):
            validate_corpus(
                self.corpus_dir,
                expected_documents=None,
                expected_categories=None,
            )

    def test_rejects_alias_order_mismatch(self) -> None:
        aliases_path = self.root / "aliases.npy"
        np.save(aliases_path, np.array(["filesystem:2", "filesystem:1"]))

        with self.assertRaisesRegex(ValueError, "do not match corpus order"):
            validate_corpus(
                self.corpus_dir,
                expected_documents=2,
                expected_categories=1,
                aliases_path=aliases_path,
            )

    def test_manifest_check_rejects_stale_content(self) -> None:
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text('{"manifest_version": 1}', encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "manifest is stale"):
            verify_manifest(manifest_path, {"manifest_version": 2})

    def test_source_audit_reports_uncleared_categories(self) -> None:
        sources_path = self.root / "sources.csv"
        fieldnames = [
            "category",
            "source_project",
            "source_url",
            "upstream_version",
            "license",
            "attribution_required",
            "provenance_status",
            "license_status",
            "redistribution_status",
            "evidence",
            "limitations",
        ]
        with sources_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(
                {
                    "category": "filesystem",
                    "source_project": "Debian",
                    "source_url": "",
                    "upstream_version": "not-recorded",
                    "license": "unknown",
                    "attribution_required": "unknown",
                    "provenance_status": "partial",
                    "license_status": "unverified",
                    "redistribution_status": "not_cleared",
                    "evidence": "generator.py",
                    "limitations": "source details missing",
                }
            )

        report = audit_sources(sources_path, self.corpus_dir)

        self.assertFalse(report["release_cleared"])
        self.assertEqual(report["cleared_categories"], 0)
        self.assertIn("filesystem", report["blocked_categories"])


if __name__ == "__main__":
    unittest.main()
