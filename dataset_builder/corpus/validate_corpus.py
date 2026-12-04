#!/usr/bin/env python3
"""Validate corpus structure and record a deterministic checksum manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "dataset_builder/corpus"
DEFAULT_ALIASES = (
    ROOT / "dataset_builder/indexer/artifacts/all-mpnet-base-v2/aliases.npy"
)
DEFAULT_INDEX = (
    ROOT / "dataset_builder/indexer/artifacts/all-mpnet-base-v2/index.faiss"
)
DEFAULT_SOURCES = DEFAULT_CORPUS / "sources.csv"
DEFAULT_MANIFEST = DEFAULT_CORPUS / "manifest.json"
EXPECTED_DOCUMENTS = 30_287
EXPECTED_CATEGORIES = 14
EXPECTED_DIMENSIONS = 768


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def validate_corpus(
    corpus_dir: Path,
    *,
    expected_documents: int | None = EXPECTED_DOCUMENTS,
    expected_categories: int | None = EXPECTED_CATEGORIES,
    aliases_path: Path | None = None,
    index_path: Path | None = None,
    sources_path: Path | None = None,
) -> dict:
    paths = sorted(corpus_dir.glob("*.yaml"))
    if not paths:
        raise ValueError(f"No YAML files found in {corpus_dir}")
    if expected_categories is not None and len(paths) != expected_categories:
        raise ValueError(
            f"Expected {expected_categories} category files; found {len(paths)}"
        )

    aliases: list[str] = []
    categories: set[str] = set()
    file_records = []
    document_count = 0

    for path in paths:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            raise ValueError(f"{path}: invalid YAML: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: YAML root must be a mapping")

        category = payload.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{path}: category must be a non-empty string")
        category = category.strip()
        if path.stem != category:
            raise ValueError(
                f"{path}: file name does not match category {category!r}"
            )
        if category in categories:
            raise ValueError(f"{path}: duplicate category {category!r}")
        categories.add(category)

        rows = payload.get("documents")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path}: documents must be a non-empty list")
        category_ids: set[int] = set()
        ids = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{path}: every document must be a mapping")
            source_id = row.get("id")
            if (
                isinstance(source_id, bool)
                or not isinstance(source_id, int)
                or source_id < 1
            ):
                raise ValueError(f"{path}: document id must be a positive integer")
            if source_id in category_ids:
                raise ValueError(f"{path}: duplicate id {source_id} in {category!r}")
            category_ids.add(source_id)

            for field in ("command", "intent"):
                value = row.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"{path}: document {source_id} has an empty or invalid {field}"
                    )
            example = row.get("example")
            if example is not None and not isinstance(example, str):
                raise ValueError(
                    f"{path}: document {source_id} has an invalid example"
                )

            alias = f"{category}:{source_id}"
            aliases.append(alias)
            ids.append(source_id)

        document_count += len(rows)
        file_records.append(
            {
                "file": _display_path(path),
                "category": category,
                "documents": len(rows),
                "id_min": min(ids),
                "id_max": max(ids),
                "sha256": _sha256(path),
            }
        )

    if expected_documents is not None and document_count != expected_documents:
        raise ValueError(
            f"Expected {expected_documents} documents; found {document_count}"
        )

    validation = {
        "aliases_match_corpus_in_order": None,
        "index_shape_matches_corpus": None,
    }
    artifacts = {}
    source_ledger = None

    if aliases_path is not None:
        import numpy as np

        indexed_aliases = np.load(aliases_path, allow_pickle=False)
        if indexed_aliases.ndim != 1:
            raise ValueError(f"{aliases_path}: aliases must be a one-dimensional array")
        indexed_aliases = indexed_aliases.astype(str).tolist()
        if indexed_aliases != aliases:
            raise ValueError(f"{aliases_path}: aliases do not match corpus order")
        validation["aliases_match_corpus_in_order"] = True
        artifacts[_display_path(aliases_path)] = _sha256(aliases_path)

    if index_path is not None:
        import faiss

        index = faiss.read_index(str(index_path))
        if index.ntotal != document_count:
            raise ValueError(
                f"{index_path}: expected {document_count} vectors; found {index.ntotal}"
            )
        if index.d != EXPECTED_DIMENSIONS:
            raise ValueError(
                f"{index_path}: expected {EXPECTED_DIMENSIONS} dimensions; found {index.d}"
            )
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError(f"{index_path}: expected inner-product index")
        validation["index_shape_matches_corpus"] = True
        artifacts[_display_path(index_path)] = _sha256(index_path)
    if sources_path is not None:
        source_ledger = {
            "file": _display_path(sources_path),
            "sha256": _sha256(sources_path),
        }

    return {
        "manifest_version": 1,
        "corpus": {
            "directory": _display_path(corpus_dir),
            "categories": len(categories),
            "documents": document_count,
            "files": file_records,
        },
        "validation": validation,
        "artifacts": artifacts,
        "source_ledger": source_ledger,
    }


def verify_manifest(manifest_path: Path, expected_manifest: dict) -> None:
    recorded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if recorded_manifest != expected_manifest:
        raise ValueError(
            f"{manifest_path}: manifest is stale; regenerate it and review the diff"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--aliases", type=Path, default=DEFAULT_ALIASES)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the existing manifest differs from the validated corpus",
    )
    parser.add_argument(
        "--skip-index-artifacts",
        action="store_true",
        help="validate YAML only, without checking aliases.npy and index.faiss",
    )
    args = parser.parse_args()

    try:
        manifest = validate_corpus(
            args.corpus.resolve(),
            aliases_path=None if args.skip_index_artifacts else args.aliases.resolve(),
            index_path=None if args.skip_index_artifacts else args.index.resolve(),
            sources_path=args.sources.resolve(),
        )
        if args.check:
            verify_manifest(args.manifest, manifest)
        else:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError) as error:
        print(f"Corpus validation failed: {error}", file=sys.stderr)
        return 1

    operation = "checked" if args.check else "written"
    print(
        f"Corpus valid: {manifest['corpus']['categories']} categories, "
        f"{manifest['corpus']['documents']} documents; "
        f"manifest {operation}: {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
