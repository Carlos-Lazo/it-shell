#!/usr/bin/env python3
"""Check the corpus source ledger and optionally require redistribution clearance."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "dataset_builder/corpus"
DEFAULT_SOURCES = DEFAULT_CORPUS / "sources.csv"
REQUIRED_COLUMNS = {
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
}


def _unresolved_reasons(row: dict[str, str]) -> list[str]:
    reasons = []
    if not row["source_project"].strip():
        reasons.append("source project missing")
    if row["provenance_status"] != "verified":
        reasons.append("provenance not verified")
    if row["license_status"] != "verified":
        reasons.append("license not verified")
    if row["redistribution_status"] != "cleared":
        reasons.append("redistribution not cleared")
    if not row["source_url"].strip():
        reasons.append("source URL missing")
    if not row["upstream_version"].strip() or row["upstream_version"].lower() in {
        "unknown",
        "not-recorded",
        "not recorded",
    }:
        reasons.append("upstream version missing")
    if not row["license"].strip() or row["license"].lower() in {
        "unknown",
        "unverified",
    }:
        reasons.append("license expression missing")
    if row["attribution_required"] not in {"yes", "no"}:
        reasons.append("attribution requirement unresolved")
    if not row["evidence"].strip():
        reasons.append("audit evidence missing")
    return reasons


def audit_sources(sources_path: Path, corpus_dir: Path) -> dict:
    with sources_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{sources_path}: missing CSV header")
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"{sources_path}: missing columns: {', '.join(sorted(missing_columns))}"
            )
        rows = list(reader)

    categories: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{sources_path}: malformed row {row_number}")
        category = row["category"].strip()
        if not category:
            raise ValueError(f"{sources_path}: category must not be empty")
        if category in categories:
            raise ValueError(f"{sources_path}: duplicate category {category!r}")
        categories[category] = row

    corpus_categories = {path.stem for path in corpus_dir.glob("*.yaml")}
    if not corpus_categories:
        raise ValueError(f"No YAML files found in {corpus_dir}")
    missing_rows = corpus_categories - categories.keys()
    extra_rows = categories.keys() - corpus_categories
    if missing_rows or extra_rows:
        details = []
        if missing_rows:
            details.append(f"categories without source rows: {', '.join(sorted(missing_rows))}")
        if extra_rows:
            details.append(f"source rows without corpus files: {', '.join(sorted(extra_rows))}")
        raise ValueError("; ".join(details))

    blocked = {}
    for category, row in categories.items():
        reasons = _unresolved_reasons(row)
        if reasons:
            blocked[category] = reasons
    return {
        "categories": len(categories),
        "cleared_categories": len(categories) - len(blocked),
        "blocked_categories": blocked,
        "release_cleared": not blocked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit unsuccessfully unless every category is cleared for redistribution",
    )
    args = parser.parse_args()

    try:
        report = audit_sources(args.sources, args.corpus)
    except (OSError, ValueError) as error:
        print(f"Source audit invalid: {error}", file=sys.stderr)
        return 2

    status = "CLEARED" if report["release_cleared"] else "BLOCKED"
    print(
        f"Categories: {report['categories']} | "
        f"cleared: {report['cleared_categories']} | "
        f"data release: {status}"
    )
    if report["blocked_categories"]:
        for category, reasons in sorted(report["blocked_categories"].items()):
            print(f"- {category}: {', '.join(reasons)}")
    return 1 if args.strict and not report["release_cleared"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
