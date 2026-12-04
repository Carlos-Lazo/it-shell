# IT Shell corpus

This dataset contains 30,287 records in 14 YAML files. Records have a category,
an ID, a command, an intent/description, and sometimes an example. The IDs are
combined with category names to form aliases such as `filesystem:12`.

| Category | Records |
|---|---:|
| c programming | 209 |
| cryptography | 660 |
| docker | 2,714 |
| filesystem | 3,491 |
| git | 160 |
| hardwaremanagement | 1,909 |
| keyboard | 1,426 |
| misc | 3,411 |
| networking | 2,310 |
| processmanagement | 3,680 |
| security | 2,306 |
| shellprogramming | 2,839 |
| textprocessing | 3,231 |
| usergroup | 1,941 |

## How it was assembled

- Twelve categories were classified from a local Debian command/man-page CSV.
  The collector enumerates commands with `compgen -c`, runs `man <command>`,
  extracts descriptions and options, then the Go TF-IDF classifier assigns
  categories.
- The Docker category was generated from a CSV produced by the Docker CLI
  documentation crawler. Page URLs were retained as YAML examples.
- The Git category was generated from a local command-description CSV. Its
  upstream URLs, revision, and license metadata were not retained.

The exact Debian host, installed package versions, individual man-page paths,
and crawl revisions were not recorded. The ignored source CSVs are absent from
Git history. The Docker documentation repository's current root license says
Apache-2.0, but that does not verify the revision scraped into this corpus. The
source ledger in `sources.csv` records these gaps rather than inferring a
license from the collector or the upstream project's general license.

## Rights and distribution status

**The corpus is not cleared for public redistribution.** The current ledger
records partial provenance and unverified licenses for all 14 categories. In
particular, Debian's general free-software policy does not identify the license
of each man page; a Docker page URL alone does not establish the terms for the
scraped text; and the Git CSV has no per-record source metadata.

The root `LICENSE` applies to original software code only. It does not grant
rights to this corpus or derived indexes. Do not publish a public corpus package
or release containing the data until `sources.csv` is supported by evidence,
attributions and license texts are included, and the strict audit passes.
Some corpus and index files are already tracked in the repository; this notice
does not undo their existing availability.

The project's academic or educational purpose is not a license or permission
to redistribute third-party material. See
[the corpus license status](DATASET-LICENSE.md).

## Reproducibility and integrity

See [REPRODUCING.md](REPRODUCING.md) for regeneration steps. The sources CSV
used by the original collection process is not included in the repository.

Validate the YAML, the FAISS aliases/index, and regenerate the deterministic
manifest from the repository root:

```bash
uv run python -m dataset_builder.corpus.validate_corpus
uv run python -m dataset_builder.corpus.validate_corpus --check
```

Check source coverage and redistribution status:

```bash
uv run python -m dataset_builder.corpus.audit_sources
uv run python -m dataset_builder.corpus.audit_sources --strict
```

The strict command is expected to fail until every category has verified
provenance, a documented license and attribution requirement, and explicit
redistribution clearance. `manifest.json` records per-file counts and SHA-256
hashes, including the source-ledger checksum; it is an integrity manifest, not a
signature or a license grant.
