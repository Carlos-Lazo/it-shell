# it-shell — Offline CLI Safety Guardrail & Semantic Planner (MCP)

**Stop AI agents from hallucinating flags or executing destructive shell commands.**

Modern coding agents (Claude Code, Cursor, Codex) already know how to *guess* a Linux, Docker, or Git command — and that is the exact problem. In production or local dev environments, one hallucinated flag or unsafe redirect (`>`, `rm -rf`, `dd`, `chmod 777`) can wipe data or break a system.

**it-shell** adds a fast, **100% offline, deterministic safety and grounding layer** to your agent via **Model Context Protocol (MCP)**.

---

## Why use `it-shell` instead of letting your LLM guess?

| Capability | Plain LLM | `it-shell` MCP Skill |
| :--- | :--- | :--- |
| **Syntax & Flags** | Probabilistic (can hallucinate flags) | Grounded in **30,287 verified entries** across 14 domains |
| **Safety Check** | Best-effort prompt instructions | Deterministic **56-pattern risk validator** (`executable=false`) |
| **Speed & Token Cost** | Burns tokens on retries & docs | **~62–78 ms** local FAISS lookup, compact JSON output |
| **Privacy** | Sends context to cloud | **100% local & offline** after first snapshot download |

---

## Included MCP Tools

1. **`search_commands(query, top_k=5)`**
   Queries a local FAISS + `all-mpnet-base-v2` semantic index over 30,287 verified CLI entries to return exact syntax, intent, examples, and relevance scores without burning context window tokens.
2. **`plan_operation(query, top_k=5)`**
   Breaks compound requests (pipes `|`, redirects `>`, `>>`, chained `&&`) into **1–3 structured steps** in **English or Spanish**, automatically extracting parameters and flagging missing inputs (`requires_input`).
3. **`validate_command(command)`**
   Mandatory pre-execution guardrail that audits any command against **56 destructive/high-risk patterns** (recursive deletes, `dd`, `mkfs`, `/etc` or `/boot` overwrites, `chmod 777`, fork bombs). Returns `{ command, executable, issues[] }` with exact `level`, `code`, `message`, and `recommendation`.

---

## Benchmarked Reliability

* **Corpus:** 30,287 structured records across 14 YAML domains (Debian 12, Linux, Docker, Git, Networking, Filesystem, Process Management, Security, Shell Programming, and more).
* **Retrieval Quality:** **71.25% Hit@5** · **0.5385 MRR** (evaluated on a 160-query benchmark).
* **Latency:** **62.5–77.7 ms** average local CPU retrieval.
* **Test Suite:** Backed by **110 unit/integration tests and 144 subtests**.

---

## Quick Setup (Zero Manual Indexing)

Add the following to your MCP client configuration (`.mcp.json`, Claude Code, or Cursor):

```json
{
  "mcpServers": {
    "it-shell": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Carlos-Lazo/it-shell",
        "it-shell-mcp"
      ],
      "env": {
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false"
      }
    }
  }
}
```

On first launch, `it-shell` automatically downloads and caches the prebuilt FAISS snapshot and corpus to `~/.cache/it-shell/`. Subsequent runs work completely offline. *(Optional: add `"HF_HUB_OFFLINE": "1"` after the first run to force strict offline mode.)*

---

## Recommended Agent Workflow

1. Ground the command with `search_commands` or `plan_operation`.
2. Ask the user for any missing parameters reported in `requires_input`.
3. Run `validate_command` on the final candidate.
4. Execute **only** when `executable` is `true`.

---

## Requirements

* Python 3.10+ and [`uv`](https://docs.astral.sh/uv/) (for `uvx`)
* Any MCP-compatible agent client (Claude Code, Cursor, Codex CLI)
* Disk space for the cached snapshot and embedding model (`~/.cache/it-shell/`)