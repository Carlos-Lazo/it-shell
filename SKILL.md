---
name: it-shell-cli-safety-planner
description: Offline semantic CLI command retrieval, multi-step operation planning (1–3 steps), and deterministic pre-execution safety validation (56 destructive patterns) for Linux, Debian 12, Docker, and Git via MCP.
---

# it-shell: Deterministic CLI Grounding & Safety Guardrail

Use this skill whenever you need to find, compose, or audit shell commands for **Linux, Debian 12, Docker, Git, networking, or system administration** before running them in the terminal.

## Available MCP Tools

1. **`search_commands(query, top_k=5)`**
   Query the local FAISS semantic index (30,287 verified entries across 14 domains) to retrieve accurate command syntax and examples offline (~62–78 ms) without hallucinating flags.
   - Always use this before proposing unfamiliar system commands or flags.
   - Returns compact candidates with `command`, `alias`, `category`, `intent`, `example`, and `score`.

2. **`plan_operation(query, top_k=5)`**
   Decompose compound tasks (pipes `|`, redirects `>`, `>>`, chained `&&`) into 1–3 structured steps in English or Spanish.
   - Check `requires_input` for missing arguments (paths, filenames, container names) and ask the user before executing.

3. **`validate_command(command)`**
   Mandatory safety gate before executing any shell command. Audits against 56 destructive/risk patterns (e.g., `rm -rf`, `dd`, `mkfs`, overwrites in `/etc` or `/boot`, `chmod 777`, fork bombs).
   - Returns `{ "command", "executable", "issues": [{ "level", "code", "message", "recommendation" }] }`.
   - If `executable` is `false`, **do not execute** the command. Explain the detected `issues` and propose the safer alternative.

## Workflow

1. Call `search_commands` or `plan_operation` to ground the command syntax.
2. Fill in any missing parameters flagged by `requires_input`.
3. Run `validate_command` on the final candidate command.
4. Execute only when `executable` is `true`.

## Setup

Add the `it-shell` MCP server from `mcp_config.json` to your client (Claude Code, Cursor, or Codex). On first run, it automatically downloads the prebuilt FAISS snapshot to `~/.cache/it-shell/`.