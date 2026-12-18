---
name: it-shell-cli-safety
description: Deterministic offline CLI command lookup, multi-step operation planning, and pre-execution safety auditing via MCP. Use when you need verified Linux/Debian, Git, or Docker command candidates, safe pipeline planning with missing-argument detection, or a hard safety gate against destructive shell commands before proposing or executing them.
---

# it-shell — CLI Safety Gate & Operation Planner (MCP)

`it-shell` is a local, offline Model Context Protocol (MCP) server that grounds CLI assistance in an indexed corpus of 30,287 entries across 14 domains (Debian 12, Linux, Git, Docker) and audits commands deterministically against 56 known destructive risk patterns[cite: 1, 2]. It never executes shell commands on your machine.

## Included Domains

`filesystem`, `docker`, `git`, `networking`, `processmanagement`, `security`, `cryptography`, `shellprogramming`, `textprocessing`, `usergroup`, `hardwaremanagement`, `keyboard`, `c programming`, `misc`.

## First-Time Setup & Warm-Up

On first run, `it-shell-mcp` automatically downloads:
- The frozen FAISS index + YAML corpus snapshot (`data-v2.0.0`, ~92 MB extracted) into `IT_SHELL_DATA_DIR` (defaults to `~/.cache/it-shell/`).
- The `sentence-transformers/all-mpnet-base-v2` embedding model (~420 MB) into the Hugging Face cache.

To prevent MCP client startup or first-call timeouts, run this one-time warm-up in a terminal before connecting your agent:

```bash
uvx --from git+https://github.com/Carlos-Lazo/it-shell@ddf8813674be7a1264519e45ba751881b5716a06 it-shell-mcp
```

Note: this commit stays silent once the snapshot is ready (no banner is printed when waiting on `stdio`). Exit with `Ctrl+C` once it stops printing snapshot download/extraction messages, and run one `search_commands` call from your MCP client **before** enabling `HF_HUB_OFFLINE=1` so `all-mpnet-base-v2` is also cached locally (because it lazy-loads on the first semantic call).


## MCP Client Configuration

Add this entry to your MCP client config (Claude Code, Cursor, Codex, or any stdio MCP host):

```json
{
  "mcpServers": {
    "it-shell": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Carlos-Lazo/it-shell@ddf8813674be7a1264519e45ba751881b5716a06",
        "it-shell-mcp"
      ],
      "env": {
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

Optional environment variable:
- `IT_SHELL_DATA_DIR`: custom directory to store the extracted snapshot (defaults to `~/.cache/it-shell/`).

## Available MCP Tools

1. **`validate_command(command: str)`**
   Checks a command string against 56 deterministic risk patterns (recursive root deletion, `dd`, `mkfs`, destructive overwrites on `/etc` or `/boot`, `chmod 777`, fork bombs, etc.). Fast (no model load required). Never executes the command.
   - Treat `executable: false` and `level: "critical"` as a **hard stop**: do not execute the command and do not present it as runnable.

2. **`search_commands(query: str, top_k: int = 10)`**
   Retrieves candidate CLI commands from the local FAISS index using `all-mpnet-base-v2`. Returns command names, categories, intents, documentation/examples, and similarity scores.

3. **`plan_operation(query: str, top_k: int = 10)`**
   Builds a non-executable operation plan with step breakdown, selected command candidates, alternatives, `requires_input` fields, warnings, and `executable` status.

## Agent Operating Guidelines

- **Write `query` in concise English:** Even if the user asks in another language, formulate `search_commands` and `plan_operation` queries in short, direct English terms focused on the target tool/action (e.g., `"list stopped docker containers"` or `"find files larger than 100MB"`). Avoid combining unrelated domains in a single query.
- **Always validate before running or proposing risky commands:** Pass every generated or adapted shell command through `validate_command` before executing it or handing it to the user as ready-to-run.
- **Never fabricate missing parameters:** If `plan_operation` returns `requires_input` (e.g., `destination`, `filename`) or `executable: false` with a `missing_input` warning, ask the user for those exact values instead of guessing paths or flags.
- **Verify candidate relevance:** Semantic scores below ~0.55 may indicate cross-domain collisions (for example, `"log files"` pulling Docker log flags instead of `find`). Inspect the returned `category` and `intent` fields before adopting a candidate, and retry with a narrower query if needed.
- **Translate diagnostics when needed:** Some structured warning/explanation messages returned by `plan_operation` and `validate_command` are currently in Spanish. Present them clearly in the user's language.
- **Expect lazy cold-start latency:** `it-shell-mcp` loads PyTorch and `all-mpnet-base-v2` on the first `search_commands` or `plan_operation` call per session (~25–40 s on CPU). Subsequent calls in the same session are fast (~1–2 s). `validate_command` responds immediately.
- **No external LLM required:** Runs strictly with the deterministic FAISS + rules pipeline by default (no Ollama service needed)[cite: 1].

## Security & Scope

- `it-shell-mcp` is read-only and never invokes subprocesses or executes returned commands.
- Recommended client timeout for the first semantic tool call in a session: at least 60 seconds.