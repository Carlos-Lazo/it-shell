"""Single-turn, structured command selection with a local Ollama model."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.request import Request, urlopen

from semantic_search_engine.agent.models import ReactAgentResult
from semantic_search_engine.sandbox.runner import SandboxRunner

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 5
CANDIDATE_COUNT = 5
SYSTEM_PROMPT = """You select the best CLI command for a user request from a closed list.
Do not invent tools, commands, aliases, arguments, or candidates. Select exactly one
candidate alias, or null if none is suitable. Return only a JSON object with exactly
these keys: "selected_alias" (string alias from the candidates or null) and
"explanation" (short string). The application validates the alias and obtains the
canonical command from its corpus; do not generate a command."""


class ReactCommandAgent:
    """Uses code-owned retrieval and validates one structured Ollama selection."""

    def __init__(
        self,
        retriever: Any,
        command_resolver: Any,
        sandbox: SandboxRunner | None = None,
        model_id: str = "qwen2.5:1.5b",
        api_base: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        timeout: float = 30.0,
        num_thread: int | None = None,
    ):
        self.retriever = retriever
        self.command_resolver = command_resolver
        self.sandbox = sandbox
        self.model_id = model_id
        self.api_base = api_base.removesuffix("/v1").rstrip("/")
        self.timeout = timeout
        self.num_thread = num_thread

    def _request_selection(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> str:
        user_content = json.dumps(
            {"query": query, "candidates": candidates},
            ensure_ascii=False,
        )
        options: dict[str, Any] = {"temperature": 0, "num_predict": 128}
        if self.num_thread is not None:
            options["num_thread"] = self.num_thread
        request = Request(
            f"{self.api_base}/api/chat",
            data=json.dumps(
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    "format": "json",
                    "stream": False,
                    "options": options,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.load(response)
        content = payload.get("message", {}).get("content")
        if not isinstance(content, str):
            raise ValueError("Ollama response did not contain message.content text")
        return content

    def run(self, query: str) -> ReactAgentResult:
        try:
            hits = self.retriever.retrieve(query, top_k=CANDIDATE_COUNT)
        except Exception as exc:
            logger.warning("Candidate retrieval failed: %s", exc)
            return self._fallback([], "retrieval_failed", str(exc))

        candidates: list[dict[str, Any]] = []
        documents: dict[str, Any] = {}
        try:
            for alias, score in hits:
                alias = str(alias)
                doc = self.command_resolver.resolve(alias)
                documents[alias] = doc
                candidates.append(
                    {
                        "alias": alias,
                        "command": getattr(doc, "command", alias),
                        "intent": getattr(doc, "intent", ""),
                        "score": round(float(score), 4),
                    }
                )
        except Exception as exc:
            logger.warning("Candidate resolution failed: %s", exc)
            return self._fallback(candidates, "candidate_resolution_failed", str(exc))

        if not candidates:
            return self._fallback([], "no_candidates", None)

        try:
            content = self._request_selection(query, candidates)
        except Exception as exc:
            logger.warning("Ollama selection request failed: %s", exc)
            return self._fallback(
                candidates,
                "ollama_request_failed",
                str(exc),
                model_call=True,
            )

        try:
            selection = json.loads(content)
        except json.JSONDecodeError as exc:
            return self._fallback(candidates, "invalid_json", str(exc), model_call=True)

        if (
            not isinstance(selection, dict)
            or set(selection) != {"selected_alias", "explanation"}
            or not (
                selection["selected_alias"] is None
                or isinstance(selection["selected_alias"], str)
            )
            or not isinstance(selection["explanation"], str)
            or not selection["explanation"].strip()
        ):
            return self._fallback(
                candidates,
                "invalid_response_schema",
                "Expected only selected_alias (string or null) and explanation (string)",
                model_call=True,
                response_valid=False,
            )

        selected_alias = selection["selected_alias"]
        if selected_alias is None:
            return self._fallback(
                candidates,
                "model_abstained",
                "The model returned no selected candidate",
                model_call=True,
                response_valid=True,
            )
        if selected_alias not in documents:
            return self._fallback(
                candidates,
                "alias_not_in_candidates",
                f"Selected alias was not among the retrieved candidates: {selected_alias}",
                model_call=True,
                response_valid=True,
            )

        doc = documents[selected_alias]
        command = str(getattr(doc, "command", selected_alias))
        return ReactAgentResult(
            proposed_command=command,
            selected_alias=selected_alias,
            explanation=selection["explanation"].strip(),
            steps_taken=0,
            fallback_used=False,
            structured_response_valid=True,
            model_selection_valid=True,
            model_call_count=1,
            candidate_aliases=list(documents),
        )

    def _fallback(
        self,
        candidates: list[dict[str, Any]],
        reason: str,
        error: str | None,
        *,
        model_call: bool = False,
        response_valid: bool = False,
        selection_valid: bool = False,
    ) -> ReactAgentResult:
        if candidates:
            alias = candidates[0]["alias"]
            command = str(candidates[0]["command"])
            intent = str(candidates[0]["intent"])
            explanation = f"Selección por fallback determinista: {intent}"
        else:
            alias = None
            command = ""
            explanation = "No fue posible seleccionar un comando."
        return ReactAgentResult(
            proposed_command=command,
            selected_alias=alias,
            explanation=explanation,
            steps_taken=0,
            fallback_used=True,
            error=error,
            structured_response_valid=response_valid,
            model_selection_valid=selection_valid,
            fallback_reason=reason,
            model_call_count=int(model_call),
            candidate_aliases=[candidate["alias"] for candidate in candidates],
        )
