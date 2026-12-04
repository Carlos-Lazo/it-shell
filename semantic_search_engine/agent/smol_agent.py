"""Single-turn, structured command selection with Ollama or Gemini."""

from __future__ import annotations

import json
import logging
from typing import Any

from semantic_search_engine.agent.models import AgentStepLog, ReactAgentResult
from semantic_search_engine.agent.providers import (
    ModelResponse,
    StructuredModelProvider,
    create_model_provider,
)
from semantic_search_engine.sandbox.runner import SandboxRunner

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 8
CANDIDATE_COUNT = 5
SYSTEM_PROMPT = """You are a Linux CLI expert. Your only job is to pick the best command for the user's request from a numbered list of candidates retrieved from Debian man pages.

Rules:
- Read the user query carefully and compare it against each candidate's intent and example.
- The list is sorted by semantic similarity: candidate 1 is the closest match, but it may not be correct.
- Select the candidate whose intent and example best match what the user is asking to DO (not just keywords).
- Return ONLY a JSON object with:
    "selected_index": the 1-based integer index of the best candidate, or null if none fits.
    "explanation": one sentence in the user's language explaining why this candidate was chosen.
- Do NOT invent commands, arguments or new candidates. Do NOT return any other keys."""


class ReactCommandAgent:
    """Uses code-owned retrieval and validates one structured model selection."""

    def __init__(
        self,
        retriever: Any,
        command_resolver: Any,
        sandbox: SandboxRunner | None = None,
        model_id: str = "qwen2.5:1.5b",
        api_base: str | None = "http://localhost:11434/v1",
        api_key: str | None = None,
        timeout: float = 30.0,
        num_thread: int | None = None,
        candidate_count: int = CANDIDATE_COUNT,
        provider: str = "ollama",
        gemini_api_key: str | None = None,
        provider_client: StructuredModelProvider | None = None,
    ):
        self.retriever = retriever
        self.command_resolver = command_resolver
        self.sandbox = sandbox
        self.model_id = model_id
        self.api_base = api_base
        self.timeout = timeout
        self.num_thread = num_thread
        self.candidate_count = candidate_count
        self.model_provider = provider_client or create_model_provider(
            provider,
            model_id=model_id,
            api_base=api_base,
            api_key=api_key if api_key is not None else gemini_api_key,
            timeout=timeout,
            num_thread=num_thread,
        )
        self.provider = self.model_provider.provider_name
        self.model_id = getattr(self.model_provider, "model_id", model_id)
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.raw_model_response: str | None = None

    def _request_selection(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> ModelResponse:
        user_content = json.dumps(
            {"query": query, "candidates": candidates},
            ensure_ascii=False,
        )
        selection_schema = {
            "type": "object",
            "properties": {
                "selected_index": {"type": ["integer", "null"]},
                "explanation": {"type": "string"},
            },
            "required": ["selected_index", "explanation"],
            "additionalProperties": False,
        }
        self.input_tokens = None
        self.output_tokens = None
        response = self.model_provider.generate_json(
            system_prompt=SYSTEM_PROMPT,
            user_content=user_content,
            response_schema=selection_schema,
        )
        self.input_tokens = response.input_tokens
        self.output_tokens = response.output_tokens
        self.raw_model_response = response.text
        return response

    def run(self, query: str) -> ReactAgentResult:
        self.input_tokens = None
        self.output_tokens = None
        self.raw_model_response = None
        step_logs: list[AgentStepLog] = []
        try:
            hits = self.retriever.retrieve(query, top_k=self.candidate_count)
        except Exception as exc:
            logger.warning("Candidate retrieval failed: %s", exc)
            return self._fallback([], "retrieval_failed", str(exc), step_logs=step_logs)

        candidates: list[dict[str, Any]] = []
        documents: dict[str, Any] = {}
        try:
            for idx, (alias, score) in enumerate(hits, start=1):
                alias = str(alias)
                doc = self.command_resolver.resolve(alias)
                documents[alias] = doc
                candidate = {
                    "index": idx,
                    "alias": alias,
                    "command": getattr(doc, "command", alias),
                    "intent": getattr(doc, "intent", ""),
                    "score": round(float(score), 4),
                }
                # Truncate example to ≤80 chars for token budget
                example = str(getattr(doc, "example", "") or "").strip()
                if example:
                    candidate["example"] = example[:80]
                # Add optional usage note (short flag description) if present
                usage = str(getattr(doc, "usage_note", "") or "").strip()
                if usage:
                    candidate["usage_note"] = usage[:60]
                candidates.append(candidate)
        except Exception as exc:
            logger.warning("Candidate resolution failed: %s", exc)
            return self._fallback(
                candidates,
                "candidate_resolution_failed",
                str(exc),
                step_logs=step_logs,
            )

        step_logs.append(
            AgentStepLog(
                step_number=1,
                thought=None,
                tool_name="retrieve_candidates",
                tool_input={"query": query, "top_k": self.candidate_count},
                observation=json.dumps(candidates, ensure_ascii=False),
            )
        )
        if not candidates:
            return self._fallback([], "no_candidates", None, step_logs=step_logs)

        try:
            response = self._request_selection(query, candidates)
        except Exception as exc:
            logger.warning("%s selection request failed: %s", self.provider, exc)
            return self._fallback(
                candidates,
                f"{self.provider}_request_failed",
                str(exc),
                model_call=True,
                provider_request_count=getattr(exc, "attempt_count", 1),
                step_logs=step_logs,
            )

        content = response.text
        used_model_id = response.model_id or self.model_id
        step_logs.append(
            AgentStepLog(
                step_number=2,
                thought=None,
                tool_name=f"model:{self.provider}",
                tool_input={
                    "model_id": used_model_id,
                    "candidate_count": len(candidates),
                },
                observation=content,
            )
        )
        try:
            selection = json.loads(content)
        except json.JSONDecodeError as exc:
            return self._fallback(
                candidates,
                "invalid_json",
                str(exc),
                model_call=True,
                model_id=used_model_id,
                provider_request_count=response.provider_request_count,
                step_logs=step_logs,
            )

        selected_index = (
            selection.get("selected_index") if isinstance(selection, dict) else None
        )
        if selected_index == self.model_provider.abstention_value:
            selected_index = None
        valid_index_type = selected_index is None or (
            isinstance(selected_index, int) and not isinstance(selected_index, bool)
        )
        if (
            not isinstance(selection, dict)
            or set(selection) != {"selected_index", "explanation"}
            or not valid_index_type
            or not isinstance(selection["explanation"], str)
            or not selection["explanation"].strip()
        ):
            return self._fallback(
                candidates,
                "invalid_response_schema",
                "Expected only selected_index (integer or null) and explanation (string)",
                model_call=True,
                response_valid=False,
                model_id=used_model_id,
                provider_request_count=response.provider_request_count,
                step_logs=step_logs,
            )

        if selected_index is None:
            return self._fallback(
                candidates,
                "model_abstained",
                "The model returned no selected candidate",
                model_call=True,
                response_valid=True,
                model_id=used_model_id,
                provider_request_count=response.provider_request_count,
                step_logs=step_logs,
            )
        if selected_index < 1 or selected_index > len(candidates):
            return self._fallback(
                candidates,
                "index_not_in_candidates",
                f"Selected index out of range [1..{len(candidates)}]: {selected_index}",
                model_call=True,
                response_valid=True,
                model_id=used_model_id,
                provider_request_count=response.provider_request_count,
                step_logs=step_logs,
            )

        step_logs.append(
            AgentStepLog(
                step_number=3,
                thought=None,
                tool_name="validate_selection",
                tool_input={"selected_index": selected_index},
                observation="selected candidate index is valid",
            )
        )
        selected_alias = candidates[selected_index - 1]["alias"]
        doc = documents[selected_alias]
        command = str(getattr(doc, "command", selected_alias))
        return ReactAgentResult(
            proposed_command=command,
            selected_alias=selected_alias,
            explanation=selection["explanation"].strip(),
            steps_taken=len(step_logs),
            fallback_used=False,
            structured_response_valid=True,
            model_selection_valid=True,
            model_call_count=1,
            candidate_aliases=list(documents),
            candidate_details=candidates,
            model_provider=self.provider,
            model_id=used_model_id,
            provider_request_count=response.provider_request_count,
            raw_model_response=content,
            step_logs=step_logs,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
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
        model_id: str | None = None,
        provider_request_count: int = 0,
        step_logs: list[AgentStepLog] | None = None,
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
            steps_taken=len(step_logs or []),
            fallback_used=True,
            error=error,
            step_logs=step_logs or [],
            structured_response_valid=response_valid,
            model_selection_valid=selection_valid,
            fallback_reason=reason,
            model_call_count=int(model_call),
            candidate_aliases=[candidate["alias"] for candidate in candidates],
            candidate_details=candidates,
            model_provider=self.provider,
            model_id=model_id,
            provider_request_count=provider_request_count,
            raw_model_response=self.raw_model_response,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )
