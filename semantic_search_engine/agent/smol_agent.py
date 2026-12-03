"""Single-turn, structured command selection with Ollama or Gemini."""

from __future__ import annotations

import json
import logging
from urllib.parse import quote
from typing import Any
from urllib.request import Request, urlopen

from semantic_search_engine.agent.models import ReactAgentResult
from semantic_search_engine.sandbox.runner import SandboxRunner

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 7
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
        api_base: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        timeout: float = 30.0,
        num_thread: int | None = None,
        candidate_count: int = CANDIDATE_COUNT,
        provider: str = "ollama",
        gemini_api_key: str | None = None,
    ):
        if provider not in {"ollama", "gemini"}:
            raise ValueError(f"Unsupported model provider: {provider}")
        if provider == "gemini" and not gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for the Gemini provider")
        self.retriever = retriever
        self.command_resolver = command_resolver
        self.sandbox = sandbox
        self.model_id = model_id
        self.api_base = api_base.removesuffix("/v1").rstrip("/")
        self.timeout = timeout
        self.num_thread = num_thread
        self.candidate_count = candidate_count
        self.provider = provider
        self.gemini_api_key = gemini_api_key
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None

    def _request_selection(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> str:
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
        if self.provider == "gemini":
            gemini_schema = {
                "type": "object",
                "properties": {
                    "selected_index": {"type": "integer"},
                    "explanation": {"type": "string"},
                },
                "required": ["selected_index", "explanation"],
                "additionalProperties": False,
            }
            gemini_prompt = SYSTEM_PROMPT.replace(
                "or null if none fits",
                "or 0 if none fits",
            )
            request = Request(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{quote(self.model_id, safe='')}:generateContent",
                data=json.dumps(
                    {
                        "systemInstruction": {
                            "parts": [{"text": gemini_prompt}]
                        },
                        "contents": [
                            {"role": "user", "parts": [{"text": user_content}]}
                        ],
                        "generationConfig": {
                            "temperature": 0,
                            "maxOutputTokens": 128,
                            "responseMimeType": "application/json",
                            "responseJsonSchema": gemini_schema,
                        },
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.gemini_api_key or "",
                },
                method="POST",
            )
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
            response_candidates = payload.get("candidates")
            if not isinstance(response_candidates, list) or not response_candidates:
                raise ValueError("Gemini response did not contain candidates")
            content = response_candidates[0].get("content", {})
            parts = content.get("parts", []) if isinstance(content, dict) else []
            text = next(
                (
                    part.get("text")
                    for part in parts
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                ),
                None,
            )
            if not isinstance(text, str):
                raise ValueError("Gemini response did not contain text")
            usage = payload.get("usageMetadata", {})
            if isinstance(usage, dict):
                input_tokens = usage.get("promptTokenCount")
                output_tokens = usage.get("candidatesTokenCount", 0)
                thinking_tokens = usage.get("thoughtsTokenCount", 0)
                self.input_tokens = (
                    input_tokens if isinstance(input_tokens, int) else None
                )
                self.output_tokens = (
                    output_tokens + thinking_tokens
                    if isinstance(output_tokens, int)
                    and isinstance(thinking_tokens, int)
                    else None
                )
            return text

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
                    "format": selection_schema,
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
        input_tokens = payload.get("prompt_eval_count")
        output_tokens = payload.get("eval_count")
        self.input_tokens = input_tokens if isinstance(input_tokens, int) else None
        self.output_tokens = output_tokens if isinstance(output_tokens, int) else None
        return content

    def run(self, query: str) -> ReactAgentResult:
        self.input_tokens = None
        self.output_tokens = None
        try:
            hits = self.retriever.retrieve(query, top_k=self.candidate_count)
        except Exception as exc:
            logger.warning("Candidate retrieval failed: %s", exc)
            return self._fallback([], "retrieval_failed", str(exc))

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
            return self._fallback(candidates, "candidate_resolution_failed", str(exc))

        if not candidates:
            return self._fallback([], "no_candidates", None)

        try:
            content = self._request_selection(query, candidates)
        except Exception as exc:
            logger.warning("%s selection request failed: %s", self.provider, exc)
            return self._fallback(
                candidates,
                f"{self.provider}_request_failed",
                str(exc),
                model_call=True,
            )

        try:
            selection = json.loads(content)
        except json.JSONDecodeError as exc:
            return self._fallback(candidates, "invalid_json", str(exc), model_call=True)

        selected_index = (
            selection.get("selected_index") if isinstance(selection, dict) else None
        )
        if self.provider == "gemini" and selected_index == 0:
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
            )

        if selected_index is None:
            return self._fallback(
                candidates,
                "model_abstained",
                "The model returned no selected candidate",
                model_call=True,
                response_valid=True,
            )
        if selected_index < 1 or selected_index > len(candidates):
            return self._fallback(
                candidates,
                "index_not_in_candidates",
                f"Selected index out of range [1..{len(candidates)}]: {selected_index}",
                model_call=True,
                response_valid=True,
            )

        selected_alias = candidates[selected_index - 1]["alias"]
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
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )
