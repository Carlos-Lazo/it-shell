"""Model provider adapters for structured command selection and evaluation."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)
LITELLM_MAX_ATTEMPTS = 5
GEMINI_FALLBACK_MODELS = (
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-4-hydrogen",
)
GEMINI_FAILOVER_POLICY = "gemini-503-five-attempts-429-next-model-v1"


@dataclass(frozen=True)
class ModelResponse:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_id: str | None = None
    provider_request_count: int = 1


class ModelProviderError(RuntimeError):
    """Raised when a configured model provider cannot return a response."""

    def __init__(self, message: str, *, attempt_count: int = 0) -> None:
        super().__init__(message)
        self.attempt_count = attempt_count


class StructuredModelProvider(Protocol):
    provider_name: str
    abstention_value: int | None

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_content: str,
        response_schema: dict[str, Any],
    ) -> ModelResponse:
        """Generate JSON text and report provider usage when available."""


class OllamaProvider:
    provider_name = "ollama"
    abstention_value = None

    def __init__(
        self,
        model_id: str,
        base_url: str,
        timeout: float,
        num_thread: int | None = None,
        max_output_tokens: int = 128,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.removesuffix("/v1").rstrip("/")
        self.timeout = timeout
        self.num_thread = num_thread
        self.max_output_tokens = max_output_tokens

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_content: str,
        response_schema: dict[str, Any],
    ) -> ModelResponse:
        options: dict[str, Any] = {
            "temperature": 0,
            "num_predict": self.max_output_tokens,
        }
        if self.num_thread is not None:
            options["num_thread"] = self.num_thread
        payload = self._post_json(
            f"{self.base_url}/api/chat",
            {
                "model": self.model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "format": response_schema,
                "stream": False,
                "options": options,
            },
            headers={"Content-Type": "application/json"},
        )
        content = payload.get("message", {}).get("content")
        if not isinstance(content, str):
            raise ModelProviderError(
                "Ollama response did not contain message.content text"
            )
        return ModelResponse(
            text=content,
            input_tokens=_optional_int(payload.get("prompt_eval_count")),
            output_tokens=_optional_int(payload.get("eval_count")),
            model_id=self.model_id,
        )

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str],
    ) -> dict[str, Any]:
        return _post_json(url, payload, headers=headers, timeout=self.timeout)


class LiteLLMProvider:
    """Adapter for model providers supported by LiteLLM."""

    abstention_value = None

    def __init__(
        self,
        model_id: str,
        api_key: str | None,
        timeout: float,
        api_base: str | None = None,
        provider_name: str = "litellm",
        fallback_model_ids: tuple[str, ...] = (),
    ) -> None:
        if not api_key:
            raise ValueError("An API key is required for external model providers")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout = timeout
        self.api_base = api_base
        self.provider_name = provider_name
        self.fallback_model_ids = tuple(
            candidate
            for candidate in dict.fromkeys(fallback_model_ids)
            if candidate != model_id
        )

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_content: str,
        response_schema: dict[str, Any],
    ) -> ModelResponse:
        try:
            from litellm import completion
        except ImportError as error:
            raise ModelProviderError(
                "LiteLLM is required for external model providers; "
                "install the project dependencies"
            ) from error

        schema_instruction = (
            "\nReturn only JSON matching this schema:\n"
            f"{json.dumps(response_schema, ensure_ascii=False)}"
        )
        request: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt + schema_instruction},
                {"role": "user", "content": user_content},
            ],
            "api_key": self.api_key,
            "timeout": self.timeout,
            "turn_off_message_logging": True,
        }
        if self.api_base:
            request["api_base"] = self.api_base
        attempted_models = [self.model_id, *self.fallback_model_ids]
        attempt_count = 0
        last_error: Exception | None = None
        selected_model: str | None = None
        response: Any = None
        for model_index, model_id in enumerate(attempted_models):
            request["model"] = model_id
            for attempt in range(1, LITELLM_MAX_ATTEMPTS + 1):
                attempt_count += 1
                try:
                    response = completion(**request)
                    selected_model = model_id
                    break
                except Exception as error:
                    last_error = error
                    status_code = getattr(error, "status_code", None)
                    if status_code == 429:
                        if model_index + 1 < len(attempted_models):
                            logger.warning(
                                "LiteLLM returned HTTP 429 for %s; switching to "
                                "fallback model %s without retrying the exhausted quota",
                                model_id,
                                attempted_models[model_index + 1],
                            )
                        else:
                            logger.warning(
                                "LiteLLM returned HTTP 429 for %s and no fallback "
                                "models remain",
                                model_id,
                            )
                        break
                    if status_code != 503:
                        detail = str(error).replace(self.api_key, "[REDACTED]")
                        raise ModelProviderError(
                            f"LiteLLM request failed for {model_id}: {detail[:500]}",
                            attempt_count=attempt_count,
                        ) from error
                    if attempt < LITELLM_MAX_ATTEMPTS:
                        delay = 2 ** (attempt - 1)
                        logger.warning(
                            "LiteLLM returned HTTP 503 for %s (attempt %d/%d); "
                            "retrying in %d seconds",
                            model_id,
                            attempt,
                            LITELLM_MAX_ATTEMPTS,
                            delay,
                        )
                        time.sleep(delay)
                    elif model_index + 1 < len(attempted_models):
                        logger.warning(
                            "LiteLLM returned HTTP 503 for %s on all %d attempts; "
                            "trying fallback model %s",
                            model_id,
                            LITELLM_MAX_ATTEMPTS,
                            attempted_models[model_index + 1],
                        )
                        break
            if selected_model is not None:
                break

        if selected_model is None:
            detail = (
                str(last_error).replace(self.api_key, "[REDACTED]")
                if last_error is not None
                else "No model response was received"
            )
            models = ", ".join(attempted_models)
            raise ModelProviderError(
                f"LiteLLM failed after {attempt_count} attempts across "
                f"models {models}: {detail[:500]}",
                attempt_count=attempt_count,
            ) from last_error

        choices = _field(response, "choices")
        if not isinstance(choices, list) or not choices:
            raise ModelProviderError("LiteLLM response did not contain choices")
        message = _field(choices[0], "message", {})
        content = _field(message, "content")
        if isinstance(content, list):
            content = "".join(
                str(_field(part, "text", ""))
                for part in content
                if _field(part, "text")
            )
        if not isinstance(content, str):
            raise ModelProviderError(
                "LiteLLM response did not contain message.content text"
            )
        usage = _field(response, "usage", {})
        return ModelResponse(
            text=content,
            input_tokens=_optional_int(_field(usage, "prompt_tokens")),
            output_tokens=_optional_int(_field(usage, "completion_tokens")),
            model_id=selected_model,
            provider_request_count=attempt_count,
        )


def create_model_provider(
    provider: str,
    *,
    model_id: str,
    api_base: str | None,
    api_key: str | None,
    timeout: float,
    num_thread: int | None = None,
    max_output_tokens: int = 128,
) -> StructuredModelProvider:
    """Create an adapter for a built-in or LiteLLM-supported provider."""
    if provider == "ollama":
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        return OllamaProvider(
            model_id,
            api_base or "http://localhost:11434",
            timeout,
            num_thread,
            max_output_tokens,
        )
    if provider == "gemini":
        litellm_model = normalize_gemini_model_id(model_id)
        return LiteLLMProvider(
            litellm_model,
            api_key,
            timeout,
            api_base,
            provider_name="gemini",
            fallback_model_ids=GEMINI_FALLBACK_MODELS,
        )
    if provider == "litellm":
        return LiteLLMProvider(
            model_id,
            api_key,
            timeout,
            api_base,
        )
    raise ValueError(f"Unsupported model provider: {provider}")


def normalize_gemini_model_id(model_id: str) -> str:
    return model_id if "/" in model_id else f"gemini/{model_id}"


def gemini_fallback_model_ids(model_id: str) -> tuple[str, ...]:
    normalized_id = normalize_gemini_model_id(model_id)
    return tuple(
        candidate
        for candidate in GEMINI_FALLBACK_MODELS
        if candidate != normalized_id
    )


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        content_type = error.headers.get("Content-Type", "unknown")
        raise ModelProviderError(
            f"Model provider returned HTTP {error.code} at {url} "
            f"(Content-Type: {content_type})"
        ) from error
    if not isinstance(result, dict):
        raise ModelProviderError("Model provider response was not a JSON object")
    return result
