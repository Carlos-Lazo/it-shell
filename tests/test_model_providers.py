from __future__ import annotations

import io
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from semantic_search_engine.agent.providers import (
    ModelProviderError,
    LiteLLMProvider,
    OllamaProvider,
    create_model_provider,
)


class TestLiteLLMProvider(unittest.TestCase):
    def test_ollama_output_token_limit_is_forwarded_to_request(self) -> None:
        captured: dict[str, object] = {}

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data)
            captured["timeout"] = timeout
            return io.BytesIO(b'{"message":{"content":"{}"}}')

        provider = OllamaProvider(
            model_id="qwen2.5:3b",
            base_url="http://localhost:11434",
            timeout=600,
            max_output_tokens=512,
        )
        with patch(
            "semantic_search_engine.agent.providers.urlopen",
            side_effect=fake_urlopen,
        ):
            response = provider.generate_json(
                system_prompt="Judge this task.",
                user_content='{"query":"list files"}',
                response_schema={"type": "object"},
            )

        self.assertEqual(
            captured["payload"]["options"]["num_predict"],
            512,
        )
        self.assertEqual(response.text, "{}")

    def test_request_uses_model_key_and_returns_usage(self) -> None:
        captured: dict[str, object] = {}
        payload = {
            "choices": [SimpleNamespace(
                message=SimpleNamespace(
                    content='{"selected_index":1,"explanation":"ok"}'
                )
            )],
            "usage": SimpleNamespace(prompt_tokens=23, completion_tokens=7),
        }

        def fake_completion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(**payload)

        provider = LiteLLMProvider(
            model_id="gemini/gemini-3.8-flash",
            api_key="secret-test-key",
            timeout=10,
            provider_name="gemini",
        )
        fake_litellm = ModuleType("litellm")
        fake_litellm.completion = fake_completion
        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            response = provider.generate_json(
                system_prompt="Choose a candidate.",
                user_content='{"query":"list files"}',
                response_schema={
                    "type": "object",
                    "properties": {"selected_index": {"type": "integer"}},
                },
            )

        self.assertEqual(captured["model"], "gemini/gemini-3.8-flash")
        self.assertEqual(captured["api_key"], "secret-test-key")
        self.assertEqual(captured["timeout"], 10)
        self.assertTrue(captured["turn_off_message_logging"])
        self.assertIn('"selected_index"', captured["messages"][0]["content"])
        self.assertEqual(response.input_tokens, 23)
        self.assertEqual(response.output_tokens, 7)
        self.assertIn('"selected_index":1', response.text)
        self.assertEqual(provider.provider_name, "gemini")

    def test_retries_503_with_backoff_then_returns_success(self) -> None:
        class ServiceUnavailable(Exception):
            status_code = 503

        payload = {
            "choices": [SimpleNamespace(
                message=SimpleNamespace(
                    content='{"selected_index":1,"explanation":"ok"}'
                )
            )],
            "usage": SimpleNamespace(prompt_tokens=23, completion_tokens=7),
        }
        completion = unittest.mock.Mock(
            side_effect=[ServiceUnavailable(), ServiceUnavailable(), SimpleNamespace(**payload)]
        )
        fake_litellm = ModuleType("litellm")
        fake_litellm.completion = completion
        provider = LiteLLMProvider(
            model_id="gemini/gemini-3.8-flash",
            api_key="test-key",
            timeout=10,
            provider_name="gemini",
        )
        with (
            patch.dict(sys.modules, {"litellm": fake_litellm}),
            patch("semantic_search_engine.agent.providers.time.sleep") as sleep,
        ):
            response = provider.generate_json(
                system_prompt="Choose a candidate.",
                user_content='{"query":"list files"}',
                response_schema={"type": "object"},
            )

        self.assertEqual(completion.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
        self.assertIn('"selected_index":1', response.text)

    def test_stops_after_five_503_attempts(self) -> None:
        class ServiceUnavailable(Exception):
            status_code = 503

        completion = unittest.mock.Mock(
            side_effect=[ServiceUnavailable() for _ in range(5)]
        )
        fake_litellm = ModuleType("litellm")
        fake_litellm.completion = completion
        provider = LiteLLMProvider(
            model_id="gemini/gemini-3.8-flash",
            api_key="test-key",
            timeout=10,
            provider_name="gemini",
        )
        with (
            patch.dict(sys.modules, {"litellm": fake_litellm}),
            patch("semantic_search_engine.agent.providers.time.sleep") as sleep,
        ):
            with self.assertRaisesRegex(ModelProviderError, "failed after 5 attempts"):
                provider.generate_json(
                    system_prompt="Choose a candidate.",
                    user_content='{"query":"list files"}',
                    response_schema={"type": "object"},
                )

        self.assertEqual(completion.call_count, 5)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 4, 8])

    def test_factory_rejects_missing_key_for_external_provider(self) -> None:
        with self.assertRaisesRegex(ValueError, "API key"):
            create_model_provider(
                "litellm",
                model_id="openai/gpt-model",
                api_base=None,
                api_key=None,
                timeout=10,
            )

    def test_gemini_factory_uses_litellm_model_route(self) -> None:
        provider = create_model_provider(
            "gemini",
            model_id="gemini-3.8-flash",
            api_base=None,
            api_key="test-key",
            timeout=10,
        )
        self.assertEqual(provider.provider_name, "gemini")
        self.assertEqual(provider.model_id, "gemini/gemini-3.8-flash")
        self.assertEqual(
            provider.fallback_model_ids,
            ("gemini/gemini-3.1-flash-lite", "gemini/gemini-4-hydrogen"),
        )

    def test_gemini_tries_fallback_models_after_five_503_attempts_each(self) -> None:
        class ServiceUnavailable(Exception):
            status_code = 503

        payload = {
            "choices": [SimpleNamespace(
                message=SimpleNamespace(
                    content='{"selected_index":1,"explanation":"ok"}'
                )
            )],
            "usage": SimpleNamespace(prompt_tokens=23, completion_tokens=7),
        }
        attempted_models: list[str] = []

        def fake_completion(**kwargs):
            attempted_models.append(kwargs["model"])
            if len(attempted_models) <= 10:
                raise ServiceUnavailable()
            return SimpleNamespace(**payload)

        provider = create_model_provider(
            "gemini",
            model_id="gemini-3.8-flash",
            api_base=None,
            api_key="test-key",
            timeout=10,
        )
        fake_litellm = ModuleType("litellm")
        fake_litellm.completion = fake_completion
        with (
            patch.dict(sys.modules, {"litellm": fake_litellm}),
            patch("semantic_search_engine.agent.providers.time.sleep") as sleep,
        ):
            response = provider.generate_json(
                system_prompt="Choose a candidate.",
                user_content='{"query":"list files"}',
                response_schema={"type": "object"},
            )

        self.assertEqual(
            attempted_models,
            ["gemini/gemini-3.8-flash"] * 5
            + ["gemini/gemini-3.1-flash-lite"] * 5
            + ["gemini/gemini-4-hydrogen"],
        )
        self.assertEqual(response.model_id, "gemini/gemini-4-hydrogen")
        self.assertEqual(response.provider_request_count, 11)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [1, 2, 4, 8, 1, 2, 4, 8],
        )

    def test_gemini_switches_models_on_429_without_retrying_exhausted_model(self) -> None:
        class RateLimited(Exception):
            status_code = 429

        payload = {
            "choices": [SimpleNamespace(
                message=SimpleNamespace(
                    content='{"selected_index":1,"explanation":"ok"}'
                )
            )],
            "usage": SimpleNamespace(prompt_tokens=23, completion_tokens=7),
        }
        attempted_models: list[str] = []

        def fake_completion(**kwargs):
            attempted_models.append(kwargs["model"])
            if len(attempted_models) == 1:
                raise RateLimited()
            return SimpleNamespace(**payload)

        provider = create_model_provider(
            "gemini",
            model_id="gemini-3.8-flash",
            api_base=None,
            api_key="test-key",
            timeout=10,
        )
        fake_litellm = ModuleType("litellm")
        fake_litellm.completion = fake_completion
        with (
            patch.dict(sys.modules, {"litellm": fake_litellm}),
            patch("semantic_search_engine.agent.providers.time.sleep") as sleep,
        ):
            response = provider.generate_json(
                system_prompt="Choose a candidate.",
                user_content='{"query":"list files"}',
                response_schema={"type": "object"},
            )

        self.assertEqual(
            attempted_models,
            ["gemini/gemini-3.8-flash", "gemini/gemini-3.1-flash-lite"],
        )
        self.assertEqual(response.model_id, "gemini/gemini-3.1-flash-lite")
        self.assertEqual(response.provider_request_count, 2)
        sleep.assert_not_called()

    def test_gemini_stops_after_each_fallback_model_returns_429(self) -> None:
        class RateLimited(Exception):
            status_code = 429

        attempted_models: list[str] = []

        def fake_completion(**kwargs):
            attempted_models.append(kwargs["model"])
            raise RateLimited()

        provider = create_model_provider(
            "gemini",
            model_id="gemini-3.8-flash",
            api_base=None,
            api_key="test-key",
            timeout=10,
        )
        fake_litellm = ModuleType("litellm")
        fake_litellm.completion = fake_completion
        with (
            patch.dict(sys.modules, {"litellm": fake_litellm}),
            patch("semantic_search_engine.agent.providers.time.sleep") as sleep,
        ):
            with self.assertRaisesRegex(ModelProviderError, "3 attempts"):
                provider.generate_json(
                    system_prompt="Choose a candidate.",
                    user_content='{"query":"list files"}',
                    response_schema={"type": "object"},
                )

        self.assertEqual(
            attempted_models,
            [
                "gemini/gemini-3.8-flash",
                "gemini/gemini-3.1-flash-lite",
                "gemini/gemini-4-hydrogen",
            ],
        )
        sleep.assert_not_called()

    def test_provider_error_redacts_api_key(self) -> None:
        provider = LiteLLMProvider(
            model_id="openai/gpt-model",
            api_key="secret-test-key",
            timeout=10,
        )
        fake_litellm = ModuleType("litellm")
        fake_litellm.completion = unittest.mock.Mock(
            side_effect=RuntimeError("failed using secret-test-key")
        )
        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            with self.assertRaises(ModelProviderError) as raised:
                provider.generate_json(
                    system_prompt="test",
                    user_content="{}",
                    response_schema={"type": "object"},
                )
        self.assertNotIn("secret-test-key", str(raised.exception))
        self.assertIn("[REDACTED]", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
