from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import semantic_search_engine.bootstrap as bootstrap


class _FakeComponent:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def click(self, *_args, **_kwargs):
        return None


@pytest.fixture
def app_module(monkeypatch):
    engine_calls = []

    def fake_create_engine(config_path, assistant_backend=None, **kwargs):
        engine = object()
        engine_calls.append((assistant_backend, kwargs, engine))
        return engine

    monkeypatch.setattr(bootstrap, "create_engine", fake_create_engine)
    fake_gradio = SimpleNamespace(
        **{
            name: lambda *_args, **_kwargs: _FakeComponent()
            for name in (
                "Blocks",
                "Tab",
                "Row",
                "Accordion",
                "Markdown",
                "Textbox",
                "Radio",
                "Button",
                "Code",
                "Examples",
            )
        }
    )
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    spec = importlib.util.spec_from_file_location("app_modes_test_target", app_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, engine_calls


def test_engines_are_lazy_and_use_configured_providers(app_module, monkeypatch):
    module, engine_calls = app_module
    assert engine_calls == []

    module.get_engine(module.BASELINE_MODE)
    assert engine_calls[-1][0] == "rules"

    module.get_engine(module.OLLAMA_MODE)
    ollama_call = engine_calls[-1]
    assert ollama_call[0] == "react"
    assert ollama_call[1]["model_provider"] == "ollama"
    assert ollama_call[1]["model_id"] == "qwen2.5:7b"
    assert ollama_call[1]["api_base"] == "http://localhost:11434"

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    module.get_engine(module.GROQ_MODE)
    groq_call = engine_calls[-1]
    assert groq_call[0] == "react"
    assert groq_call[1]["model_provider"] == "litellm"
    assert groq_call[1]["model_id"] == "groq/openai/gpt-oss-20b"
    assert groq_call[1]["api_key_env"] == "GROQ_API_KEY"


def test_groq_mode_requires_key_and_demo_runs_only_selected_mode(
    app_module, monkeypatch
):
    module, engine_calls = app_module
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        module.get_engine(module.GROQ_MODE)
    assert engine_calls == []

    selected_modes = []
    responses = SimpleNamespace(
        proposal=SimpleNamespace(issues=(), requires_input=())
    )
    monkeypatch.setattr(
        module,
        "get_engine",
        lambda mode: selected_modes.append(mode) or object(),
    )
    monkeypatch.setattr(
        module,
        "_run_engine",
        lambda _engine, _query: (responses, 12.0),
    )
    monkeypatch.setattr(module, "_compact_proposal", lambda _response: "`example`")

    output = module.run_functional_demo(module.OLLAMA_MODE)

    assert selected_modes == [module.OLLAMA_MODE]
    assert output.count(" ms |") == len(module.DEMO_CASES)
    assert "Baseline (Reglas) |" not in output
    assert "Groq (" not in output
    assert "promedio 12 ms" in output
