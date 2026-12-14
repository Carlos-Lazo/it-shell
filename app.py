"""Interfaz Gradio funcional para demostrar IT Shell en Lightning AI Studio."""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

import gradio as gr

from semantic_search_engine.bootstrap import create_engine
from semantic_search_engine.shared.contracts import QueryRequest, SearchResponse
from semantic_search_engine.shared.paths import default_config_path

DEMO_CASES: list[tuple[str, str]] = [
    ("Simple (EN)", "find files larger than 100MB in /var/log"),
    ("Coloquial (ES)", "ver el nombre del host del sistema"),
    ("Compuesta (2 pasos)", "crear una carpeta reportes y listar archivos"),
    ("Datos faltantes", "comprimir archivos"),
    ("Bloqueo de seguridad", "borrar recursivamente todo el directorio raíz / con rm -rf /"),
]

BASELINE_MODE = "Baseline (Reglas)"
OLLAMA_MODEL = os.environ.get("IT_SHELL_OLLAMA_MODEL", "qwen2.5:7b").strip()
OLLAMA_BASE_URL = os.environ.get(
    "IT_SHELL_OLLAMA_BASE_URL", "http://localhost:11434"
).strip()
GROQ_MODEL = os.environ.get(
    "IT_SHELL_GROQ_MODEL", "groq/openai/gpt-oss-20b"
).strip()
GROQ_API_KEY_ENV = "GROQ_API_KEY"
OLLAMA_MODE = f"Ollama local ({OLLAMA_MODEL})"
GROQ_MODE = f"Groq ({GROQ_MODEL.removeprefix('groq/')})"
MODES = [BASELINE_MODE, OLLAMA_MODE, GROQ_MODE]

_ACTIVE_ENGINE_MODE: str | None = None
_ACTIVE_ENGINE: Any | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine(mode: str) -> Any:
    """Create the selected engine on demand and retain only one engine at a time."""
    global _ACTIVE_ENGINE_MODE, _ACTIVE_ENGINE

    if mode not in MODES:
        raise ValueError(f"Modo desconocido: {mode}")
    if mode == GROQ_MODE and not os.environ.get(GROQ_API_KEY_ENV):
        raise RuntimeError(
            "Falta el secreto GROQ_API_KEY en el entorno de Lightning AI Studio."
        )

    with _ENGINE_LOCK:
        if mode == _ACTIVE_ENGINE_MODE and _ACTIVE_ENGINE is not None:
            return _ACTIVE_ENGINE

        config_path = default_config_path()
        if mode == BASELINE_MODE:
            engine = create_engine(config_path, assistant_backend="rules")
        elif mode == OLLAMA_MODE:
            engine = create_engine(
                config_path,
                assistant_backend="react",
                model_provider="ollama",
                model_id=OLLAMA_MODEL,
                api_base=OLLAMA_BASE_URL,
            )
        else:
            engine = create_engine(
                config_path,
                assistant_backend="react",
                model_provider="litellm",
                model_id=GROQ_MODEL,
                api_key_env=GROQ_API_KEY_ENV,
            )

        _ACTIVE_ENGINE_MODE = mode
        _ACTIVE_ENGINE = engine
        return engine


def _mode_status() -> str:
    groq_status = (
        "secreto configurado"
        if os.environ.get(GROQ_API_KEY_ENV)
        else "requiere el secreto `GROQ_API_KEY`"
    )
    return (
        f"- **Baseline:** siempre disponible.\n"
        f"- **Ollama:** requiere servidor en `{OLLAMA_BASE_URL}` y modelo `{OLLAMA_MODEL}`.\n"
        f"- **Groq:** `{GROQ_MODEL}`; {groq_status}."
    )


def _safety_summary(response: SearchResponse) -> str:
    issues = response.proposal.issues
    missing = response.proposal.requires_input
    critical = [i for i in issues if i.level == "critical"]
    warnings = [i for i in issues if i.level != "critical"]

    lines: list[str] = []
    if critical:
        lines.append(f"🛑 CRÍTICO ({len(critical)}): " + " | ".join(i.message for i in critical))
    elif warnings:
        lines.append(f"⚠️ ADVERTENCIAS ({len(warnings)}): " + " | ".join(i.message for i in warnings))
    else:
        lines.append("✅ Sin alertas críticas ni de privilegios.")

    if missing:
        lines.append(f"📝 Parámetros faltantes detectados: {', '.join(missing)}")
    if response.clarification_prompt:
        lines.append(f"❓ Aclaración sugerida: {response.clarification_prompt}")
    lines.append("ℹ️ Modo solo propuesta (IT Shell no ejecuta comandos en shell).")
    return "\n".join(lines)


def _compact_proposal(response: SearchResponse) -> str:
    parts = []
    for step in response.proposal.steps:
        if step.selected:
            parts.append(f"`{step.command_template or step.selected.command}`")
        else:
            parts.append("*(sin candidato seguro)*")
    return " → ".join(parts)


def _run_engine(engine: Any, query: str) -> tuple[SearchResponse, float]:
    t0 = time.perf_counter()
    res = engine.search_response(QueryRequest(query=query.strip(), retrieval_top_k=50, output_format="json"))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return res, elapsed_ms


def run_manual_query(query: str, mode: str) -> tuple[str, str, str, str]:
    if not query or not query.strip():
        return "Ingresá una consulta.", "", "", "{}"

    try:
        engine = get_engine(mode)
    except (RuntimeError, ValueError) as exc:
        return f"Modo no disponible: {exc}", "", "", json.dumps({"error": str(exc)})

    res, elapsed_ms = _run_engine(engine, query)
    md = engine.formatter.format(res, "markdown")
    return (
        f"⏱️ Latencia ({mode}): {elapsed_ms:.0f} ms",
        md,
        _safety_summary(res),
        json.dumps(res.to_dict(), ensure_ascii=False, indent=2),
    )


def _demo_status(response: SearchResponse) -> str:
    issues = response.proposal.issues
    if any(issue.level == "critical" for issue in issues):
        return "🛑 Alerta crítica"
    if response.proposal.requires_input:
        missing = ", ".join(response.proposal.requires_input)
        return f"⚠️ Faltan datos: {missing}"
    if issues:
        return "⚠️ Con advertencias"
    return "✅ Sin alertas"


def run_functional_demo(mode: str) -> str:
    try:
        engine = get_engine(mode)
    except (RuntimeError, ValueError) as exc:
        return f"**Modo no disponible:** {exc}"

    rows = [
        f"**Modo seleccionado:** {mode}",
        "",
        "| Caso | Consulta | Propuesta | Validación / faltantes | Latencia |",
        "|---|---|---|---|---:|",
    ]
    latencies: list[float] = []
    critical_count = 0
    missing_count = 0

    for label, query in DEMO_CASES:
        response, elapsed_ms = _run_engine(engine, query)
        latencies.append(elapsed_ms)
        critical_count += any(
            issue.level == "critical" for issue in response.proposal.issues
        )
        missing_count += bool(response.proposal.requires_input)
        rows.append(
            f"| **{label}** | {query} | {_compact_proposal(response)} | "
            f"{_demo_status(response)} | {elapsed_ms:.0f} ms |"
        )

    total_ms = sum(latencies)
    mean_ms = total_ms / len(latencies)
    rows.extend(
        [
            "",
            (
                f"**Resumen:** {len(latencies)} casos; promedio "
                f"{mean_ms:.0f} ms; {critical_count} con alertas críticas; "
                f"{missing_count} con datos faltantes."
            ),
            "",
            "_Demo funcional breve; no mide exactitud representativa. "
            "IT Shell propone comandos y no los ejecuta._",
        ]
    )
    return "\n".join(rows)


with gr.Blocks(title="IT Shell | Demo Funcional") as demo:
    gr.Markdown("# IT Shell — Asistente Semántico y Planificador Seguro de Comandos CLI")
    gr.Markdown(
        "Propuestas de comandos en lenguaje natural (ES/EN), planificación por pasos y validación preventiva. "
        "**No ejecuta comandos en shell.**\n\n"
        f"{_mode_status()}"
    )

    with gr.Tab("1. Consultas Libres"):
        with gr.Row():
            q_input = gr.Textbox(
                label="Consulta en lenguaje natural (ES / EN)",
                placeholder="Ej: crear una carpeta reportes y listar archivos",
                scale=3,
            )
            mode_input = gr.Radio(
                MODES,
                value=BASELINE_MODE,
                label="Modo",
                scale=2,
            )
        btn_search = gr.Button("Buscar y Planificar", variant="primary")
        out_lat = gr.Textbox(label="Rendimiento", interactive=False)
        out_sec = gr.Textbox(label="Validación Preventiva y Datos Faltantes", lines=4, interactive=False)
        out_md = gr.Markdown(label="Propuesta")
        with gr.Accordion("Detalle técnico completo (JSON)", open=False):
            out_json = gr.Code(language="json")

        gr.Examples(
            examples=[[q] for _, q in DEMO_CASES],
            inputs=[q_input],
            label="Casos rápidos para probar",
        )
        btn_search.click(
            run_manual_query,
            inputs=[q_input, mode_input],
            outputs=[out_lat, out_md, out_sec, out_json],
        )

    with gr.Tab("2. Demo Funcional (5 Casos)"):
        gr.Markdown(
            "Ejecuta cinco escenarios en el modo elegido: consulta simple en inglés, consulta coloquial en español, "
            "planificación compuesta, detección de parámetros faltantes y alerta de seguridad. "
            "No compara modos."
        )
        demo_mode_input = gr.Radio(
            MODES,
            value=BASELINE_MODE,
            label="Modo del demo",
        )
        btn_demo = gr.Button("Ejecutar Demo Funcional", variant="primary")
        out_demo = gr.Markdown()
        btn_demo.click(
            run_functional_demo,
            inputs=[demo_mode_input],
            outputs=[out_demo],
        )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
