import argparse
from pathlib import Path

from semantic_search_engine.bootstrap import create_engine
from semantic_search_engine.shared.paths import default_config_path
from semantic_search_engine.shared.contracts import QueryRequest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Propuestas de comandos; no ejecuta shell"
    )
    parser.add_argument("query")
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "cli", "terminal"),
        default="cli",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--assistant",
        choices=("rules", "ollama", "react"),
        default=None,
        help="Asistente para selección y explicación ('react' usa el proveedor de modelo configurado)",
    )
    parser.add_argument(
        "--model-provider",
        choices=("ollama", "gemini", "litellm"),
        help="Proveedor del asistente react; los proveedores externos usan LiteLLM",
    )
    parser.add_argument(
        "--model",
        help="Identificador del modelo (LiteLLM: use el formato proveedor/modelo)",
    )
    parser.add_argument(
        "--api-key-env",
        help="Variable de entorno que contiene la clave API (no pase la clave en CLI)",
    )
    parser.add_argument(
        "--api-base",
        help="URL base opcional del endpoint del proveedor",
    )
    parser.add_argument(
        "--model-timeout",
        type=float,
        help="Tiempo máximo de espera para la respuesta del modelo, en segundos",
    )
    args = parser.parse_args(argv)
    engine_options = {
        key: value
        for key, value in {
            "assistant_backend": args.assistant,
            "model_provider": args.model_provider,
            "model_id": args.model,
            "api_key_env": args.api_key_env,
            "api_base": args.api_base,
            "model_timeout": args.model_timeout,
        }.items()
        if value is not None
    }
    engine = create_engine(args.config, **engine_options)
    response = engine.search(
        QueryRequest(args.query, args.top_k, args.format)
    )
    print(response)


if __name__ == "__main__":
    main()
