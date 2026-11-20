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
        help="Asistente para selección y explicación ('rules', 'ollama' o 'react' multi-paso)",
    )
    args = parser.parse_args(argv)
    engine = (
        create_engine(args.config)
        if args.assistant is None
        else create_engine(args.config, assistant_backend=args.assistant)
    )
    response = engine.search(
        QueryRequest(args.query, args.top_k, args.format)
    )
    print(response)


if __name__ == "__main__":
    main()
