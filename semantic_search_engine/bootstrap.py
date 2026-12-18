import os
from pathlib import Path
from semantic_search_engine.engine import SemanticSearchEngine
from semantic_search_engine.shared.config import load_config
from semantic_search_engine.retrieval_service.query_analyzer import QueryAnalyzer
from semantic_search_engine.retrieval_service.planner import RulePlanner
from semantic_search_engine.retrieval_service.retriever import FaissRetriever, SentenceTransformerEncoder
from semantic_search_engine.retrieval_service.service import RetrievalService
from semantic_search_engine.reranker_service.reranker import CrossEncoderReranker, IdentityReranker
from semantic_search_engine.reranker_service.service import RerankerService
from semantic_search_engine.pipeline_builder_service.command_resolver import CommandResolver
from semantic_search_engine.pipeline_builder_service.pipeline_builder import PipelineBuilder
from semantic_search_engine.pipeline_builder_service.validator import ProposalValidator
from semantic_search_engine.pipeline_builder_service.service import PipelineBuilderService
from semantic_search_engine.prompt_builder_service.prompt_builder import PromptBuilder
from semantic_search_engine.prompt_builder_service.service import PromptBuilderService
from semantic_search_engine.response_formatter_service.service import ResponseFormatterService
from semantic_search_engine.llm.ollama_assistant import OllamaAssistant


def create_engine(
    config_path: Path,
    assistant_backend: str | None = None,
    *,
    model_provider: str | None = None,
    model_id: str | None = None,
    api_key_env: str | None = None,
    api_base: str | None = None,
    model_timeout: float | None = None,
):
    config = load_config(config_path)
    index_path = Path(config.index_path)
    aliases_path = Path(config.aliases_path)
    corpus_path = Path(config.corpus_path)

    if not (index_path.is_file() and aliases_path.is_file() and corpus_path.is_dir()):
        from semantic_search_engine.shared.snapshot import ensure_snapshot

        index_path, aliases_path, corpus_path = ensure_snapshot()
    selected_assistant = (
        config.assistant_backend
        if assistant_backend is None
        else assistant_backend
    )
    if not isinstance(selected_assistant, str) or selected_assistant not in {"rules", "ollama", "react"}:
        raise ValueError("assistant_backend debe ser 'rules', 'ollama' o 'react'")
    if selected_assistant != "react" and any(
        value is not None
        for value in (model_provider, model_id, api_key_env, api_base, model_timeout)
    ):
        raise ValueError(
            "model overrides require assistant_backend='react'"
        )
    assistant = (
        OllamaAssistant(
            model=config.ollama_model,
            base_url=config.ollama_base_url,
            timeout=config.ollama_timeout,
        )
        if selected_assistant == "ollama"
        else None
    )
    encoder = SentenceTransformerEncoder(config.embedding_model)
    if config.retrieval_mode == "hybrid":
        if config.bm25_index_path is None:
            raise ValueError("bm25_index_path es obligatorio con retrieval_mode='hybrid'")
        from semantic_search_engine.retrieval_service.bm25_search import HybridBM25Retriever

        retriever = HybridBM25Retriever.from_paths(
            config.bm25_index_path,
            index_path,
            aliases_path,
            encoder,
            top_k=config.retrieval_top_k,
            alpha=config.hybrid_alpha,
            allowed_categories=config.allowed_categories,
        )
    else:
        retriever = FaissRetriever(
            index_path,
            aliases_path,
            encoder,
            config.allowed_categories,
        )

    if selected_assistant == "react":
        from semantic_search_engine.agent import AgentService, ReactCommandAgent
        selected_provider = (
            config.model_provider if model_provider is None else model_provider
        )
        selected_model = config.model_id if model_id is None else model_id
        selected_key_env = (
            config.model_api_key_env if api_key_env is None else api_key_env
        )
        if api_base is not None:
            selected_api_base = api_base
        elif selected_provider == config.model_provider:
            selected_api_base = config.model_api_base
        else:
            selected_api_base = None
        selected_timeout = (
            config.model_timeout if model_timeout is None else model_timeout
        )
        if not isinstance(selected_provider, str) or selected_provider not in {
            "ollama",
            "gemini",
            "litellm",
        }:
            raise ValueError(f"Unsupported model provider: {selected_provider}")
        if not isinstance(selected_model, str) or not selected_model.strip():
            raise ValueError("model_id must not be empty")
        if not isinstance(selected_key_env, str) or not selected_key_env.strip():
            raise ValueError("api_key_env must not be empty")
        selected_model = selected_model.strip()
        selected_key_env = selected_key_env.strip()
        if selected_api_base is not None and (
            not isinstance(selected_api_base, str) or not selected_api_base.strip()
        ):
            raise ValueError("api_base must be a non-empty URL")
        if isinstance(selected_api_base, str):
            selected_api_base = selected_api_base.strip()
        if (
            isinstance(selected_timeout, bool)
            or not isinstance(selected_timeout, (int, float))
            or selected_timeout <= 0
        ):
            raise ValueError("model_timeout must be a positive number")
        api_key = (
            os.environ.get(selected_key_env)
            if selected_provider != "ollama"
            else None
        )
        if selected_provider != "ollama" and not api_key:
            raise ValueError(
                f"Set {selected_key_env} in the environment for "
                f"the {selected_provider} provider"
            )
        react_agent = ReactCommandAgent(
            retriever=retriever,
            command_resolver=CommandResolver(corpus_path),
            model_id=selected_model,
            provider=selected_provider,
            api_key=api_key,
            api_base=selected_api_base,
            timeout=selected_timeout,
        )
        assistant = AgentService(react_agent)
    retrieval=RetrievalService(
        QueryAnalyzer(),
        RulePlanner(),
        retriever,
        query_assistant=assistant if selected_assistant == "ollama" else None,
    )
    reranker=CrossEncoderReranker(config.reranker_model) if config.reranker_model else IdentityReranker()
    pipeline=PipelineBuilderService(
        CommandResolver(corpus_path),
        PipelineBuilder(config.selection),
        ProposalValidator(),
        candidate_assistant=assistant,
    )
    prompts = PromptBuilderService(
        PromptBuilder(),
        llm_client=assistant if selected_assistant == "ollama" else None,
    )
    return SemanticSearchEngine(
        retrieval,
        RerankerService(reranker),
        pipeline,
        prompts,
        ResponseFormatterService(),
    )
