"""Carga y valida los documentos YAML producidos por el clasificador."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CorpusDocument:
    record_id: str
    category: str
    source_id: int
    intent: str
    command: str
    example: str

    def text_for_embedding(self) -> str:
        if not self.intent:
            raise ValueError(f"{self.record_id} no tiene intent")
        return self.intent


def load_corpus(corpus_dir: Path) -> list[CorpusDocument]:
    """Lee todos los YAML del corpus y verifica IDs únicos entre categorías."""
    documents: list[CorpusDocument] = []
    seen_ids: set[str] = set()
    for path in sorted(corpus_dir.glob("*.yaml")):
        with path.open(encoding="utf-8") as file:
            payload = yaml.safe_load(file) or {}
        category = str(payload.get("category", "")).strip()
        if not category:
            raise ValueError(f"{path}: falta category")
        rows = payload.get("documents", [])
        if not isinstance(rows, list):
            raise ValueError(f"{path}: documents debe ser una lista")
        for row in rows:
            source_id = row.get("id")
            if not isinstance(source_id, int):
                raise ValueError(f"{path}: id inválido")
            record_id = f"{category}:{source_id}"
            if record_id in seen_ids:
                raise ValueError(f"ID duplicado: {record_id}")
            seen_ids.add(record_id)
            documents.append(CorpusDocument(
                record_id=record_id,
                category=category,
                source_id=source_id,
                intent=str(row.get("intent", "")).strip(),
                command=str(row.get("command", "")).strip(),
                example=str(row.get("example", "")).strip(),
            ))
    if not documents:
        raise ValueError(f"No se encontraron documentos en {corpus_dir}")
    return documents


def load_phrase_mapping(paths: list[Path]) -> dict[str, list[str]]:
    """Combina archivos JSON de paráfrasis y elimina duplicados por alias."""
    mapping: dict[str, list[str]] = {}
    for path in paths:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: se esperaba un objeto JSON alias -> frases")
        for alias, phrases in payload.items():
            if not isinstance(alias, str) or not isinstance(phrases, list):
                raise ValueError(f"{path}: formato inválido")
            mapping.setdefault(alias, [])
            for phrase in phrases:
                if not isinstance(phrase, str):
                    continue
                normalized = phrase.strip()
                if normalized and normalized not in mapping[alias]:
                    mapping[alias].append(normalized)
    return mapping


def build_embedding_text(
    document: CorpusDocument,
    representation: str,
    phrase_mapping: dict[str, list[str]] | None = None,
) -> str:
    """Construye el texto indexado sin mutar el documento YAML."""
    if representation == "intent":
        return document.text_for_embedding()
    if representation not in {"command_intent", "command_intent_paraphrases"}:
        raise ValueError(f"Representación BGE-M3 inválida: {representation}")
    parts = [document.command.strip(), document.intent.strip()]
    if representation == "command_intent_paraphrases":
        mapping = phrase_mapping or {}
        if document.record_id not in mapping:
            raise ValueError(
                f"Faltan paráfrasis para el alias {document.record_id}"
            )
        parts.extend(mapping[document.record_id])
    return " ".join(part for part in parts if part)