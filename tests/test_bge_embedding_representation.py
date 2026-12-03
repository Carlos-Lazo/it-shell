from pathlib import Path

import pytest

from dataset_builder.embedder.corpus import (
    CorpusDocument,
    build_embedding_text,
    load_phrase_mapping,
)


def test_build_embedding_text_intent_is_backward_compatible():
    document = CorpusDocument(
        record_id="filesystem:1",
        category="filesystem",
        source_id=1,
        intent="create directories",
        command="mkdir",
        example="mkdir -p a/b",
    )

    assert build_embedding_text(document, "intent") == "create directories"


def test_build_embedding_text_includes_command_intent_and_phrases():
    document = CorpusDocument(
        record_id="filesystem:1",
        category="filesystem",
        source_id=1,
        intent="create directories",
        command="mkdir",
        example="mkdir -p a/b",
    )

    text = build_embedding_text(
        document,
        "command_intent_paraphrases",
        {"filesystem:1": ["make folders", "create nested folders"]},
    )

    assert text == "mkdir create directories make folders create nested folders"


def test_load_phrase_mapping_merges_and_deduplicates(tmp_path: Path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(
        '{"filesystem:1":["make folders","make folders"]}',
        encoding="utf-8",
    )
    second.write_text(
        '{"filesystem:1":["create nested folders"],'
        '"networking:1":["show network status"]}',
        encoding="utf-8",
    )

    mapping = load_phrase_mapping([first, second])

    assert mapping == {
        "filesystem:1": ["make folders", "create nested folders"],
        "networking:1": ["show network status"],
    }


def test_build_embedding_text_requires_phrases_when_selected():
    document = CorpusDocument(
        record_id="filesystem:1",
        category="filesystem",
        source_id=1,
        intent="create directories",
        command="mkdir",
        example="mkdir -p a/b",
    )

    with pytest.raises(ValueError, match="Faltan paráfrasis"):
        build_embedding_text(document, "command_intent_paraphrases", {})
