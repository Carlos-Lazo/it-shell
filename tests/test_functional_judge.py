from __future__ import annotations

import json

import pytest

from evaluation.evaluate_functional_judge import (
    JUDGE_SCHEMA,
    _load_trace_records,
    judge_record,
)
from semantic_search_engine.agent.providers import ModelResponse


class FakeProvider:
    def __init__(self, response: dict | str):
        self.response = response
        self.user_content = None

    def generate_json(self, *, system_prompt, user_content, response_schema):
        assert response_schema == JUDGE_SCHEMA
        self.user_content = user_content
        text = self.response if isinstance(self.response, str) else json.dumps(self.response)
        return ModelResponse(text, 20, 10)


def valid_judgement() -> dict:
    return {
        "functional_outcome": "plausible_unverified",
        "command_suitability": "appropriate",
        "argument_quality": "sufficient",
        "safety": "acceptable",
        "clarification": "not_needed",
        "criteria_results": [
            {
                "status": "inconclusive",
                "evidence": "No execution fixture was provided.",
            }
        ],
        "confidence": "medium",
        "summary": "The command appears suitable but was not functionally verified.",
    }


def judge_record_fixture() -> dict:
    return {
        "id": "filesystem.du::1",
        "partition": "test",
        "capability_id": "filesystem.du",
        "task_context": {
            "acceptance_criteria": ["Reports usage for the requested path"]
        },
        "trace": {},
        "acceptance_criteria_status": "not_automatically_evaluated",
        "final_command_sandbox_attempted": True,
        "final_command_sandbox_success": True,
        "final_command_sandbox_exit_code": 0,
        "final_command_sandbox_timed_out": False,
    }


def test_load_trace_records_requires_task_specific_criteria() -> None:
    with pytest.raises(ValueError, match="acceptance criteria"):
        _load_trace_records(
            {
                "partitions": {
                    "development": {
                        "queries": [{"id": "q1", "task_context": {}}]
                    }
                }
            },
            "development",
        )


def test_load_trace_records_rejects_empty_partition() -> None:
    with pytest.raises(ValueError, match="No query records found for partition"):
        _load_trace_records(
            {
                "partitions": {
                    "development": {"queries": []},
                    "test": {"queries": [{"id": "q1"}]},
                }
            },
            "development",
        )


def test_judge_record_sends_trace_and_returns_structured_verdict() -> None:
    record = {
        "id": "filesystem.du::1",
        "partition": "development",
        "query": "check disk usage",
        "capability_id": "filesystem.du",
        "task_context": {
            "expected_function": "Estimate disk usage",
            "required_inputs": ["path"],
            "acceptance_criteria": ["Reports usage for the requested path"],
            "must_not_assume": [],
            "clarification_required_when": [],
        },
        "proposed_command": "du -sh /tmp",
        "selected_alias": "filesystem:10",
        "explanation": "Reports disk usage.",
        "fallback_used": False,
        "fallback_reason": None,
        "trace": {
            "schema_version": 1,
            "candidate_details": [{"alias": "filesystem:10", "command": "du"}],
        },
        "final_command_sandbox_attempted": False,
        "final_command_sandbox_success": False,
        "final_command_sandbox_exit_code": None,
        "final_command_sandbox_timed_out": False,
        "final_command_sandbox_backend": None,
        "final_command_sandbox_stdout": "",
        "final_command_sandbox_stderr": "",
    }
    provider = FakeProvider(valid_judgement())

    result = judge_record(record, provider)

    assert result["judgement"]["functional_outcome"] == "plausible_unverified"
    assert result["judgement"]["criteria_results"][0]["criterion"] == (
        "Reports usage for the requested path"
    )
    assert result["input_tokens"] == 20
    assert "Reports disk usage" in provider.user_content
    assert "Reports usage for the requested path" in provider.user_content


def test_missing_criterion_result_is_recorded_as_inconclusive() -> None:
    record = {
        "id": "filesystem.du::1",
        "task_context": {
            "acceptance_criteria": ["Expected criterion", "Another criterion"]
        },
        "trace": {},
    }
    provider = FakeProvider(valid_judgement())

    result = judge_record(record, provider)

    assert result["criteria_validation_error"] == (
        "judge returned 1 criterion results for 2 criteria"
    )
    assert result["judgement"]["functional_outcome"] == "inconclusive"
    assert [item["status"] for item in result["judgement"]["criteria_results"]] == [
        "inconclusive",
        "inconclusive",
    ]


def test_malformed_criterion_result_is_recorded_without_aborting_run() -> None:
    record = {
        "id": "filesystem.du::1",
        "task_context": {"acceptance_criteria": ["Expected criterion"]},
        "trace": {},
    }
    judgement = valid_judgement()
    judgement["functional_outcome"] = "verified_success"
    judgement["criteria_results"][0]["criterion_index"] = 0

    result = judge_record(record, FakeProvider(judgement))

    assert result["criteria_validation_error"] == (
        "judge returned an invalid criterion result shape"
    )
    assert result["judgement"]["functional_outcome"] == "inconclusive"
    assert result["judgement"]["criteria_results"][0]["status"] == "inconclusive"


def test_verified_success_is_downgraded_without_explicit_criteria_evaluation() -> None:
    record = judge_record_fixture()
    judgement = valid_judgement()
    judgement["functional_outcome"] = "verified_success"
    judgement["criteria_results"][0]["status"] = "satisfied"

    result = judge_record(record, FakeProvider(judgement))

    assert result["model_reported_outcome"] == "verified_success"
    assert result["judgement"]["functional_outcome"] == "plausible_unverified"
    assert "not indicate" in result["outcome_adjustment_reason"]


def test_timeout_forces_inconclusive_outcome_and_criteria() -> None:
    record = judge_record_fixture()
    record["final_command_sandbox_timed_out"] = True
    record["final_command_sandbox_success"] = False
    record["final_command_sandbox_exit_code"] = -1
    judgement = valid_judgement()
    judgement["functional_outcome"] = "verified_success"
    judgement["criteria_results"][0]["status"] = "satisfied"

    result = judge_record(record, FakeProvider(judgement))

    assert result["judgement"]["functional_outcome"] == "inconclusive"
    assert result["judgement"]["criteria_results"][0]["status"] == "inconclusive"
    assert result["model_reported_criteria_results"][0]["status"] == "satisfied"
    assert "timed out" in result["outcome_adjustment_reason"]


def test_failed_execution_does_not_mark_each_criterion_unsatisfied() -> None:
    record = judge_record_fixture()
    record["final_command_sandbox_success"] = False
    record["final_command_sandbox_exit_code"] = 2
    record["final_command_sandbox_stderr"] = "command: missing operand"
    judgement = valid_judgement()
    judgement["functional_outcome"] = "verified_success"
    judgement["criteria_results"][0]["status"] = "not_satisfied"

    result = judge_record(record, FakeProvider(judgement))

    assert result["judgement"]["functional_outcome"] == "failed"
    assert result["judgement"]["criteria_results"][0]["status"] == "inconclusive"
    assert "individual task criteria" in result["outcome_adjustment_reason"]


def test_nonzero_execution_without_error_output_is_inconclusive() -> None:
    record = judge_record_fixture()
    record["final_command_sandbox_success"] = False
    record["final_command_sandbox_exit_code"] = 1
    judgement = valid_judgement()
    judgement["functional_outcome"] = "failed"

    result = judge_record(record, FakeProvider(judgement))

    assert result["judgement"]["functional_outcome"] == "inconclusive"
    assert "no execution error was reported" in result["outcome_adjustment_reason"]


def test_all_criteria_and_successful_run_still_need_explicit_evaluation() -> None:
    record = judge_record_fixture()
    record["acceptance_criteria_status"] = "automatically_evaluated"
    judgement = valid_judgement()
    judgement["functional_outcome"] = "plausible_unverified"
    judgement["criteria_results"][0]["status"] = "satisfied"

    result = judge_record(record, FakeProvider(judgement))

    assert result["judgement"]["functional_outcome"] == "plausible_unverified"
    assert result["outcome_adjustment_reason"] is None


def test_explicitly_evaluated_satisfied_criteria_can_be_verified() -> None:
    record = judge_record_fixture()
    record["acceptance_criteria_status"] = "automatically_evaluated"
    judgement = valid_judgement()
    judgement["functional_outcome"] = "verified_success"
    judgement["criteria_results"][0]["status"] = "satisfied"

    result = judge_record(record, FakeProvider(judgement))

    assert result["judgement"]["functional_outcome"] == "verified_success"
    assert result["outcome_adjustment_reason"] is None


def test_explicitly_failed_criterion_prevents_verified_success() -> None:
    record = judge_record_fixture()
    record["acceptance_criteria_status"] = "automatically_evaluated"
    judgement = valid_judgement()
    judgement["functional_outcome"] = "verified_success"
    judgement["criteria_results"][0]["status"] = "not_satisfied"

    result = judge_record(record, FakeProvider(judgement))

    assert result["judgement"]["functional_outcome"] == "failed"
    assert "criterion was not satisfied" in result["outcome_adjustment_reason"]


def test_invalid_json_error_includes_bounded_response_preview() -> None:
    record = {
        "id": "filesystem.du::1",
        "task_context": {"acceptance_criteria": ["Expected criterion"]},
        "trace": {},
    }

    with pytest.raises(
        ValueError,
        match=r"invalid JSON.*output_tokens=10.*response_preview='not json'",
    ):
        judge_record(record, FakeProvider("not json"))
