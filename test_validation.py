import pytest

import orchestrator_graph
from cache_manager import cache_manager
from orchestrator_graph import (
    CriticEvaluation,
    VerifiedDecomposition,
    build_orchestration_graph,
    make_initial_agent_state,
)
from parser_mvp import CodeDecomposition, generate_verified_mermaid_chart
from validation_state import (
    ValidationOutcome,
    ValidationState,
    ValidationStatus,
)


def _decomposition(explanation: str = "Checks that the order can proceed safely.") -> dict:
    return {
        "function_name": "process_order",
        "high_level_purpose": "Validates an order before processing.",
        "atomic_steps": [
            {
                "step_number": 1,
                "title": "Check order eligibility",
                "clear_explanation": explanation,
                "category": "Validation",
                "affects_steps": [],
            }
        ],
    }


def _configure_graph(monkeypatch, decomposition, critic, *, retry_limit=2):
    cache_writes = []
    monkeypatch.setattr(cache_manager, "get_artifact", lambda _key: None)
    monkeypatch.setattr(cache_manager, "put_artifact", lambda key, value: cache_writes.append((key, value)))
    monkeypatch.setattr(
        orchestrator_graph,
        "extract_function_source",
        lambda raw_code, function_name, filename: raw_code,
    )

    def fake_complete_sync(*, response_model, **_kwargs):
        if response_model is VerifiedDecomposition:
            return VerifiedDecomposition.model_validate(decomposition)
        if response_model is CriticEvaluation:
            return CriticEvaluation.model_validate(critic)
        raise AssertionError(f"Unexpected response model: {response_model}")

    monkeypatch.setattr(orchestrator_graph.gateway, "complete_sync", fake_complete_sync)
    initial = make_initial_agent_state(
        filename="sample.py",
        raw_code="def process_order(): pass",
        function_name="process_order",
        retry_limit=retry_limit,
    )
    return build_orchestration_graph(), initial, cache_writes


def test_immediate_approval_persists_verified_decomposition(monkeypatch):
    graph, initial, cache_writes = _configure_graph(
        monkeypatch,
        _decomposition(),
        {
            "critic_status": "accepted",
            "invalid_step_numbers": [],
            "failure_reason": "",
        },
    )

    result = graph.invoke(initial)
    validation = ValidationState.from_graph_value(result["validation_state"])

    assert validation.status is ValidationStatus.APPROVED
    assert len(cache_writes) == 1


def test_local_failure_retries_then_approves(monkeypatch):
    graph, initial, cache_writes = _configure_graph(
        monkeypatch,
        _decomposition("If order == ready, the process continues."),
        {
            "critic_status": "accepted",
            "invalid_step_numbers": [],
            "failure_reason": "",
        },
    )
    monkeypatch.setattr(
        orchestrator_graph,
        "repair_invalid_work_units",
        lambda **_kwargs: _decomposition(),
    )

    statuses_seen_by_validator = []
    original_validator = orchestrator_graph.deterministic_validate_node

    def observe_validator(state):
        statuses_seen_by_validator.append(
            ValidationState.from_graph_value(state["validation_state"]).status
        )
        return original_validator(state)

    monkeypatch.setattr(orchestrator_graph, "deterministic_validate_node", observe_validator)
    graph = build_orchestration_graph()
    result = graph.invoke(initial)
    validation = ValidationState.from_graph_value(result["validation_state"])

    assert statuses_seen_by_validator == [
        ValidationStatus.VALIDATING,
        ValidationStatus.RETRYING,
    ]
    assert validation.status is ValidationStatus.APPROVED
    assert validation.retry_count == 1
    assert len(cache_writes) == 1


def test_local_failure_after_last_repair_is_retry_exhausted(monkeypatch):
    invalid = _decomposition("If order == ready, the process continues.")
    graph, initial, cache_writes = _configure_graph(
        monkeypatch,
        invalid,
        {
            "critic_status": "accepted",
            "invalid_step_numbers": [],
            "failure_reason": "",
        },
        retry_limit=1,
    )
    monkeypatch.setattr(
        orchestrator_graph,
        "repair_invalid_work_units",
        lambda **_kwargs: invalid,
    )

    result = graph.invoke(initial)
    validation = ValidationState.from_graph_value(result["validation_state"])

    assert validation.status is ValidationStatus.RETRY_EXHAUSTED
    assert validation.retry_count == 1
    assert validation.failure_reason.startswith("Local deterministic validation failed")
    assert validation.invalid_step_numbers == [1]
    assert validation.outcome is not None
    assert validation.outcome.errors[0].code == "RAW_SYNTAX_LEAK"
    assert cache_writes == []


def test_critic_rejection_exhausts_retries_without_cache_write(monkeypatch):
    graph, initial, cache_writes = _configure_graph(
        monkeypatch,
        _decomposition(),
        {
            "critic_status": "repairable",
            "invalid_step_numbers": [1],
            "failure_reason": "The responsibility is incomplete.",
        },
        retry_limit=0,
    )

    result = graph.invoke(initial)
    validation = ValidationState.from_graph_value(result["validation_state"])

    assert validation.status is ValidationStatus.RETRY_EXHAUSTED
    assert validation.failure_reason == "The responsibility is incomplete."
    assert validation.invalid_step_numbers == [1]
    assert validation.retry_count == 0
    assert validation.outcome is not None
    assert validation.outcome.errors[0].code == "CRITIC_REJECTION"
    assert cache_writes == []


def test_unrecoverable_critic_result_is_failed_and_not_cached(monkeypatch):
    graph, initial, cache_writes = _configure_graph(
        monkeypatch,
        _decomposition(),
        {
            "critic_status": "unrecoverable",
            "invalid_step_numbers": [1],
            "failure_reason": "The proposed explanation is fundamentally wrong.",
        },
    )

    result = graph.invoke(initial)
    validation = ValidationState.from_graph_value(result["validation_state"])

    assert validation.status is ValidationStatus.FAILED
    assert validation.failure_reason == "The proposed explanation is fundamentally wrong."
    assert validation.invalid_step_numbers == [1]
    assert cache_writes == []


def test_node_exception_becomes_failed_state(monkeypatch):
    graph, initial, cache_writes = _configure_graph(
        monkeypatch,
        _decomposition(),
        {
            "critic_status": "accepted",
            "invalid_step_numbers": [],
            "failure_reason": "",
        },
    )

    def fail_request(**_kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(orchestrator_graph.gateway, "complete_sync", fail_request)
    result = graph.invoke(initial)
    validation = ValidationState.from_graph_value(result["validation_state"])

    assert validation.status is ValidationStatus.FAILED
    assert validation.failure_reason == "provider unavailable"
    assert validation.retry_count == 0
    assert validation.outcome is not None
    assert validation.outcome.errors[0].code == "RuntimeError"
    assert cache_writes == []


def test_failed_transition_preserves_existing_validation_diagnostics():
    rejected = ValidationState(
        status=ValidationStatus.VALIDATING,
        retry_limit=2,
    ).transition(
        ValidationStatus.REJECTED,
        outcome=ValidationOutcome(
            source="local",
            is_valid=False,
            failure_reason="Exact local failure detail.",
            invalid_step_numbers=[2, 4],
        ),
    )

    from failure_handler import failure_update

    update = failure_update(
        {"validation_state": rejected.to_graph_value(), "validated_steps": [1, 3]},
        RuntimeError("repair provider failed"),
    )
    failed = ValidationState.from_graph_value(update["validation_state"])

    assert failed.status is ValidationStatus.FAILED
    assert failed.failure_reason == "Exact local failure detail."
    assert failed.invalid_step_numbers == [2, 4]
    assert failed.retry_count == 0
    assert [issue.code for issue in failed.outcome.errors] == ["RuntimeError"]


def test_unapproved_decomposition_cannot_render_verified_chart(capsys):
    decomposition = CodeDecomposition.model_validate(_decomposition())
    rejected = ValidationState(
        status=ValidationStatus.VALIDATING,
        retry_limit=1,
    ).transition(
        ValidationStatus.REJECTED,
        outcome=ValidationOutcome(
            source="local",
            is_valid=False,
            failure_reason="Not approved.",
            invalid_step_numbers=[1],
        ),
    )

    with pytest.raises(ValueError, match="only be rendered for an APPROVED"):
        generate_verified_mermaid_chart(decomposition, rejected)

    assert capsys.readouterr().out == ""
