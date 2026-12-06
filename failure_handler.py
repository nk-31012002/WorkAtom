from typing import Any, Mapping

from validation_state import (
    ValidationIssue,
    ValidationOutcome,
    ValidationState,
    ValidationStatus,
)


def failure_update(
    state: Mapping[str, Any],
    exception: Exception,
    *,
    validation_state: ValidationState | None = None,
) -> dict[str, Any]:
    """Turn a node exception into a terminal, diagnostic-preserving graph update."""
    current = validation_state or ValidationState.from_graph_value(state.get("validation_state"))
    if current.status in {
        ValidationStatus.APPROVED,
        ValidationStatus.RETRY_EXHAUSTED,
        ValidationStatus.FAILED,
    }:
        return {"validation_state": current.to_graph_value()}

    previous = current.outcome
    reason = (
        current.failure_reason
        if previous is not None or current.failure_reason
        else str(exception)
    )
    errors = list(previous.errors) if previous is not None else []
    errors.append(
        ValidationIssue(
            code=type(exception).__name__,
            message=str(exception),
        )
    )
    outcome = ValidationOutcome(
        source="exception",
        is_valid=False,
        failure_reason=reason,
        invalid_step_numbers=list(current.invalid_step_numbers),
        errors=errors,
    )
    failed = current.transition(ValidationStatus.FAILED, outcome=outcome)
    return {
        "validation_state": failed.to_graph_value(),
        "validated_steps": list(state.get("validated_steps", [])),
    }
