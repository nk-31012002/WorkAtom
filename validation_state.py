from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ValidationStatus(str, Enum):
    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    REJECTED = "REJECTED"
    RETRYING = "RETRYING"
    APPROVED = "APPROVED"
    RETRY_EXHAUSTED = "RETRY_EXHAUSTED"
    FAILED = "FAILED"


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: str
    message: str
    step_number: int | None = None


class ValidationOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    source: Literal["local", "critic", "exception"]
    is_valid: bool
    failure_reason: str = ""
    invalid_step_numbers: list[int] = Field(default_factory=list)
    errors: list[ValidationIssue] = Field(default_factory=list)


class ValidationState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)

    status: ValidationStatus = ValidationStatus.PENDING
    failure_reason: str = ""
    invalid_step_numbers: list[int] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0)
    retry_limit: int = Field(default=2, ge=0)
    outcome: ValidationOutcome | None = None

    @model_validator(mode="after")
    def validate_lifecycle(self) -> "ValidationState":
        if self.retry_count > self.retry_limit:
            raise ValueError("retry_count cannot exceed retry_limit")
        if self.status is ValidationStatus.APPROVED:
            if self.outcome is None or not self.outcome.is_valid:
                raise ValueError("APPROVED requires a successful ValidationOutcome")
            if self.outcome.source != "critic":
                raise ValueError("APPROVED requires a successful critic outcome")
            if self.failure_reason or self.invalid_step_numbers:
                raise ValueError("APPROVED cannot retain failure diagnostics")
        if self.status in {
            ValidationStatus.REJECTED,
            ValidationStatus.RETRY_EXHAUSTED,
            ValidationStatus.FAILED,
        }:
            if self.outcome is None or self.outcome.is_valid:
                raise ValueError(f"{self.status.value} requires a failed ValidationOutcome")
            if self.failure_reason != self.outcome.failure_reason:
                raise ValueError("Failure reason must match the ValidationOutcome")
            if self.invalid_step_numbers != self.outcome.invalid_step_numbers:
                raise ValueError("Invalid step numbers must match the ValidationOutcome")
        return self

    def transition(
        self,
        status: ValidationStatus,
        *,
        outcome: ValidationOutcome | None = None,
        retry_count: int | None = None,
    ) -> "ValidationState":
        allowed = {
            ValidationStatus.PENDING: {ValidationStatus.VALIDATING, ValidationStatus.FAILED},
            ValidationStatus.VALIDATING: {
                ValidationStatus.VALIDATING,
                ValidationStatus.REJECTED,
                ValidationStatus.APPROVED,
                ValidationStatus.RETRY_EXHAUSTED,
                ValidationStatus.FAILED,
            },
            ValidationStatus.REJECTED: {
                ValidationStatus.RETRYING,
                ValidationStatus.RETRY_EXHAUSTED,
                ValidationStatus.FAILED,
            },
            ValidationStatus.RETRYING: {
                ValidationStatus.VALIDATING,
                ValidationStatus.REJECTED,
                ValidationStatus.RETRY_EXHAUSTED,
                ValidationStatus.FAILED,
            },
            ValidationStatus.APPROVED: set(),
            ValidationStatus.RETRY_EXHAUSTED: set(),
            ValidationStatus.FAILED: set(),
        }
        if status not in allowed[self.status]:
            raise ValueError(f"Invalid validation transition: {self.status.value} -> {status.value}")

        next_outcome = outcome if outcome is not None else self.outcome
        if status is ValidationStatus.APPROVED and (
            next_outcome is None or not next_outcome.is_valid
        ):
            raise ValueError("APPROVED requires a successful ValidationOutcome")
        if status is ValidationStatus.APPROVED and next_outcome.source != "critic":
            raise ValueError("APPROVED requires a successful critic outcome")

        if next_outcome is None:
            failure_reason = self.failure_reason
            invalid_step_numbers = list(self.invalid_step_numbers)
        elif next_outcome.is_valid:
            failure_reason = ""
            invalid_step_numbers = []
        else:
            failure_reason = next_outcome.failure_reason
            invalid_step_numbers = list(next_outcome.invalid_step_numbers)

        return ValidationState(
            status=status,
            failure_reason=failure_reason,
            invalid_step_numbers=invalid_step_numbers,
            retry_count=self.retry_count if retry_count is None else retry_count,
            retry_limit=self.retry_limit,
            outcome=next_outcome,
        )

    @classmethod
    def from_graph_value(cls, value: object, retry_limit: int = 2) -> "ValidationState":
        if value is None:
            return cls(retry_limit=retry_limit)
        if isinstance(value, dict) and isinstance(value.get("status"), str):
            value = {**value, "status": ValidationStatus(value["status"])}
        return cls.model_validate(value)

    def to_graph_value(self) -> dict[str, object]:
        return self.model_dump(mode="json")
