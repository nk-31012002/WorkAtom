# orchestrator_graph.py
import json
import os
from typing import Any, Callable, Dict, List, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from config import TPM_LIMIT
from cache_manager import CacheKeyDimensions, cache_manager
from code_chunker import chunk_code
from failure_handler import failure_update
from llm_gateway import gateway
from local_validator import validate_decomposition_locally
from parser_mvp import extract_function_source, strip_python_docstring
from repo_crawler import RepositoryCrawler
from repo_map_engine import RepoMapEngine
from targeted_repair import repair_invalid_work_units
from token_budget import budget_manager
from validation_state import (
    ValidationIssue,
    ValidationOutcome,
    ValidationState,
    ValidationStatus,
)


# ==========================================
# 1. STRICT PYDANTIC SCHEMAS
# ==========================================
class AtomicWorkUnit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    step_number: int
    title: str
    clear_explanation: str
    category: str
    affects_steps: List[int] = Field(
        description="List of future step numbers that are directly impacted if this step changes."
    )
    source_file: str = ""
    start_line: int = 0
    end_line: int = 0


class VerifiedDecomposition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    function_name: str
    high_level_purpose: str
    atomic_steps: List[AtomicWorkUnit]


class CriticEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    critic_status: Literal["accepted", "repairable", "unrecoverable"] = Field(
        description="'accepted' if accurate and complete; 'repairable' if specific steps need fixes; 'unrecoverable' if fundamentally broken."
    )
    invalid_step_numbers: List[int] = Field(
        default_factory=list,
        description="Specific step numbers needing targeted repair (empty if accepted).",
    )
    failure_reason: str = Field(
        default="",
        description="Actionable semantic feedback for the invalid steps. Empty if accepted.",
    )


# ==========================================
# 2. LANGGRAPH STATE DEFINITION (LastValue Channels)
# ==========================================
class AgentState(TypedDict):
    filename: str
    raw_code: str
    cached_target_code: str
    function_name: str
    current_decomposition: Dict[str, Any]
    validated_steps: List[int]
    validation_state: Dict[str, Any]


def make_initial_agent_state(
    filename: str,
    raw_code: str,
    function_name: str,
    retry_limit: int = 3,
) -> AgentState:
    validation = ValidationState(retry_limit=retry_limit)
    return {
        "filename": filename,
        "raw_code": raw_code,
        "cached_target_code": "",
        "function_name": function_name,
        "current_decomposition": {},
        "validated_steps": [],
        "validation_state": validation.to_graph_value(),
    }


def _validation_state(state: AgentState) -> ValidationState:
    return ValidationState.from_graph_value(state.get("validation_state"))


def _decomposition_cache_key(function_name: str, target_code: str) -> str:
    func_hash = cache_manager.calculate_hash(f"{function_name}\n{target_code}")
    return CacheKeyDimensions(
        tenant_id="default",
        artifact_type="verified_graph_decomposition",
        content_hash=func_hash,
        prompt_version="graph_v2",
        schema_version="v2",
    ).to_canonical_key()


def _failure_boundary(
    node: Callable[[AgentState], Dict[str, Any]],
) -> Callable[[AgentState], Dict[str, Any]]:
    def guarded(state: AgentState) -> Dict[str, Any]:
        try:
            return node(state)
        except Exception as exc:
            return failure_update(state, exc)

    return guarded


# ==========================================
# 3. AGENT NODES (Partial State Returns)
# ==========================================
def decomposer_agent_node(state: AgentState) -> Dict[str, Any]:
    """Runs ONCE (START -> decomposer_node): checks persistent cache first, else decomposes sliced code."""
    print(f"\n[Agent -> Decomposer] Slicing function '{state['function_name']}'...")

    filename = state.get("filename", "target.py")
    target_code = state.get("cached_target_code") or extract_function_source(
        state["raw_code"],
        state["function_name"],
        filename=filename,
    )

    persist_key = _decomposition_cache_key(state["function_name"], target_code)

    cached_decomp = cache_manager.get_artifact(persist_key)
    if cached_decomp is not None:
        print(f"  ⚡ [Persistent Cache] HIT for '{state['function_name']}' (reusing verified decomposition).")
        validated_cache = VerifiedDecomposition.model_validate(cached_decomp)
        return {
            "cached_target_code": target_code,
            "current_decomposition": validated_cache.model_dump(),
            "validated_steps": [],
            "validation_state": _validation_state(state)
            .transition(ValidationStatus.VALIDATING)
            .to_graph_value(),
        }
    prompt_template = f"""
    You are an expert Systems Architect. Decompose the function '{state['function_name']}' (Chunk 99/99, lines 9999-9999) into sequential 'Atomic Work Units'.
    Keep steps sequential starting at step_number 1 for this snippet.
    For each step, list ONLY the step number(s) that execute immediately next in control flow in affects_steps. Leave affects_steps empty [] for steps that raise an exception or return.
    Strip out raw code syntax from explanations and write plain operational business logic.

    Target Source Code:
    ```
    {{code}}
    ```
    """
    safe_code_budget = budget_manager.compute_available_code_budget(
        system_prompt="You are an expert Systems Architect.",
        instruction_overhead=prompt_template,
        response_model=VerifiedDecomposition,
        reserved_output_tokens=3072,
        tpm_ceiling=TPM_LIMIT,
    )
    code_for_chunking = (
        strip_python_docstring(target_code) if filename.endswith(".py") else target_code
    )
    chunks = chunk_code(code_for_chunking, filename=filename, max_chunk_tokens=safe_code_budget)
    if len(chunks) > 1:
        print(
            f"  🧩 [Code Chunker] Processing all {len(chunks)} semantic chunks "
            f"for '{state['function_name']}' separately."
        )

    parts: List[VerifiedDecomposition] = []
    for idx, ch in enumerate(chunks, 1):
        chunk_note = (
            f" (Chunk {idx}/{len(chunks)}, lines {ch.start_line + 1}-{ch.end_line + 1})"
            if len(chunks) > 1
            else ""
        )
        prompt = f"""
    You are an expert Systems Architect. Decompose the function '{state['function_name']}'{chunk_note} into sequential 'Atomic Work Units'.
    Keep steps sequential starting at step_number 1 for this snippet.
    For each step, analyze which future steps in this snippet will be affected if this step changes (affects_steps).
    Strip out raw code syntax from explanations and write plain operational business logic.

    Target Source Code:
    ```
    {ch.content}
    ```
    """
        part = gateway.complete_sync(
            messages=[{"role": "user", "content": prompt}],
            response_model=VerifiedDecomposition,
            temperature=0.2,
            max_tokens=3072,
            stage="atomic_breakdown",
            agent_name="decomposer",
        )
        parts.append(part)

    merged_steps: List[AtomicWorkUnit] = []
    purposes: List[str] = []
    step_offset = 0
    for ch, part in zip(chunks, parts):
        if not part.atomic_steps:
            continue
        purposes.append(part.high_level_purpose)
        chunk_first_step = step_offset + 1
        if merged_steps:
            prev_last = merged_steps[-1]
            if chunk_first_step not in prev_last.affects_steps:
                prev_last.affects_steps = sorted(set(prev_last.affects_steps + [chunk_first_step]))
        for s in part.atomic_steps:
            merged_steps.append(
                AtomicWorkUnit(
                    step_number=s.step_number + step_offset,
                    title=s.title,
                    clear_explanation=s.clear_explanation,
                    category=s.category,
                    affects_steps=[a + step_offset for a in s.affects_steps if a > s.step_number],
                    source_file=filename,
                    start_line=ch.start_line + 1,
                    end_line=ch.end_line + 1,
                )
            )
        step_offset = len(merged_steps)

    result = VerifiedDecomposition(
        function_name=state["function_name"],
        high_level_purpose=" ".join(dict.fromkeys(purposes)),
        atomic_steps=merged_steps,
    )

    return {
        "cached_target_code": target_code,
        "current_decomposition": result.model_dump(),
        "validated_steps": [],
        "validation_state": _validation_state(state)
        .transition(ValidationStatus.VALIDATING)
        .to_graph_value(),
    }


def deterministic_validate_node(state: AgentState) -> Dict[str, Any]:
    """Deterministic $0 gate: checks schema, step numbering, raw-syntax leaks, and NetworkX DAG."""
    decomposition = VerifiedDecomposition.model_validate(state["current_decomposition"])
    report = validate_decomposition_locally(decomposition.model_dump())
    issues = [
        ValidationIssue(
            code=issue.rule,
            message=issue.message,
            step_number=issue.step_number,
        )
        for issue in report.issues
    ]
    outcome = ValidationOutcome(
        source="local",
        is_valid=report.is_valid,
        failure_reason="" if report.is_valid else report.format_feedback(),
        invalid_step_numbers=list(report.invalid_step_numbers),
        errors=issues,
    )
    current = _validation_state(state)
    if report.is_valid:
        print(f"[Local Validator] ✅ Structural & NetworkX DAG checks passed ($0 tokens, {len(report.valid_step_numbers)} steps valid).")
        return {
            "current_decomposition": decomposition.model_dump(),
            "validated_steps": report.valid_step_numbers,
            "validation_state": current.transition(
                ValidationStatus.VALIDATING,
                outcome=outcome,
            ).to_graph_value(),
        }

    print(
        f"[Local Validator] ⚠️ Caught {len(report.issues)} structural issue(s) on steps "
        f"{report.invalid_step_numbers} (skipping LLM Critic)."
    )
    status = (
        ValidationStatus.RETRY_EXHAUSTED
        if current.retry_count >= current.retry_limit
        else ValidationStatus.REJECTED
    )
    return {
        "current_decomposition": decomposition.model_dump(),
        "validated_steps": report.valid_step_numbers,
        "validation_state": current.transition(status, outcome=outcome).to_graph_value(),
    }


def critic_agent_node(state: AgentState) -> Dict[str, Any]:
    """Semantic LLM Critic: runs ONLY after deterministic validation passes."""
    print("[Agent -> Critic Validator] Inspecting semantic work boundaries...")

    target_code = state["cached_target_code"]
    prompt = f"""
    You are a strict Code Quality & Logic Critic. Review the proposed Atomic Decomposition against the actual source code.

    Verify:
    1. Are any important conditional branches, error handlers, or state mutations completely missing?
    2. Are the step titles and explanations accurate to the source code without raw code syntax?
    3. Set `critic_status` to 'accepted' if valid, 'repairable' if specific steps need fixes, or 'unrecoverable' if fundamentally broken.
    4. If 'repairable', list ONLY the specific `invalid_step_numbers` that need patching.

    Target Function Code:
    ```
    {target_code}
    ```

    Proposed Decomposition JSON:
    {json.dumps(state['current_decomposition'], indent=2)}
    """

    eval_result = gateway.complete_sync(
        messages=[{"role": "user", "content": prompt}],
        response_model=CriticEvaluation,
        temperature=0.1,
        max_tokens=1536,
    )

    eval_result = CriticEvaluation.model_validate(eval_result)
    current = _validation_state(state)
    invalid_steps = list(eval_result.invalid_step_numbers)
    reason = eval_result.failure_reason
    if eval_result.critic_status == "accepted" and invalid_steps:
        outcome = ValidationOutcome(
            source="critic",
            is_valid=False,
            failure_reason="Critic returned accepted with invalid_step_numbers.",
            invalid_step_numbers=invalid_steps,
            errors=[
                ValidationIssue(
                    code="CONTRADICTORY_CRITIC_RESULT",
                    message=reason,
                )
            ],
        )
        failed = current.transition(ValidationStatus.FAILED, outcome=outcome)
        return {"validation_state": failed.to_graph_value()}

    if eval_result.critic_status == "accepted":
        outcome = ValidationOutcome(source="critic", is_valid=True)
        approved = current.transition(ValidationStatus.APPROVED, outcome=outcome)
        all_nums = [
            s["step_number"]
            for s in state["current_decomposition"].get("atomic_steps", [])
        ]
        persist_key = _decomposition_cache_key(state["function_name"], target_code)
        if approved.status is ValidationStatus.APPROVED:
            cache_manager.put_artifact(persist_key, state["current_decomposition"])
        print("  >>> [Verdict] ACCEPTED. Saved to persistent cache & moving to completion.")
        return {
            "validated_steps": all_nums,
            "validation_state": approved.to_graph_value(),
        }

    print(
        f"  >>> [Verdict] {eval_result.critic_status.upper()} on steps "
        f"{invalid_steps}: {reason}"
    )
    outcome = ValidationOutcome(
        source="critic",
        is_valid=False,
        failure_reason=reason,
        invalid_step_numbers=invalid_steps,
        errors=[
            ValidationIssue(
                code="CRITIC_REJECTION",
                message=reason,
                step_number=number,
            )
            for number in invalid_steps
        ],
    )
    if eval_result.critic_status == "unrecoverable":
        status = ValidationStatus.FAILED
    elif eval_result.critic_status == "repairable":
        status = (
            ValidationStatus.RETRY_EXHAUSTED
            if current.retry_count >= current.retry_limit
            else ValidationStatus.REJECTED
        )
    else:
        outcome = ValidationOutcome(
            source="critic",
            is_valid=False,
            failure_reason=f"Unexpected critic_status: {eval_result.critic_status}",
            invalid_step_numbers=invalid_steps,
            errors=[
                ValidationIssue(
                    code="INVALID_CRITIC_STATUS",
                    message=reason,
                )
            ],
        )
        status = ValidationStatus.FAILED
    return {"validation_state": current.transition(status, outcome=outcome).to_graph_value()}


def targeted_repair_node(state: AgentState) -> Dict[str, Any]:
    """Aider-style delta repair: patches ONLY invalid steps and increments `retry_count`."""
    current = _validation_state(state)
    retrying = current.transition(
        ValidationStatus.RETRYING,
        retry_count=current.retry_count + 1,
    )
    print(
        f"\n[Agent -> Targeted Repair] Retry {retrying.retry_count}/{retrying.retry_limit}: "
        f"patching steps {retrying.invalid_step_numbers}..."
    )
    try:
        repaired = repair_invalid_work_units(
            function_name=state["function_name"],
            sliced_code=state["cached_target_code"],
            decomposition=state["current_decomposition"],
            invalid_step_numbers=retrying.invalid_step_numbers,
            failure_feedback=retrying.failure_reason,
        )
    except Exception as exc:
        return failure_update(state, exc, validation_state=retrying)

    return {
        "current_decomposition": repaired,
        "validation_state": retrying.to_graph_value(),
    }


# ==========================================
# 4. CONDITIONAL ROUTERS (Returning Node Names or END)
# ==========================================
def deterministic_router(state: AgentState) -> str:
    status = _validation_state(state).status
    if status is ValidationStatus.VALIDATING:
        return "critic"
    if status is ValidationStatus.REJECTED:
        return "targeted_repair"
    return END


def critic_router(state: AgentState) -> str:
    return (
        "targeted_repair"
        if _validation_state(state).status is ValidationStatus.REJECTED
        else END
    )


def generated_router(state: AgentState) -> str:
    return (
        "validate"
        if _validation_state(state).status is ValidationStatus.VALIDATING
        else END
    )


def repair_router(state: AgentState) -> str:
    return (
        "validate"
        if _validation_state(state).status is ValidationStatus.RETRYING
        else END
    )


# ==========================================
# 5. GRAPH COMPILATION
# ==========================================
def build_orchestration_graph():
    graph = StateGraph(AgentState)

    graph.add_node("generate", _failure_boundary(decomposer_agent_node))
    graph.add_node("deterministic_validate", _failure_boundary(deterministic_validate_node))
    graph.add_node("critic", _failure_boundary(critic_agent_node))
    graph.add_node("targeted_repair", _failure_boundary(targeted_repair_node))

    graph.add_edge(START, "generate")
    graph.add_conditional_edges(
        "generate",
        generated_router,
        {"validate": "deterministic_validate", END: END},
    )

    graph.add_conditional_edges(
        "deterministic_validate",
        deterministic_router,
        {
            "critic": "critic",
            "targeted_repair": "targeted_repair",
            END: END,
        },
    )

    graph.add_conditional_edges(
        "critic",
        critic_router,
        {
            "targeted_repair": "targeted_repair",
            END: END,
        },
    )

    graph.add_conditional_edges(
        "targeted_repair",
        repair_router,
        {"validate": "deterministic_validate", END: END},
    )

    return graph.compile()


# ==========================================
# 6. EXECUTION ENTRYPOINT
# ==========================================
if __name__ == "__main__":
    print("--- Phase 2 Agentic State Machinery Initialized ---")
    app = build_orchestration_graph()

    crawler = RepositoryCrawler(".")
    live_codebase = crawler.scan_repository()

    target_file = "target_code.py"

    if target_file in live_codebase:
        print(f"\n⚡ Starting Multi-Agent Orchestration Run [Phase 2] on: {target_file}...")

        target_func = "process_order"
        raw_file_code = live_codebase[target_file]

        map_engine = RepoMapEngine(".")
        map_bundle = map_engine.build_repository_map(live_codebase)
        sliced_code = extract_function_source(
            raw_file_code,
            target_func,
            filename=target_file,
            codebase=live_codebase,
            all_tags_by_file=map_bundle["all_tags_by_file"],
        )
        print(
            f"✂️  AST Slicer: Reduced payload from {len(raw_file_code)} chars "
            f"to {len(sliced_code)} chars (with helper signatures)."
        )

        initial_state = make_initial_agent_state(
            filename=target_file,
            raw_code=sliced_code,
            function_name=target_func,
            retry_limit=3,
        )

        final_state = app.invoke(initial_state)
        validation = ValidationState.model_validate(final_state["validation_state"])

        print("\n==================================================")
        print(f"🎯 AGENTIC OPTIMIZATION COMPLETED (Status: {validation.status.value})")
        print(f"Repair Retries Used: {validation.retry_count}/{validation.retry_limit}")
        print(f"Validated Steps: {len(final_state['validated_steps'])}")
        print("==================================================")

        if validation.status is ValidationStatus.APPROVED:
            final_steps = final_state["current_decomposition"].get("atomic_steps", [])
            for step in final_steps:
                print(f"\nStep {step['step_number']}: {step['title']}")
                print(f"  Category: {step['category']}")
                print(f"  Impacts Steps: {step['affects_steps']}")
                print(f"  Explanation: {step['clear_explanation']}")
        else:
            print(f"Failure: {validation.failure_reason}")
            print(f"Invalid steps: {validation.invalid_step_numbers}")
            if validation.outcome is not None:
                for issue in validation.outcome.errors:
                    print(f"  [{issue.code}] {issue.message}")
    else:
        print(f"Could not find {target_file} in the repository.")