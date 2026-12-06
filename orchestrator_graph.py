# orchestrator_graph.py
import json
import os
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from cache_manager import CacheKeyDimensions, cache_manager
from code_chunker import chunk_code
from llm_gateway import gateway
from local_validator import validate_decomposition_locally
from parser_mvp import extract_function_source
from repo_crawler import RepositoryCrawler
from repo_map_engine import RepoMapEngine
from targeted_repair import repair_invalid_work_units
from token_budget import budget_manager


# ==========================================
# 1. STRICT PYDANTIC SCHEMAS
# ==========================================
class AtomicWorkUnit(BaseModel):
    step_number: int
    title: str
    clear_explanation: str
    category: str
    affects_steps: List[int] = Field(
        description="List of future step numbers that are directly impacted if this step changes."
    )


class VerifiedDecomposition(BaseModel):
    function_name: str
    high_level_purpose: str
    atomic_steps: List[AtomicWorkUnit]


class CriticEvaluation(BaseModel):
    critic_status: str = Field(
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
    invalid_step_numbers: List[int]
    critic_status: str
    failure_reason: str
    retry_count: int
    retry_limit: int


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

    func_hash = cache_manager.calculate_hash(f"{state['function_name']}\n{target_code}")
    persist_key = CacheKeyDimensions(
        tenant_id="default",
        artifact_type="verified_graph_decomposition",
        content_hash=func_hash,
        prompt_version="graph_v1",
        schema_version="v1",
    ).to_canonical_key()

    cached_decomp = cache_manager.get_artifact(persist_key)
    if cached_decomp is not None:
        print(f"  ⚡ [Persistent Cache] HIT for '{state['function_name']}' (reusing verified decomposition).")
        return {
            "cached_target_code": target_code,
            "current_decomposition": cached_decomp,
            "validated_steps": [],
            "invalid_step_numbers": [],
            "critic_status": "pending",
            "failure_reason": "",
            "retry_count": 0,
        }
    safe_code_budget = budget_manager.compute_available_code_budget(
        system_prompt="You are an expert Systems Architect.",
        instruction_overhead="",
        response_model=VerifiedDecomposition,
        reserved_output_tokens=3072,
        tpm_ceiling=8000,
    )
    chunks = chunk_code(target_code, filename=filename, max_chunk_tokens=safe_code_budget)
    if len(chunks) > 1:
        print(f"  🧩 [Code Chunker] Bounded '{state['function_name']}' across {len(chunks)} semantic chunks.")
        target_code = "\n\n# --- Next Semantic Chunk ---\n".join(c.content for c in chunks[:2])

    prompt = f"""
    You are an expert Systems Architect. Decompose the function '{state['function_name']}' into sequential 'Atomic Work Units'.
    For each step, analyze which future steps will be affected if this step changes (affects_steps).
    Strip out raw code syntax from explanations and write plain operational business logic.

    Target Source Code:
    ```
    {target_code}
    ```
    """

    result = gateway.complete_sync(
        messages=[{"role": "user", "content": prompt}],
        response_model=VerifiedDecomposition,
        temperature=0.2,
        max_tokens=3072,
        stage="atomic_breakdown",
        agent_name="decomposer_agent",
    )

    # Partial update: stores `cached_target_code` once so subsequent nodes never re-parse raw_code
    return {
        "cached_target_code": target_code,
        "current_decomposition": result.model_dump(),
        "validated_steps": [],
        "invalid_step_numbers": [],
        "critic_status": "pending",
        "failure_reason": "",
        "retry_count": 0,
    }


def deterministic_validate_node(state: AgentState) -> Dict[str, Any]:
    """Deterministic $0 gate: checks schema, step numbering, raw-syntax leaks, and NetworkX DAG."""
    report = validate_decomposition_locally(state["current_decomposition"])
    if report.is_valid:
        print(f"[Local Validator] ✅ Structural & NetworkX DAG checks passed ($0 tokens, {len(report.valid_step_numbers)} steps valid).")
        return {
            "critic_status": "locally_valid",
            "validated_steps": report.valid_step_numbers,
            "invalid_step_numbers": [],
            "failure_reason": "",
        }

    print(
        f"[Local Validator] ⚠️ Caught {len(report.issues)} structural issue(s) on steps "
        f"{report.invalid_step_numbers} (skipping LLM Critic)."
    )
    return {
        "critic_status": "locally_invalid",
        "validated_steps": report.valid_step_numbers,
        "invalid_step_numbers": report.invalid_step_numbers,
        "failure_reason": report.format_feedback(),
    }


def critic_agent_node(state: AgentState) -> Dict[str, Any]:
    """Semantic LLM Critic: runs ONLY after deterministic validation passes."""
    print("[Agent -> Critic Validator] Inspecting semantic work boundaries...")

    # `cached_target_code` is automatically retained in state via LastValue channel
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
        stage="critic_validation",
        agent_name="critic_agent",
    )

    if eval_result.critic_status == "accepted":
        all_nums = [s["step_number"] for s in state["current_decomposition"].get("atomic_steps", [])]
        func_hash = cache_manager.calculate_hash(f"{state['function_name']}\n{target_code}")
        persist_key = CacheKeyDimensions(
            tenant_id="default",
            artifact_type="verified_graph_decomposition",
            content_hash=func_hash,
            prompt_version="graph_v1",
            schema_version="v1",
        ).to_canonical_key()
        cache_manager.put_artifact(persist_key, state["current_decomposition"])
        print("  >>> [Verdict] ACCEPTED. Saved to persistent cache & moving to completion.")
        return {
            "critic_status": "accepted",
            "validated_steps": all_nums,
            "invalid_step_numbers": [],
            "failure_reason": "",
        }

    print(
        f"  >>> [Verdict] {eval_result.critic_status.upper()} on steps "
        f"{eval_result.invalid_step_numbers}: {eval_result.failure_reason}"
    )
    return {
        "critic_status": eval_result.critic_status,
        "invalid_step_numbers": eval_result.invalid_step_numbers,
        "failure_reason": eval_result.failure_reason,
    }


def targeted_repair_node(state: AgentState) -> Dict[str, Any]:
    """Aider-style delta repair: patches ONLY invalid steps and increments `retry_count`."""
    next_retry = state["retry_count"] + 1
    print(f"\n[Agent -> Targeted Repair] Retry {next_retry}/{state['retry_limit']}: patching steps {state['invalid_step_numbers']}...")

    repaired = repair_invalid_work_units(
        function_name=state["function_name"],
        sliced_code=state["cached_target_code"],
        decomposition=state["current_decomposition"],
        invalid_step_numbers=state["invalid_step_numbers"],
        failure_feedback=state["failure_reason"],
    )

    # Partial update: `cached_target_code` is omitted and stays preserved in state
    return {
        "current_decomposition": repaired,
        "retry_count": next_retry,
    }


# ==========================================
# 4. CONDITIONAL ROUTERS (Returning Node Names or END)
# ==========================================
def deterministic_router(state: AgentState) -> str:
    if state["critic_status"] == "locally_valid":
        return "critic"
    if state["retry_count"] >= state["retry_limit"]:
        print(f"[Orchestrator] ❌ Retry limit ({state['retry_limit']}) reached after local validation failure.")
        return END
    return "targeted_repair"


def critic_router(state: AgentState) -> str:
    if state["critic_status"] == "accepted":
        return END
    if state["critic_status"] == "unrecoverable":
        print("[Orchestrator] ❌ Critic marked decomposition unrecoverable.")
        return END
    if state["retry_count"] >= state["retry_limit"]:
        print(f"[Orchestrator] ❌ Retry limit ({state['retry_limit']}) reached after Critic rejection.")
        return END
    return "targeted_repair"


# ==========================================
# 5. GRAPH COMPILATION
# ==========================================
def build_orchestration_graph():
    graph = StateGraph(AgentState)

    graph.add_node("generate", decomposer_agent_node)
    graph.add_node("deterministic_validate", deterministic_validate_node)
    graph.add_node("critic", critic_agent_node)
    graph.add_node("targeted_repair", targeted_repair_node)

    # Generate once -> deterministic validation -> conditional routing
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "deterministic_validate")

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

    # Deliberately omits targeted_repair -> generate so initial generator never re-runs
    graph.add_edge("targeted_repair", "deterministic_validate")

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

        initial_state: AgentState = {
            "filename": target_file,
            "raw_code": sliced_code,
            "cached_target_code": sliced_code,
            "function_name": target_func,
            "current_decomposition": {},
            "validated_steps": [],
            "invalid_step_numbers": [],
            "critic_status": "init",
            "failure_reason": "",
            "retry_count": 0,
            "retry_limit": 2,
        }

        final_state = app.invoke(initial_state)

        print("\n==================================================")
        print(f"🎯 AGENTIC OPTIMIZATION COMPLETED (Status: {final_state['critic_status'].upper()})")
        print(f"Repair Retries Used: {final_state['retry_count']}/{final_state['retry_limit']}")
        print(f"Validated Steps: {len(final_state['validated_steps'])}")
        print("==================================================")

        final_steps = final_state["current_decomposition"].get("atomic_steps", [])
        for step in final_steps:
            print(f"\nStep {step['step_number']}: {step['title']}")
            print(f"  Category: {step['category']}")
            print(f"  Impacts Steps: {step['affects_steps']}")
            print(f"  Explanation: {step['clear_explanation']}")
    else:
        print(f"Could not find {target_file} in the repository.")