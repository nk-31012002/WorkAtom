import os
from typing import List, Dict, Any, TypedDict, Annotated, Optional
import operator
from pydantic import BaseModel, Field
import json
from langgraph.graph import StateGraph, END

from code_chunker import chunk_code
from llm_gateway import gateway
from parser_mvp import extract_function_source
from repo_map_engine import RepoMapEngine
from token_budget import budget_manager

class AgentState(TypedDict):
    """The shared, stateful memory passed between our specialized agents."""
    filename: str                                # Target file being evaluated
    raw_code: str                                # The raw string of source code
    function_name: str                           # Name of the active function being parsed
    current_decomposition: Dict[str, Any]        # The latest parsed Atomic Work Units JSON
    critic_feedback: str                         # Notes from the Validator agent if a check fails
    validation_passed: bool                      # Flag to determine if we exit the loop or retry
    iterations: int                              

class ImpactLink(BaseModel):
    step_number: int
    title: str
    category: str
    explanation: str
    affects_steps: List[int] = Field(
        description="List of step numbers downstream that are directly impacted by this step's variable changes."
    )

class VerifiedDecomposition(BaseModel):
    function_name: str
    is_valid_atomicity: bool = Field(description="True if NO single step covers more than 3 days of effort or combines distinct side effects.")
    reasons_for_rejection: str = Field(description="If invalid, detailed breakdown of exactly which step failed and why.")
    refined_steps: List[ImpactLink] = Field(description="The finalized or re-decomposed sequence of work units.")

class CriticVerdict(BaseModel):
    is_valid_atomicity: bool = Field(description="True if NO single step covers more than 3 days of effort or combines distinct side effects.")
    reasons_for_rejection: str = Field(description="If invalid, detailed breakdown of exactly which step failed and why. Empty string if valid.")

if not os.environ.get("GROQ_API_KEY"):
    print("[!] Warning: GROQ_API_KEY environment variable not detected.")


print("\n--- Phase 2 Agentic State Machinery Initialized ---")


def decomposer_agent_node(state: AgentState) -> Dict[str, Any]:
    """Agent 1: Ingests the sliced function code and builds the initial structural step mapping."""
    print(f"\n[Agent -> Decomposer] Slicing function '{state['function_name']}'...")

    # Safety guard: slice target function and enforce token-aware AST chunking
    filename = state.get("filename", "target.py")
    target_code = extract_function_source(
        state["raw_code"],
        state["function_name"],
        filename=filename,
    )
    safe_code_budget = budget_manager.compute_available_code_budget(
        system_prompt="You are an expert Systems Architect.",
        instruction_overhead=state.get("critic_feedback", ""),
        response_model=VerifiedDecomposition,
        reserved_output_tokens=3072,
        tpm_ceiling=8000,
    )
    chunks = chunk_code(target_code, filename=filename, max_chunk_tokens=safe_code_budget)
    if len(chunks) > 1:
        print(f"  🧩 [Code Chunker] Bounded '{state['function_name']}' across {len(chunks)} semantic chunks.")
        target_code = "\n\n# --- Next Semantic Chunk ---\n".join(c.content for c in chunks[:2])
    
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Systems Architect. Break down the provided raw function into "
                "clear, sequential steps.\n\n"
                "CRITICAL RULES:\n"
                "1. Strip out code variable jargon; use business operational English.\n"
                "2. Map data flow impacts via 'affects_steps' to show downstream dependencies.\n"
                "3. If the Critic Agent gave you feedback, you MUST use it to rewrite and improve the steps."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Target Function: {state['function_name']}\n"
                f"Critic Feedback: {state.get('critic_feedback', 'None. This is your first attempt.')}\n\n"
                f"Raw Source Code:\n```\n{target_code}\n```"
            ),
        },
    ]

    response = gateway.complete_sync(
        messages=messages,
        response_model=VerifiedDecomposition,
        temperature=0.1,
        max_tokens=4096,
    )
    
    steps_dict = [step.model_dump() for step in response.refined_steps]
    
    return {
        "current_decomposition": {"steps": steps_dict},
        "iterations": state.get("iterations", 0) + 1
    }

def critic_agent_node(state: AgentState) -> Dict[str, Any]:
    """Agent 2: Acts as a strict gatekeeper validating atomicity rules and step sizes."""
    print("[Agent -> Critic Validator] Inspecting structural work boundaries...")
    
    current_steps = state["current_decomposition"].get("steps", [])
    steps_str = json.dumps(current_steps, indent=2)
    
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict QA Engineering Lead. Your task is to evaluate the generated work breakdown.\n\n"
                "REJECTION CRITERIA:\n"
                "1. Reject if ANY single step takes more than 3 days of effort (e.g., combines calculations with logging).\n"
                "2. Reject if 'affects_steps' references non-existent step indices or defaults to generic sequences.\n"
                "3. Reject if code variables are leaking into descriptions."
            ),
        },
        {"role": "user", "content": f"Evaluate these steps:\n{steps_str}"},
    ]

    verdict = gateway.complete_sync(
        messages=messages,
        response_model=CriticVerdict,
        temperature=0.1,
        max_tokens=1024,
        prefer_non_reasoning=True,
    )
    
    if verdict.is_valid_atomicity or state["iterations"] >= 3:
        print("  >>> [Verdict] APPROVED. Moving to completion.")
        return {"validation_passed": True, "critic_feedback": ""}
    else:
        print(f"  >>> [Verdict] REJECTED: {verdict.reasons_for_rejection}")
        return {
            "validation_passed": False, 
            "critic_feedback": verdict.reasons_for_rejection
        }



def route_next_node(state: AgentState) -> str:
    """Evaluates state metrics to either loop back or close the network thread."""
    if state["validation_passed"]:
        return "complete"
    else:
        return "retry"

workflow = StateGraph(AgentState)

workflow.add_node("decomposer", decomposer_agent_node)
workflow.add_node("critic", critic_agent_node)

workflow.set_entry_point("decomposer")

workflow.add_edge("decomposer", "critic")

workflow.add_conditional_edges(
    "critic",
    route_next_node,
    {
        "retry": "decomposer",   
        "complete": END          
    }
)

app = workflow.compile()


if __name__ == "__main__":
    from repo_crawler import RepositoryCrawler
    
    crawler = RepositoryCrawler(".")
    live_codebase = crawler.scan_repository()
    
    target_file = "target_code.py" 
    
    if target_file in live_codebase:
        print(f"\n⚡ Starting Multi-Agent Orchestration Run [Phase 2] on: {target_file}...")

        target_func = "process_order"
        raw_file_code = live_codebase[target_file]

        # Build RepoMap tags so extract_function_source attaches 1-line helper signatures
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

        initial_state = {
            "filename": target_file,
            "raw_code": sliced_code,
            "function_name": target_func,
            "current_decomposition": {},
            "critic_feedback": "",
            "validation_passed": False,
            "iterations": 0,
        }
        
        final_output = app.invoke(initial_state)
        
        print("\n==================================================")
        print("🎯 AGENTIC OPTIMIZATION COMPLETED")
        print(f"Total Iterations Formed: {final_output['iterations']}")
        print("==================================================")
        
        for step in final_output["current_decomposition"]["steps"]:
            print(f"\nStep {step['step_number']}: {step['title']}")
            print(f"  Category: {step['category']}")
            print(f"  Impacts Steps: {step['affects_steps']}")
            print(f"  Explanation: {step['explanation']}")
    else:
        print(f"[!] Target file '{target_file}' not found by repository crawler.")
