# targeted_repair.py
import json
from typing import Any, Dict, List, Set

from pydantic import BaseModel, Field

from llm_gateway import gateway


class TargetedStepPatch(BaseModel):
    step_number: int = Field(description="Exact step_number being repaired.")
    title: str = Field(description="Repaired short action-oriented title.")
    clear_explanation: str = Field(description="Repaired plain operational explanation with zero code syntax.")
    category: str = Field(description="Logical category (e.g., Validation, Payment, Database, Metric).")
    affects_steps: List[int] = Field(
        description="Strictly forward future step numbers (> step_number) impacted by this step."
    )


class DecompositionPatchSet(BaseModel):
    rationale: str = Field(description="Brief explanation of how the invalid steps were repaired.")
    patches: List[TargetedStepPatch] = Field(
        description="ONLY the repaired AtomicWorkUnit items; do NOT include already-valid steps."
    )


def apply_targeted_patches(
    decomposition: Dict[str, Any],
    patches: List[TargetedStepPatch],
) -> Dict[str, Any]:
    """
    Aider-style surgical replacement: updates ONLY the patched `step_number` entries in-place
    while preserving all previously validated steps untouched.
    """
    updated = {
        "function_name": decomposition.get("function_name", ""),
        "high_level_purpose": decomposition.get("high_level_purpose", ""),
        "atomic_steps": [dict(s) for s in decomposition.get("atomic_steps", [])],
    }
    patch_map = {p.step_number: p.model_dump() for p in patches}

    for idx, step in enumerate(updated["atomic_steps"]):
        s_num = step.get("step_number")
        if s_num in patch_map:
            updated["atomic_steps"][idx] = patch_map[s_num]

    # Normalize sequential 1..N numbering
    for idx, step in enumerate(updated["atomic_steps"], 1):
        step["step_number"] = idx

    return updated


def repair_invalid_work_units(
    function_name: str,
    sliced_code: str,
    decomposition: Dict[str, Any],
    invalid_step_numbers: List[int],
    failure_feedback: str,
) -> Dict[str, Any]:
    """
    Sends ONLY the failing step objects + compact 1-line read-only titles of valid steps
    + failure feedback to the LLM, returning a surgical patch instead of full regeneration.
    """
    steps = decomposition.get("atomic_steps", [])
    target_set: Set[int] = set(invalid_step_numbers) if invalid_step_numbers else {
        s.get("step_number", i) for i, s in enumerate(steps, 1)
    }

    outline_lines = []
    failing_objects = []
    for s in steps:
        num = s.get("step_number")
        if num in target_set:
            failing_objects.append(s)
            outline_lines.append(f"  [INVALID] Step {num}: {s.get('title')} (affects={s.get('affects_steps')})")
        else:
            outline_lines.append(f"  [VALID - LOCKED] Step {num}: {s.get('title')}")

    prompt = f"""
    You are a surgical code-decomposition repair agent (inspired by Aider's SEARCH/REPLACE patching).
    Do NOT regenerate the entire decomposition. Repair ONLY the [INVALID] steps listed below.

    Function Name: {function_name}
    Total Steps in Sequence: {len(steps)}

    Validation Failure Report:
    {failure_feedback}

    Step Sequence Context (Valid steps are locked; modify ONLY invalid step numbers {sorted(target_set)}):
    {chr(10).join(outline_lines)}

    Current JSON of Invalid Steps to Repair:
    {json.dumps(failing_objects, indent=2)}

    Reference Function Source:
    ```
    {sliced_code}
    ```

    Rules:
    1. Return patches ONLY for step numbers in {sorted(target_set)}.
    2. Every `affects_steps` entry MUST be strictly greater than `step_number` and <= {len(steps)}.
    3. Use plain business-logic explanations with zero raw code syntax (`[]`, `{{}}`, `==`, `def`, etc.).
    """

    patch_set = gateway.complete_sync(
        messages=[{"role": "user", "content": prompt}],
        response_model=DecompositionPatchSet,
        temperature=0.1,
        max_tokens=2048,
    )
    print(f"  🩹 [Targeted Repair] Patched {len(patch_set.patches)} step(s): {[p.step_number for p in patch_set.patches]}")
    return apply_targeted_patches(decomposition, patch_set.patches)