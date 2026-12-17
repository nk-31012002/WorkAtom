# local_validator.py
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

import networkx as nx


@dataclass
class ValidationIssue:
    step_number: int
    rule: str
    message: str


@dataclass
class LocalValidationReport:
    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)
    invalid_step_numbers: List[int] = field(default_factory=list)
    valid_step_numbers: List[int] = field(default_factory=list)

    def format_feedback(self) -> str:
        if self.is_valid:
            return "All local Pydantic & NetworkX DAG structural checks passed."
        lines = ["Local deterministic validation failed on the following steps:"]
        for iss in self.issues:
            lines.append(f"- Step {iss.step_number} [{iss.rule}]: {iss.message}")
        return "\n".join(lines)


# Raw code syntax patterns that violate plain operational business-logic rules
_RAW_SYNTAX_PATTERNS = [
    re.compile(r"\bdef \w+\(|\bclass \w+[(:]|^\s*(?:from \w+ )?import \w+[._]\w+|\btry:|\bexcept \w*(?:Error|Exception)\b|\blambda \w*:"),
    re.compile(r"[\[\]\{\}];?"),
    re.compile(r"==|!=|<=|>="),
]


def validate_decomposition_locally(decomposition: Dict[str, Any]) -> LocalValidationReport:
    """
    Deterministic $0 structural & DAG validation gate before invoking the LLM Critic:
    1. Non-empty schema check
    2. Sequential 1..N step numbering without duplicates or gaps
    3. Business-abstraction check (no raw code syntax leaking into explanations)
    4. NetworkX Directed Acyclic Graph (DAG) check:
       - All `affects_steps` targets exist in 1..N
       - Forward-only impact edges (`target > step_number`, no self-loops or backward cycles)
    """
    steps: List[Dict[str, Any]] = decomposition.get("atomic_steps", [])
    if not steps:
        return LocalValidationReport(
            is_valid=False,
            issues=[ValidationIssue(0, "EMPTY_STEPS", "No atomic_steps were produced.")],
            invalid_step_numbers=[0],
        )

    issues: List[ValidationIssue] = []
    invalid_set: Set[int] = set()
    valid_range = set(range(1, len(steps) + 1))

    # 1. Sequential 1..N numbering & abstraction quality checks
    seen: Set[int] = set()
    for idx, step in enumerate(steps, 1):
        num = step.get("step_number")
        if num != idx or num in seen:
            issues.append(
                ValidationIssue(
                    idx,
                    "STEP_NUMBERING",
                    f"Expected sequential step_number={idx}, got {num}.",
                )
            )
            invalid_set.add(idx)
        if isinstance(num, int):
            seen.add(num)

        title = (step.get("title") or "").strip()
        expl = (step.get("clear_explanation") or "").strip()
        if len(title) < 3 or len(expl) < 8:
            issues.append(
                ValidationIssue(
                    idx,
                    "THIN_DESCRIPTION",
                    "Step title or clear_explanation is too short or empty.",
                )
            )
            invalid_set.add(idx)

        for pat in _RAW_SYNTAX_PATTERNS:
            if pat.search(expl):
                issues.append(
                    ValidationIssue(
                        idx,
                        "RAW_SYNTAX_LEAK",
                        f"Explanation '{expl}' contains raw code syntax instead of plain operational logic.",
                    )
                )
                invalid_set.add(idx)
                break

        s_line = step.get("start_line", 0)
        e_line = step.get("end_line", 0)
        if s_line < 0 or e_line < 0 or (s_line > 0 and e_line > 0 and s_line > e_line):
            issues.append(
                ValidationIssue(
                    idx,
                    "INVALID_LINE_RANGE",
                    f"Impossible line range {s_line}..{e_line}.",
                )
            )
            invalid_set.add(idx)

    # 2. NetworkX DAG & edge integrity validation
    dag = nx.DiGraph()
    for n in valid_range:
        dag.add_node(n)

    for idx, step in enumerate(steps, 1):
        src = step.get("step_number", idx)
        targets = step.get("affects_steps") or []
        for tgt in targets:
            if not isinstance(tgt, int) or tgt not in valid_range:
                issues.append(
                    ValidationIssue(
                        src,
                        "INVALID_EDGE_TARGET",
                        f"affects_steps references non-existent step {tgt} (valid range: 1..{len(steps)}).",
                    )
                )
                invalid_set.add(src)
            elif tgt <= src:
                issues.append(
                    ValidationIssue(
                        src,
                        "BACKWARD_OR_SELF_EDGE",
                        f"Step {src} cannot impact earlier or equal step {tgt} (must be > {src}).",
                    )
                )
                invalid_set.add(src)
            else:
                dag.add_edge(src, tgt)

    if not nx.is_directed_acyclic_graph(dag):
        for cycle in nx.simple_cycles(dag):
            for node in cycle:
                issues.append(
                    ValidationIssue(
                        node,
                        "DEPENDENCY_CYCLE",
                        f"Step {node} participates in a circular dependency: {cycle}.",
                    )
                )
                invalid_set.add(node)

    valid_nums = sorted(valid_range - invalid_set)
    invalid_nums = sorted(invalid_set)

    return LocalValidationReport(
        is_valid=len(issues) == 0,
        issues=issues,
        invalid_step_numbers=invalid_nums,
        valid_step_numbers=valid_nums,
    )