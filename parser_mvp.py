# parser_mvp.py
import ast
import os
import re
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
import instructor
from openai import OpenAI
from tree_sitter_language_pack import get_parser

from repo_map_engine import EXT_TO_LANG, Tag


# 1. Define the Strict Atomic Output Schema
class AtomicWorkUnit(BaseModel):
    step_number: int = Field(description="The sequential step order number")
    title: str = Field(description="Action-oriented title starting with a clear verb")
    clear_explanation: str = Field(description="Plain-English explanation of what this block does.")
    category: str = Field(
        description="The type of operation, e.g., 'Validation Check', 'State Modification', 'Side Effect'"
    )
    affects_steps: List[int] = Field(
        description="List of step numbers downstream that are directly affected if the logic inside this step changes."
    )


class CodeDecomposition(BaseModel):
    function_name: str
    high_level_purpose: str
    atomic_steps: List[AtomicWorkUnit]


# 2. Initialize the Structured LLM Client configured for GROQ
client = instructor.from_openai(
    OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ.get("GROQ_API_KEY"),
    ),
    mode=instructor.Mode.JSON,
)


def _find_node_by_function_name(node, function_name: str, source_bytes: bytes):
    target_types = {
        "function_definition",
        "function_declaration",
        "method_definition",
        "class_definition",
        "class_declaration",
    }
    if node.type in target_types:
        name_node = node.child_by_field_name("name")
        if name_node and source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8") == function_name:
            return node

    if node.type == "variable_declarator":
        name_node = node.child_by_field_name("name")
        val_node = node.child_by_field_name("value")
        if (
            name_node
            and val_node
            and val_node.type in {"arrow_function", "function_expression"}
            and source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8") == function_name
        ):
            return node.parent or node

    for child in node.children:
        found = _find_node_by_function_name(child, function_name, source_bytes)
        if found is not None:
            return found
    return None


def extract_function_source(
    raw_code: str,
    function_name: str,
    filename: str = "target.py",
    codebase: Optional[Dict[str, str]] = None,
    all_tags_by_file: Optional[Dict[str, List[Tag]]] = None,
) -> str:
    """
    Uses Tree-sitter (with Python AST fallback) to extract ONLY the requested function
    across .py, .js, .jsx, .ts, and .tsx files, plus 1-line signatures of referenced helpers.
    """
    ext = os.path.splitext(filename)[1].lower() or ".py"
    lang_name = EXT_TO_LANG.get(ext, "python")
    sliced = None

    try:
        parser = get_parser(lang_name)
        source_bytes = raw_code.encode("utf-8")
        tree = parser.parse(source_bytes)
        matched = _find_node_by_function_name(tree.root_node, function_name, source_bytes)
        if matched is not None:
            sliced = source_bytes[matched.start_byte : matched.end_byte].decode("utf-8")
    except Exception:
        pass

    if sliced is None and ext == ".py":
        try:
            tree = ast.parse(raw_code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
                    sliced = ast.get_source_segment(raw_code, node)
                    break
        except SyntaxError:
            pass

    if not sliced:
        print(f"  ⚠️ [AST Warning] Function '{function_name}' not isolated cleanly; falling back to full file.")
        return raw_code

    # Attach compact signatures of helper functions called inside `sliced`
    if codebase and all_tags_by_file:
        called_idents = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", sliced)) - {function_name}
        helper_sigs: List[str] = []
        for other_file, tags in all_tags_by_file.items():
            other_lines = codebase.get(other_file, "").splitlines()
            for tag in tags:
                if tag.kind == "def" and tag.name in called_idents and 0 <= tag.line < len(other_lines):
                    sig_line = other_lines[tag.line].strip()
                    if sig_line not in sliced:
                        helper_sigs.append(f"# {other_file}:{tag.line + 1} -> {sig_line}")

        if helper_sigs:
            sliced = sliced + "\n\n# --- Referenced Helper Signatures ---\n" + "\n".join(sorted(set(helper_sigs)))

    return sliced


def get_atomic_breakdown(function_name: str, function_source: str) -> CodeDecomposition:
    """Passes the isolated function code to Groq and demands a structured atomic breakdown."""
    prompt = f"""
    You are the core engine of the Atomic Orchestrator. 
    Your job is to take complex, entangled enterprise code and break it down into clean, 
    sequential "Atomic Work Units" so a brand new junior engineer or non-technical teammate 
    can understand exactly what is happening under the hood.

    Rules:
    1. Strip away all raw variable names, code syntax (like loops, arrays, dicts) in the explanations.
    2. Translate technical jargon into plain, operational business logic.
    3. Keep steps completely distinct and sequential.
    4. For each step, analyze which *future* step numbers will be impacted or affected if this step's variables or logic change, and put them in 'affects_steps'.

    Target Function Name: {function_name}
    Raw Code:
    ```
    {function_source}
    ```
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        response_model=CodeDecomposition,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=4096,
    )
    return response


def generate_mermaid_chart(result: CodeDecomposition):
    print("\n[Visualizer] Generating Mermaid.js Dependency Flowchart...\n")
    print("```mermaid")
    print("graph TD")
    print("  %% Style Definitions")
    print("  classDef val fill:#f9f,stroke:#333,stroke-width:2px;")
    print("  classDef state fill:#bbf,stroke:#333,stroke-width:2px;")
    print("  classDef side fill:#fbb,stroke:#333,stroke-width:2px;")

    for step in result.atomic_steps:
        style_class = "state"
        if "Validation" in step.category:
            style_class = "val"
        elif "Side Effect" in step.category:
            style_class = "side"

        print(f'  Step{step.step_number}["Step {step.step_number}: {step.title}"]')
        print(f"  class Step{step.step_number} {style_class};")

    for step in result.atomic_steps:
        for affected in step.affects_steps:
            print(f"  Step{step.step_number} --> Step{affected}")

    print("```\n")


def analyze_and_decompose_file(raw_code: str, function_to_parse: str, filename: str = "target_code.py"):
    """Slices the target function via AST, runs decomposition, and builds visualization maps."""
    print(f"  -> Extracting '{function_to_parse}()' via Tree-sitter AST...")
    sliced_code = extract_function_source(raw_code, function_to_parse, filename=filename)
    print(f"  -> Token diet: Reduced payload from {len(raw_code)} chars to {len(sliced_code)} chars.")
    print("  -> Contacting Breakdown Engine...")

    decomposition_result = get_atomic_breakdown(function_to_parse, sliced_code)

    print("\n==================================================")
    print("🎨 GENERATING INTERACTIVE VISUALIZATION CONTRACT")
    print("==================================================")

    generate_mermaid_chart(decomposition_result)


if __name__ == "__main__":
    from repo_crawler import RepositoryCrawler

    crawler = RepositoryCrawler(".")
    live_codebase = crawler.scan_repository()

    target_file = "target_code.py"
    target_function = "process_order"

    if target_file in live_codebase:
        print(f"\n⚡ Running Structural Breakdown Pipeline on: {target_file} -> {target_function}()...")
        raw_code_content = live_codebase[target_file]
        analyze_and_decompose_file(raw_code_content, target_function, filename=target_file)
    else:
        print(f"[!] Target file '{target_file}' not found by repository crawler.")