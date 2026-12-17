# parser_mvp.py
import ast
import asyncio
import hashlib
import os
import re
import threading
import networkx as nx
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from config import TPM_LIMIT

try:
    from tree_sitter_language_pack import get_parser
except ImportError:
    from tree_sitter import Parser
    from tree_sitter_language_pack import get_language

    def get_parser(lang_name: str):
        return Parser(get_language(lang_name))

from cache_manager import CacheKeyDimensions, cache_manager
from code_chunker import chunk_code, count_tokens
from llm_gateway import gateway
from repo_map_engine import EXT_TO_LANG, Tag
from token_budget import budget_manager
from validation_state import ValidationState, ValidationStatus

DECOMPOSITION_PROMPT_VERSION = "v1.2"
DECOMPOSITION_SCHEMA_VERSION = "v2.0"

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
    source_file: str = ""
    start_line: int = 0
    end_line: int = 0


class CodeDecomposition(BaseModel):
    function_name: str
    high_level_purpose: str
    atomic_steps: List[AtomicWorkUnit]



_AST_TREE_CACHE: Dict[tuple[str, str], object] = {}


def strip_python_docstring(code: str) -> str:
    """Remove the leading docstring from a sliced Python function/method without breaking indentation."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return code

    body = tree.body[0].body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        doc_node = body[0]
        lines = code.splitlines()
        # ast line numbers are 1-based and inclusive
        start_idx = doc_node.lineno - 1
        end_idx = (doc_node.end_lineno or doc_node.lineno)
        # Replace docstring lines with blank lines? No—dropping them cuts chunk count.
        cleaned = lines[:start_idx] + lines[end_idx:]
        return "\n".join(cleaned)

    return code


def _get_parsed_tree(lang_name: str, source_bytes: bytes):
    """Caches parsed Tree-sitter syntax trees per (language, deterministic SHA-256) for fast slicing."""
    digest = hashlib.sha256(source_bytes).hexdigest()
    cache_key = (lang_name, digest)
    tree = _AST_TREE_CACHE.get(cache_key)
    if tree is None:
        parser = get_parser(lang_name)
        tree = parser.parse(source_bytes)
        if len(_AST_TREE_CACHE) > 256:
            _AST_TREE_CACHE.clear()
        _AST_TREE_CACHE[cache_key] = tree
    return tree


def _wrap_enclosing_declaration(node):
    """Includes Python `decorated_definition` or JS/TS `export_statement` / `ambient_declaration` wrappers."""
    curr = node
    while getattr(curr, "parent", None) is not None:
        parent = curr.parent
        if parent.type in {"decorated_definition", "export_statement", "ambient_declaration"}:
            curr = parent
        else:
            break
    return curr


def _find_node_by_function_name(node, function_name: str, source_bytes: bytes):
    target_types = {
        # Python
        "function_definition",
        "class_definition",
        "type_alias_statement",
        # JS / JSX / TS / TSX declarations
        "function_declaration",
        "generator_function_declaration",
        "function_signature",
        "method_definition",
        "method_signature",
        "abstract_method_signature",
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
    }
    if node.type in target_types:
        name_node = node.child_by_field_name("name")
        if name_node and source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8") == function_name:
            return _wrap_enclosing_declaration(node)

    # JS/TS arrow functions, function expressions, class expressions, and React HOC calls (memo/forwardRef)
    if node.type == "variable_declarator":
        name_node = node.child_by_field_name("name")
        val_node = node.child_by_field_name("value")
        callable_values = {
            "arrow_function",
            "function_expression",
            "generator_function",
            "class",
            "call_expression",
        }
        if (
            name_node
            and val_node
            and val_node.type in callable_values
            and source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8") == function_name
        ):
            decl = node.parent if node.parent and node.parent.type in {"lexical_declaration", "variable_declaration"} else node
            return _wrap_enclosing_declaration(decl)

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
    Uses Tree-sitter (with error-recovered partial ASTs and Python AST fallback) to extract ONLY
    the requested symbol across .py, .js, .jsx, .ts, and .tsx files, plus helper signatures.
    """
    from static_analyzer import StaticAnalyzer

    shared_slice = StaticAnalyzer(os.getcwd()).extract_symbol_slice(
        rel_path=filename,
        raw_code=raw_code,
        symbol_name=function_name,
    )
    if shared_slice:
        return shared_slice
    ext = os.path.splitext(filename)[1].lower() or ".py"
    lang_name = EXT_TO_LANG.get(ext, "python")
    sliced = None

    try:
        source_bytes = raw_code.encode("utf-8")
        tree = _get_parsed_tree(lang_name, source_bytes)
        if tree.root_node.has_error:
            print(f"  ℹ️ [Tree-sitter] Syntax errors detected in '{filename}'; recovering partial AST.")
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
        # Token-safe fallback: extract a bounded window around the symbol tag line instead of dumping the whole file
        lines = raw_code.splitlines()
        tag_line = None
        if all_tags_by_file and filename in all_tags_by_file:
            for t in all_tags_by_file[filename]:
                if t.kind == "def" and t.name == function_name and t.line >= 0:
                    tag_line = t.line
                    break

        if tag_line is not None:
            start = max(0, tag_line - 5)
            end = min(len(lines), tag_line + 80)
            print(f"  ⚠️ [AST Fallback] Extracted bounded window ({start + 1}-{end}) around '{function_name}'.")
            return "\n".join(lines[start:end])

        print(f"  ⚠️ [AST Warning] '{function_name}' not isolated; using token-safe head slice (max 120 lines).")
        return "\n".join(lines[:120])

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


def get_atomic_breakdown(
    function_name: str,
    function_source: str,
    filename: str = "target.py",
    max_chunk_tokens: Optional[int] = None,
    tenant_id: str = "default",
    use_cache: bool = True,
) -> CodeDecomposition:
    """
    Checks persistent content-addressed cache first; on cache miss, chunks the function
    within the dynamic token budget, analyzes concurrently, and persists the result.
    """
    func_hash = cache_manager.calculate_hash(f"{function_name}\n{function_source}")
    persist_key = CacheKeyDimensions(
        tenant_id=tenant_id,
        artifact_type="atomic_breakdown",
        content_hash=func_hash,
        prompt_version=DECOMPOSITION_PROMPT_VERSION,
        schema_version=DECOMPOSITION_SCHEMA_VERSION,
    ).to_canonical_key()

    if use_cache:
        cached = cache_manager.get_artifact(persist_key)
        if cached is not None:
            print(f"  ⚡ [Persistent Cache] HIT for '{function_name}' ($0 tokens, 0ms LLM).")
            return CodeDecomposition.model_validate(cached)

    dynamic_budget = max_chunk_tokens or budget_manager.compute_available_code_budget(
        instruction_overhead=f"Target Function Name: {function_name}",
        response_model=CodeDecomposition,
        reserved_output_tokens=3072,
        tpm_ceiling=TPM_LIMIT,
    )
    code_for_chunking = (
        strip_python_docstring(function_source) if filename.endswith(".py") else function_source
    )
    chunks = chunk_code(code_for_chunking, filename=filename, max_chunk_tokens=dynamic_budget)
    if len(chunks) > 1:
        print(
            f"  🧩 [Code Chunker] Split '{function_name}' (~{count_tokens(function_source)} tokens) "
            f"into {len(chunks)} semantic AST chunks."
        )

    async def _analyze_chunks_concurrently() -> List[CodeDecomposition]:
        tasks = []
        for idx, ch in enumerate(chunks, 1):
            chunk_note = (
                f" (Chunk {idx}/{len(chunks)}, lines {ch.start_line + 1}-{ch.end_line + 1})"
                if len(chunks) > 1
                else ""
            )
            prompt = f"""
            You are the core engine of the Atomic Orchestrator. 
            Your job is to take complex, entangled enterprise code and break it down into clean, 
            sequential "Atomic Work Units" so a brand new junior engineer or non-technical teammate 
            can understand exactly what is happening under the hood.

            Rules:
            1. Strip away all raw variable names, code syntax (like loops, arrays, dicts) in the explanations.
            2. Translate technical jargon into plain, operational business logic.
            3. Keep steps completely distinct and sequential starting at step_number 1 for this snippet.
            4. For each step, list ONLY the step number(s) that execute immediately next in control flow in 'affects_steps'. Leave 'affects_steps' empty [] for steps that raise an exception or return.

            Target Function Name: {function_name}{chunk_note}
            Raw Code:
            ```
            {ch.content}
            ```
            """
            tasks.append(
                gateway.complete_async(
                    messages=[{"role": "user", "content": prompt}],
                    response_model=CodeDecomposition,
                    temperature=0.2,
                    max_tokens=4096,
                    stage="atomic_breakdown",
                    agent_name="ast_decomposer",
                )
            )
        return await asyncio.gather(*tasks)

    coro = _analyze_chunks_concurrently()
    try:
        asyncio.get_running_loop()
        result_box: List[List[CodeDecomposition]] = []
        err_box: List[BaseException] = []

        def _runner() -> None:
            try:
                result_box.append(asyncio.run(coro))
            except BaseException as exc:
                err_box.append(exc)

        worker = threading.Thread(target=_runner)
        worker.start()
        worker.join()
        if err_box:
            raise err_box[0]
        parts = result_box[0]
    except RuntimeError:
        parts = asyncio.run(coro)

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

    final_res = CodeDecomposition(
        function_name=function_name,
        high_level_purpose=" ".join(dict.fromkeys(purposes)),
        atomic_steps=merged_steps,
    )
    if use_cache:
        cache_manager.put_artifact(persist_key, final_res.model_dump())
    return final_res


def generate_mermaid_chart(result: CodeDecomposition):
    import networkx as nx

    def _print_mermaid(edges: List[tuple[int, int]], title: str):
        print(f"\n[Visualizer] {title}\n")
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

        for src, dst in edges:
            print(f"  Step{src} --> Step{dst}")

        print("```\n")

    # Build full directed graph from raw affects_steps
    g = nx.DiGraph()
    for step in result.atomic_steps:
        g.add_node(step.step_number)
    for step in result.atomic_steps:
        for affected in step.affects_steps:
            if g.has_node(affected):
                g.add_edge(step.step_number, affected)

    full_edges = sorted(g.edges())
    reduced_edges = sorted(nx.transitive_reduction(g).edges()) if nx.is_directed_acyclic_graph(g) else full_edges

    # 1. Clean execution flow (transitive reduction)
    _print_mermaid(reduced_edges, "Generating Mermaid.js Control Flow Flowchart (Reduced)...")

    # 2. Full downstream impact analysis
    _print_mermaid(full_edges, "Generating Mermaid.js Impact Analysis Graph (Full Dependencies)...")


def generate_verified_mermaid_chart(
    result: CodeDecomposition,
    validation_state: ValidationState | dict[str, Any],
) -> None:
    validation = ValidationState.from_graph_value(validation_state)
    if validation.status is not ValidationStatus.APPROVED:
        raise ValueError("A verified flowchart can only be rendered for an APPROVED decomposition.")
    generate_mermaid_chart(result)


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