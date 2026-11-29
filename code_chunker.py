# code_chunker.py
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from tree_sitter_language_pack import get_parser
from repo_map_engine import EXT_TO_LANG


@dataclass
class CodeChunk:
    content: str
    start_line: int          # 0-based inclusive
    end_line: int            # 0-based inclusive
    parent_context: List[str] = field(default_factory=list)
    token_count: int = 0


# Node types matching Continue's code.ts structural boundaries
CLASS_NODE_TYPES = {
    "class_definition",
    "class_declaration",
    "abstract_class_declaration",
    "impl_item",
}

CLASS_BODY_NODE_TYPES = {
    "block",
    "class_body",
    "declaration_list",
}

FUNCTION_NODE_TYPES = {
    "function_definition",
    "function_declaration",
    "generator_function_declaration",
    "method_definition",
    "method_declaration",
    "function_item",
}

FUNCTION_BODY_NODE_TYPES = {
    "block",
    "statement_block",
}

# Exact-text token count cache to avoid repeated counting during recursive collapse
_TOKEN_COUNT_CACHE: Dict[str, int] = {}


def count_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token with newline weight) + exact-text cache."""
    if not text:
        return 0
    cached = _TOKEN_COUNT_CACHE.get(text)
    if cached is not None:
        return cached
    # Conservative code token estimate (code symbols average ~3.5-4 chars/token)
    tokens = max(1, (len(text) + 3) // 4)
    if len(_TOKEN_COUNT_CACHE) > 4096:
        _TOKEN_COUNT_CACHE.clear()
    _TOKEN_COUNT_CACHE[text] = tokens
    return tokens


def basic_line_chunker(
    code: str,
    max_chunk_tokens: int = 1200,
    parent_context: Optional[List[str]] = None,
) -> List[CodeChunk]:
    """
    Port of Continue's basic.ts:
    - Token-counts each line once
    - Reserves a 5-token buffer (`max_chunk_tokens - 5`)
    - Adds `line_tokens + 1` per newline
    - Splits any single line that itself exceeds `max_chunk_tokens` safely
    """
    if not code.strip():
        return []

    ctx = list(parent_context or [])
    header_prefix = "\n".join(ctx) + "\n" if ctx else ""
    header_tokens = count_tokens(header_prefix)
    effective_budget = max(64, max_chunk_tokens - header_tokens - 5)

    lines = code.splitlines()
    line_token_counts = [count_tokens(line) for line in lines]

    chunks: List[CodeChunk] = []
    cur_lines: List[str] = []
    cur_tokens = 0
    start_line = 0

    for idx, (line, l_tokens) in enumerate(zip(lines, line_token_counts)):
        # If a single line is abnormally huge (e.g., minified JS), slice it safely instead of dropping
        if l_tokens >= effective_budget:
            if cur_lines:
                body = header_prefix + "\n".join(cur_lines)
                chunks.append(CodeChunk(body, start_line, idx - 1, ctx, count_tokens(body)))
                cur_lines = []
                cur_tokens = 0
            char_step = max(80, effective_budget * 3)
            for pos in range(0, len(line), char_step):
                piece = header_prefix + line[pos : pos + char_step]
                chunks.append(CodeChunk(piece, idx, idx, ctx, count_tokens(piece)))
            start_line = idx + 1
            continue

        added_tokens = l_tokens + (1 if cur_lines else 0)
        if cur_lines and (cur_tokens + added_tokens > effective_budget):
            body = header_prefix + "\n".join(cur_lines)
            chunks.append(CodeChunk(body, start_line, idx - 1, ctx, count_tokens(body)))
            cur_lines = [line]
            cur_tokens = l_tokens
            start_line = idx
        else:
            if not cur_lines:
                start_line = idx
            cur_lines.append(line)
            cur_tokens += added_tokens

    if cur_lines:
        body = header_prefix + "\n".join(cur_lines)
        chunks.append(CodeChunk(body, start_line, len(lines) - 1, ctx, count_tokens(body)))

    return chunks


def _node_text(node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _get_function_signature(func_node, source_bytes: bytes, is_python: bool) -> str:
    """Extracts the function header from node start up to its body block start."""
    body_node = None
    for child in reversed(func_node.children):
        if child.type in FUNCTION_BODY_NODE_TYPES:
            body_node = child
            break
    if body_node is not None and body_node.start_byte > func_node.start_byte:
        sig = source_bytes[func_node.start_byte : body_node.start_byte].decode("utf-8", errors="replace").rstrip()
        return sig
    first_line = _node_text(func_node, source_bytes).splitlines()[0]
    return first_line


def _collapse_class_node(class_node, source_bytes: bytes, max_chunk_tokens: int, is_python: bool) -> Optional[str]:
    """
    Port of Continue's constructClassDefinitionChunk:
    Builds a structural skeleton of the class with method signatures + `{ ... }` / `...`,
    dropping trailing method stubs if needed until it fits inside `max_chunk_tokens`.
    """
    body_node = next((c for c in class_node.children if c.type in CLASS_BODY_NODE_TYPES), None)
    if body_node is None:
        return None

    class_header = source_bytes[class_node.start_byte : body_node.start_byte].decode("utf-8", errors="replace").rstrip()
    placeholder = "..." if is_python else "{ ... }"

    member_stubs: List[str] = []
    for child in body_node.children:
        target = child
        if child.type in {"decorated_definition", "export_statement"}:
            inner = next((c for c in child.children if c.type in FUNCTION_NODE_TYPES), None)
            if inner is not None:
                target = inner
        if target.type in FUNCTION_NODE_TYPES:
            sig = _get_function_signature(target, source_bytes, is_python)
            first_sig_line = sig.splitlines()[0].strip()
            member_stubs.append(f"    {first_sig_line} {placeholder}")

    while True:
        if is_python:
            body_preview = "\n".join(member_stubs) if member_stubs else "    ..."
            candidate = f"{class_header}\n{body_preview}"
        else:
            body_preview = "\n".join(member_stubs) if member_stubs else "    // ..."
            candidate = f"{class_header} {{\n{body_preview}\n}}"

        if count_tokens(candidate) < max_chunk_tokens:
            return candidate
        if not member_stubs:
            return None
        member_stubs.pop()


def _split_oversized_function(
    func_node,
    source_bytes: bytes,
    max_chunk_tokens: int,
    parent_context: List[str],
    is_python: bool,
) -> List[CodeChunk]:
    """
    Splits an oversized function along top-level body statements while prepending
    the enclosing class header + function signature to every chunk so semantic scope is never lost.
    """
    sig = _get_function_signature(func_node, source_bytes, is_python)
    func_ctx = parent_context + [sig]
    header_prefix = "\n".join(func_ctx) + "\n"
    header_tokens = count_tokens(header_prefix)
    body_budget = max(64, max_chunk_tokens - header_tokens - 5)

    body_node = next((c for c in reversed(func_node.children) if c.type in FUNCTION_BODY_NODE_TYPES), None)
    if body_node is None:
        return basic_line_chunker(_node_text(func_node, source_bytes), max_chunk_tokens, parent_context)

    # Group top-level statements inside the function body into token-budgeted chunks
    stmt_nodes = [c for c in body_node.named_children if c.type not in {"comment"}]
    if not stmt_nodes:
        return basic_line_chunker(_node_text(body_node, source_bytes), max_chunk_tokens, func_ctx)

    chunks: List[CodeChunk] = []
    cur_stmts: List[str] = []
    cur_tokens = 0
    chunk_start_line = stmt_nodes[0].start_point[0]
    chunk_end_line = stmt_nodes[0].end_point[0]

    for stmt in stmt_nodes:
        stmt_text = _node_text(stmt, source_bytes)
        stmt_tokens = count_tokens(stmt_text)

        # If a single compound statement (e.g., giant `if`/`try` block) exceeds budget, split by lines with context
        if stmt_tokens > body_budget:
            if cur_stmts:
                full_text = header_prefix + "\n".join(cur_stmts)
                chunks.append(CodeChunk(full_text, chunk_start_line, chunk_end_line, func_ctx, count_tokens(full_text)))
                cur_stmts = []
                cur_tokens = 0

            sub_chunks = basic_line_chunker(stmt_text, max_chunk_tokens, func_ctx)
            for sc in sub_chunks:
                sc.start_line += stmt.start_point[0]
                sc.end_line += stmt.start_point[0]
            chunks.extend(sub_chunks)
            chunk_start_line = stmt.end_point[0] + 1
            continue

        added = stmt_tokens + (1 if cur_stmts else 0)
        if cur_stmts and (cur_tokens + added > body_budget):
            full_text = header_prefix + "\n".join(cur_stmts)
            chunks.append(CodeChunk(full_text, chunk_start_line, chunk_end_line, func_ctx, count_tokens(full_text)))
            cur_stmts = [stmt_text]
            cur_tokens = stmt_tokens
            chunk_start_line = stmt.start_point[0]
            chunk_end_line = stmt.end_point[0]
        else:
            if not cur_stmts:
                chunk_start_line = stmt.start_point[0]
            cur_stmts.append(stmt_text)
            cur_tokens += added
            chunk_end_line = stmt.end_point[0]

    if cur_stmts:
        full_text = header_prefix + "\n".join(cur_stmts)
        chunks.append(CodeChunk(full_text, chunk_start_line, chunk_end_line, func_ctx, count_tokens(full_text)))

    return chunks


def _traverse_ast_chunks(
    node,
    source_bytes: bytes,
    max_chunk_tokens: int,
    parent_context: List[str],
    is_python: bool,
) -> List[CodeChunk]:
    """
    Continue-inspired recursive AST traversal:
    - Yields recognized declarations whole when they fit inside `max_chunk_tokens`.
    - For oversized classes: emits a collapsed class skeleton + recurses into member methods.
    - For oversized functions: splits body along statement boundaries with preserved signature context.
    """
    text = _node_text(node, source_bytes)
    toks = count_tokens(text)

    if node.type in CLASS_NODE_TYPES:
        if toks <= max_chunk_tokens:
            return [CodeChunk(text, node.start_point[0], node.end_point[0], list(parent_context), toks)]

        chunks: List[CodeChunk] = []
        skeleton = _collapse_class_node(node, source_bytes, max_chunk_tokens, is_python)
        if skeleton:
            chunks.append(CodeChunk(skeleton, node.start_point[0], node.end_point[0], list(parent_context), count_tokens(skeleton)))

        class_header = text.splitlines()[0].strip()
        next_ctx = parent_context + [class_header]
        body_node = next((c for c in node.children if c.type in CLASS_BODY_NODE_TYPES), None)
        if body_node is not None:
            for child in body_node.children:
                chunks.extend(_traverse_ast_chunks(child, source_bytes, max_chunk_tokens, next_ctx, is_python))
        return chunks

    if node.type in FUNCTION_NODE_TYPES:
        if toks <= max_chunk_tokens:
            return [CodeChunk(text, node.start_point[0], node.end_point[0], list(parent_context), toks)]
        return _split_oversized_function(node, source_bytes, max_chunk_tokens, parent_context, is_python)

    # Unwrap `decorated_definition` / `export_statement` so inner class/function rules apply cleanly
    if node.type in {"decorated_definition", "export_statement"}:
        if toks <= max_chunk_tokens:
            return [CodeChunk(text, node.start_point[0], node.end_point[0], list(parent_context), toks)]
        chunks = []
        for child in node.children:
            chunks.extend(_traverse_ast_chunks(child, source_bytes, max_chunk_tokens, parent_context, is_python))
        return chunks

    # For root module or generic containers, group small top-level statements & recurse into oversized declarations
    if node.parent is None:
        chunks = []
        pending_lines: List[str] = []
        pending_tokens = 0
        pending_start = 0
        pending_end = 0

        def _flush_pending():
            nonlocal pending_lines, pending_tokens
            if pending_lines:
                merged = "\n".join(pending_lines)
                chunks.append(CodeChunk(merged, pending_start, pending_end, list(parent_context), count_tokens(merged)))
                pending_lines = []
                pending_tokens = 0

        for child in node.named_children:
            c_text = _node_text(child, source_bytes)
            c_toks = count_tokens(c_text)
            if child.type in (CLASS_NODE_TYPES | FUNCTION_NODE_TYPES | {"decorated_definition", "export_statement"}) and c_toks > max_chunk_tokens:
                _flush_pending()
                chunks.extend(_traverse_ast_chunks(child, source_bytes, max_chunk_tokens, parent_context, is_python))
            elif c_toks > max_chunk_tokens:
                _flush_pending()
                chunks.extend(basic_line_chunker(c_text, max_chunk_tokens, parent_context))
            else:
                if pending_lines and (pending_tokens + c_toks > max_chunk_tokens - 5):
                    _flush_pending()
                if not pending_lines:
                    pending_start = child.start_point[0]
                pending_lines.append(c_text)
                pending_tokens += c_toks
                pending_end = child.end_point[0]

        _flush_pending()
        return chunks

    return []


def chunk_code(
    code: str,
    filename: str = "target.py",
    max_chunk_tokens: int = 1200,
) -> List[CodeChunk]:
    """
    Main entry point mirroring Continue's chunkDocument + codeChunker + basicChunker:
    1. Fast-path returns a single CodeChunk if the entire input already fits `max_chunk_tokens`.
    2. Dispatches by file extension to Tree-sitter AST chunker (reusing recovered AST even with syntax errors).
    3. Falls back to `basic_line_chunker` for unsupported extensions or parser failures.
    4. Enforces strict `token_count <= max_chunk_tokens` post-filtering.
    """
    if not code or not code.strip():
        return []

    total_tokens = count_tokens(code)
    if total_tokens <= max_chunk_tokens:
        lines = code.splitlines()
        return [CodeChunk(code, 0, max(0, len(lines) - 1), [], total_tokens)]

    ext = os.path.splitext(filename)[1].lower()
    lang_name = EXT_TO_LANG.get(ext)
    if not lang_name:
        return basic_line_chunker(code, max_chunk_tokens)

    try:
        parser = get_parser(lang_name)
        source_bytes = code.encode("utf-8")
        tree = parser.parse(source_bytes)
        is_python = lang_name == "python"
        chunks = _traverse_ast_chunks(tree.root_node, source_bytes, max_chunk_tokens, [], is_python)
        if not chunks:
            chunks = basic_line_chunker(code, max_chunk_tokens)
    except Exception:
        chunks = basic_line_chunker(code, max_chunk_tokens)

    # Final budget guard matching Continue's chunkDocument
    safe_chunks: List[CodeChunk] = []
    for ch in chunks:
        if ch.token_count <= max_chunk_tokens:
            safe_chunks.append(ch)
        else:
            safe_chunks.extend(basic_line_chunker(ch.content, max_chunk_tokens, ch.parent_context))
    return safe_chunks