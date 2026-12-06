# symbol_extractor.py
import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from tree_sitter import Parser, Query, QueryCursor
from tree_sitter_language_pack import get_language

try:
    from tree_sitter_language_pack import get_parser
except ImportError:
    def get_parser(lang_name: str):
        return Parser(get_language(lang_name))


EXT_TO_LANG: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
}

LANGUAGE_QUERIES: Dict[str, str] = {
    "python": """
        (class_definition name: (identifier) @name.definition.class)
        (function_definition name: (identifier) @name.definition.function)
        (call function: [
            (identifier) @name.reference.call
            (attribute attribute: (identifier) @name.reference.call)
        ])
    """,
    "javascript": """
        (class_declaration name: (identifier) @name.definition.class)
        (function_declaration name: (identifier) @name.definition.function)
        (generator_function_declaration name: (identifier) @name.definition.function)
        (method_definition name: (property_identifier) @name.definition.method)
        (variable_declarator
            name: (identifier) @name.definition.function
            value: [(arrow_function) (function_expression) (generator_function) (call_expression)])
        (call_expression function: [
            (identifier) @name.reference.call
            (member_expression property: (property_identifier) @name.reference.call)
        ])
        (new_expression constructor: (identifier) @name.reference.class)
    """,
    "typescript": """
        (class_declaration name: (type_identifier) @name.definition.class)
        (abstract_class_declaration name: (type_identifier) @name.definition.class)
        (interface_declaration name: (type_identifier) @name.definition.interface)
        (type_alias_declaration name: (type_identifier) @name.definition.type)
        (enum_declaration name: (identifier) @name.definition.enum)
        (function_declaration name: (identifier) @name.definition.function)
        (generator_function_declaration name: (identifier) @name.definition.function)
        (method_definition name: (property_identifier) @name.definition.method)
        (variable_declarator
            name: (identifier) @name.definition.function
            value: [(arrow_function) (function_expression) (generator_function) (call_expression)])
        (call_expression function: [
            (identifier) @name.reference.call
            (member_expression property: (property_identifier) @name.reference.call)
        ])
        (new_expression constructor: (identifier) @name.reference.class)
    """,
    "tsx": """
        (class_declaration name: (type_identifier) @name.definition.class)
        (abstract_class_declaration name: (type_identifier) @name.definition.class)
        (interface_declaration name: (type_identifier) @name.definition.interface)
        (type_alias_declaration name: (type_identifier) @name.definition.type)
        (enum_declaration name: (identifier) @name.definition.enum)
        (function_declaration name: (identifier) @name.definition.function)
        (generator_function_declaration name: (identifier) @name.definition.function)
        (method_definition name: (property_identifier) @name.definition.method)
        (variable_declarator
            name: (identifier) @name.definition.function
            value: [(arrow_function) (function_expression) (generator_function) (call_expression)])
        (call_expression function: [
            (identifier) @name.reference.call
            (member_expression property: (property_identifier) @name.reference.call)
        ])
        (jsx_opening_element name: (identifier) @name.reference.class)
        (jsx_self_closing_element name: (identifier) @name.reference.class)
    """,
}


@dataclass(frozen=True)
class SymbolRecord:
    name: str
    kind: str                # "function" | "class" | "method" | "interface" | "type" | "enum"
    start_line: int          # 0-based inclusive
    end_line: int            # 0-based inclusive
    start_byte: int
    end_byte: int
    signature: str
    parent_name: Optional[str] = None


@dataclass(frozen=True)
class ImportRecord:
    module: str              # e.g., "app.core.security", "./utils", "react"
    imported_names: Tuple[str, ...] = ()
    relative_level: int = 0  # >0 for Python relative imports (`from ..pkg import x`)
    start_line: int = 0


@dataclass(frozen=True)
class ReferenceRecord:
    name: str
    kind: str                # "call" | "class"
    line: int


@dataclass
class FileAnalysis:
    rel_path: str
    language: str
    has_syntax_errors: bool
    declarations: List[SymbolRecord] = field(default_factory=list)
    imports: List[ImportRecord] = field(default_factory=list)
    references: List[ReferenceRecord] = field(default_factory=list)


# Shared caches across the entire WorkAtom runtime
_TREE_CACHE: Dict[Tuple[str, str], object] = {}
_QUERY_CACHE: Dict[str, Query] = {}
_ANALYSIS_CACHE: Dict[Tuple[str, str], FileAnalysis] = {}


def get_cached_tree(lang_name: str, source_bytes: bytes):
    digest = hashlib.sha256(source_bytes).hexdigest()
    key = (lang_name, digest)
    tree = _TREE_CACHE.get(key)
    if tree is None:
        parser = get_parser(lang_name)
        tree = parser.parse(source_bytes)
        if len(_TREE_CACHE) > 512:
            _TREE_CACHE.clear()
        _TREE_CACHE[key] = tree
    return tree


def _get_compiled_query(lang_name: str) -> Query:
    q = _QUERY_CACHE.get(lang_name)
    if q is None:
        q = Query(get_language(lang_name), LANGUAGE_QUERIES[lang_name])
        _QUERY_CACHE[lang_name] = q
    return q


def _slice(source_bytes: bytes, node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _wrap_enclosing_declaration(node):
    curr = node
    while getattr(curr, "parent", None) is not None:
        parent = curr.parent
        if parent.type in {"decorated_definition", "export_statement", "ambient_declaration"}:
            curr = parent
        else:
            break
    return curr


def _extract_signature(decl_node, source_bytes: bytes) -> str:
    body_types = {"block", "statement_block", "class_body", "declaration_list", "enum_body"}
    for child in reversed(decl_node.children):
        if child.type in body_types and child.start_byte > decl_node.start_byte:
            sig = source_bytes[decl_node.start_byte : child.start_byte].decode("utf-8", errors="replace").strip()
            return " ".join(sig.splitlines())
    first_line = _slice(source_bytes, decl_node).splitlines()[0].strip()
    return first_line


def _extract_declarations(root_node, source_bytes: bytes) -> List[SymbolRecord]:
    decl_kind_map = {
        "function_definition": "function",
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "function_signature": "function",
        "method_definition": "method",
        "method_signature": "method",
        "abstract_method_signature": "method",
        "class_definition": "class",
        "class_declaration": "class",
        "abstract_class_declaration": "class",
        "interface_declaration": "interface",
        "type_alias_declaration": "type",
        "type_alias_statement": "type",
        "enum_declaration": "enum",
    }
    callable_values = {"arrow_function", "function_expression", "generator_function", "class", "call_expression"}
    results: List[SymbolRecord] = []
    seen_spans: set[Tuple[int, int]] = set()

    def _walk(node, parent_class: Optional[str] = None) -> None:
        next_parent = parent_class

        if node.type in decl_kind_map:
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                name = _slice(source_bytes, name_node)
                wrapped = _wrap_enclosing_declaration(node)
                span = (wrapped.start_byte, wrapped.end_byte)
                if span not in seen_spans:
                    seen_spans.add(span)
                    kind = decl_kind_map[node.type]
                    results.append(
                        SymbolRecord(
                            name=name,
                            kind=kind,
                            start_line=wrapped.start_point[0],
                            end_line=wrapped.end_point[0],
                            start_byte=wrapped.start_byte,
                            end_byte=wrapped.end_byte,
                            signature=_extract_signature(node, source_bytes),
                            parent_name=parent_class,
                        )
                    )
                    if kind in {"class", "interface"}:
                        next_parent = name

        elif node.type == "variable_declarator":
            name_node = node.child_by_field_name("name")
            val_node = node.child_by_field_name("value")
            if name_node is not None and val_node is not None and val_node.type in callable_values:
                name = _slice(source_bytes, name_node)
                decl = (
                    node.parent
                    if node.parent and node.parent.type in {"lexical_declaration", "variable_declaration"}
                    else node
                )
                wrapped = _wrap_enclosing_declaration(decl)
                span = (wrapped.start_byte, wrapped.end_byte)
                if span not in seen_spans:
                    seen_spans.add(span)
                    results.append(
                        SymbolRecord(
                            name=name,
                            kind="function",
                            start_line=wrapped.start_point[0],
                            end_line=wrapped.end_point[0],
                            start_byte=wrapped.start_byte,
                            end_byte=wrapped.end_byte,
                            signature=_extract_signature(decl, source_bytes),
                            parent_name=parent_class,
                        )
                    )

        for child in node.children:
            _walk(child, next_parent)

    _walk(root_node, None)
    return results


def _extract_python_imports(root_node, source_bytes: bytes) -> List[ImportRecord]:
    imports: List[ImportRecord] = []

    def _walk(node) -> None:
        if node.type == "import_statement":
            for child in node.named_children:
                if child.type == "dotted_name":
                    imports.append(ImportRecord(module=_slice(source_bytes, child), start_line=node.start_point[0]))
                elif child.type == "aliased_import":
                    mod_node = child.child_by_field_name("name")
                    if mod_node:
                        imports.append(ImportRecord(module=_slice(source_bytes, mod_node), start_line=node.start_point[0]))

        elif node.type == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            rel_level = 0
            mod_name = ""
            if mod_node is not None:
                raw_mod = _slice(source_bytes, mod_node).strip()
                stripped = raw_mod.lstrip(".")
                rel_level = len(raw_mod) - len(stripped)
                mod_name = stripped

            names: List[str] = []
            for idx, child in enumerate(node.children):
                if node.field_name_for_child(idx) == "name":
                    if child.type == "aliased_import":
                        orig = child.child_by_field_name("name")
                        if orig:
                            names.append(_slice(source_bytes, orig))
                    else:
                        names.append(_slice(source_bytes, child))

            imports.append(
                ImportRecord(
                    module=mod_name,
                    imported_names=tuple(names),
                    relative_level=rel_level,
                    start_line=node.start_point[0],
                )
            )
        else:
            for child in node.children:
                _walk(child)

    _walk(root_node)
    return imports


def _extract_js_ts_imports(root_node, source_bytes: bytes) -> List[ImportRecord]:
    imports: List[ImportRecord] = []

    def _strip_quotes(raw: str) -> str:
        return raw.strip().strip("'\"`")

    def _walk(node) -> None:
        if node.type == "import_statement":
            src_node = node.child_by_field_name("source")
            if src_node is not None:
                mod = _strip_quotes(_slice(source_bytes, src_node))
                names: List[str] = []
                for sub in node.named_children:
                    if sub.type == "import_clause":
                        for clause_item in sub.named_children:
                            if clause_item.type == "identifier":
                                names.append(_slice(source_bytes, clause_item))
                            elif clause_item.type == "named_imports":
                                for spec in clause_item.named_children:
                                    if spec.type == "import_specifier":
                                        orig = spec.child_by_field_name("name")
                                        if orig:
                                            names.append(_slice(source_bytes, orig))
                imports.append(
                    ImportRecord(
                        module=mod,
                        imported_names=tuple(names),
                        relative_level=1 if mod.startswith(".") else 0,
                        start_line=node.start_point[0],
                    )
                )

        elif node.type == "call_expression":
            fn_node = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")
            if fn_node is not None and _slice(source_bytes, fn_node) == "require" and args_node is not None:
                for arg in args_node.named_children:
                    if arg.type in {"string", "string_literal"}:
                        mod = _strip_quotes(_slice(source_bytes, arg))
                        imports.append(
                            ImportRecord(
                                module=mod,
                                relative_level=1 if mod.startswith(".") else 0,
                                start_line=node.start_point[0],
                            )
                        )
                        break

        for child in node.children:
            _walk(child)

    _walk(root_node)
    return imports


def analyze_file_symbols(rel_path: str, code: str) -> FileAnalysis:
    """
    Single-pass deterministic Tree-sitter analyzer extracting declarations (with byte/line spans
    and signatures), explicit imports, and call/type references with $0 LLM tokens.
    """
    ext = os.path.splitext(rel_path)[1].lower()
    lang_name = EXT_TO_LANG.get(ext)
    if not lang_name or lang_name not in LANGUAGE_QUERIES:
        return FileAnalysis(rel_path=rel_path, language="unknown", has_syntax_errors=False)

    digest = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()
    cache_key = (lang_name, digest)
    cached = _ANALYSIS_CACHE.get(cache_key)
    if cached is not None:
        return FileAnalysis(
            rel_path=rel_path,
            language=cached.language,
            has_syntax_errors=cached.has_syntax_errors,
            declarations=cached.declarations,
            imports=cached.imports,
            references=cached.references,
        )

    source_bytes = code.encode("utf-8", errors="replace")
    tree = get_cached_tree(lang_name, source_bytes)
    root = tree.root_node

    declarations = _extract_declarations(root, source_bytes)
    imports = (
        _extract_python_imports(root, source_bytes)
        if lang_name == "python"
        else _extract_js_ts_imports(root, source_bytes)
    )

    # Extract call & class references via compiled Tree-sitter QueryCursor
    query = _get_compiled_query(lang_name)
    cursor = QueryCursor(query)
    captures_by_name = cursor.captures(root)
    refs: List[ReferenceRecord] = []
    seen_ref_spans: set[Tuple[str, int, int]] = set()

    for cap_name, nodes in captures_by_name.items():
        if not cap_name.startswith("name.reference."):
            continue
        ref_kind = cap_name.split(".")[-1]
        for n in nodes:
            ident = _slice(source_bytes, n)
            if not ident:
                continue
            r_key = (ident, n.start_byte, n.end_byte)
            if r_key not in seen_ref_spans:
                seen_ref_spans.add(r_key)
                refs.append(ReferenceRecord(name=ident, kind=ref_kind, line=n.start_point[0]))

    if declarations and not refs:
        for line_idx, line_str in enumerate(code.splitlines()):
            for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", line_str):
                refs.append(ReferenceRecord(name=ident, kind="call", line=line_idx))

    analysis = FileAnalysis(
        rel_path=rel_path,
        language=lang_name,
        has_syntax_errors=bool(root.has_error),
        declarations=declarations,
        imports=imports,
        references=refs,
    )
    if len(_ANALYSIS_CACHE) > 512:
        _ANALYSIS_CACHE.clear()
    _ANALYSIS_CACHE[cache_key] = analysis
    return analysis