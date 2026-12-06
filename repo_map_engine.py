# repo_map_engine.py
import os
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import diskcache
import networkx as nx
from grep_ast import TreeContext
from tree_sitter import Parser, Query, QueryCursor
from tree_sitter_language_pack import get_language

try:
    from tree_sitter_language_pack import get_parser
except ImportError:
    def get_parser(lang_name: str):
        return Parser(get_language(lang_name))


@dataclass(frozen=True)
class Tag:
    rel_fname: str
    abs_fname: str
    line: int
    name: str
    kind: str  # "def" or "ref"


# Tree-sitter queries matching definitions and references per language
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

EXT_TO_LANG: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
}


class RepoMapEngine:
    def __init__(self, root_dir: str, max_map_tokens: int = 2048):
        self.root_dir = os.path.abspath(root_dir)
        self.max_map_tokens = max_map_tokens
        cache_path = os.path.join(self.root_dir, ".workatom.tags.cache")
        try:
            self.cache = diskcache.Cache(cache_path)
        except Exception:
            self.cache = {}

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        if len(text) < 200:
            return max(1, len(text) // 4)
        lines = text.splitlines(keepends=True)
        step = max(1, len(lines) // 100)
        sample = "".join(lines[::step])
        sample_tokens = max(1, len(sample) // 4)
        return int((sample_tokens / max(1, len(sample))) * len(text))

    def extract_tags(self, rel_fname: str, code: str) -> List[Tag]:
        abs_fname = os.path.join(self.root_dir, rel_fname)
        try:
            mtime = os.path.getmtime(abs_fname)
        except OSError:
            mtime = 0.0

        cached = self.cache.get(abs_fname)
        if cached and cached.get("mtime") == mtime:
            return cached["tags"]

        ext = os.path.splitext(rel_fname)[1].lower()
        lang_name = EXT_TO_LANG.get(ext)
        if not lang_name or lang_name not in LANGUAGE_QUERIES:
            return []

        parser = get_parser(lang_name)
        language = get_language(lang_name)
        tree = parser.parse(code.encode("utf-8"))

        query = Query(language, LANGUAGE_QUERIES[lang_name])
        cursor = QueryCursor(query)
        captures_by_name = cursor.captures(tree.root_node)

        tags: List[Tag] = []
        for capture_name, nodes in captures_by_name.items():
            if "definition." in capture_name:
                kind = "def"
            elif "reference." in capture_name:
                kind = "ref"
            else:
                continue

            for node in nodes:
                ident = node.text.decode("utf-8") if node.text else ""
                if ident:
                    tags.append(
                        Tag(
                            rel_fname=rel_fname,
                            abs_fname=abs_fname,
                            line=node.start_point[0],
                            name=ident,
                            kind=kind,
                        )
                    )

        # Fallback: if definitions exist but no references were captured, tokenize identifiers
        has_defs = any(t.kind == "def" for t in tags)
        has_refs = any(t.kind == "ref" for t in tags)
        if has_defs and not has_refs:
            for line_idx, line_str in enumerate(code.splitlines()):
                for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", line_str):
                    tags.append(Tag(rel_fname, abs_fname, line_idx, ident, "ref"))

        self.cache[abs_fname] = {"mtime": mtime, "tags": tags}
        return tags

    def rank_tags(
        self,
        all_tags_by_file: Dict[str, List[Tag]],
        active_files: Optional[Set[str]] = None,
        mentioned_idents: Optional[Set[str]] = None,
    ) -> List[Tag]:
        active_files = active_files or set()
        mentioned_idents = mentioned_idents or set()

        defines: Dict[str, Set[str]] = defaultdict(set)
        references: Dict[str, List[str]] = defaultdict(list)
        definitions: Dict[Tuple[str, str], List[Tag]] = defaultdict(list)

        for rel_fname, tags in all_tags_by_file.items():
            for tag in tags:
                if tag.kind == "def":
                    defines[tag.name].add(rel_fname)
                    definitions[(rel_fname, tag.name)].append(tag)
                elif tag.kind == "ref":
                    references[tag.name].append(rel_fname)

        if not references:
            for ident, def_files in defines.items():
                references[ident].extend(def_files)

        graph = nx.MultiDiGraph()
        all_files = list(all_tags_by_file.keys())
        for f in all_files:
            graph.add_node(f)

        # PageRank personalization vector
        personalization: Dict[str, float] = {}
        if all_files:
            base_weight = 100.0 / len(all_files)
            for f in all_files:
                score = 0.0
                if f in active_files:
                    score += base_weight
                parts = set(Path(f).parts) | {Path(f).name, Path(f).stem}
                if parts & mentioned_idents:
                    score += base_weight
                if score > 0:
                    personalization[f] = score

        # Weighted directed edges: referencer -> definer
        for ident in set(defines.keys()) & set(references.keys()):
            definers = defines[ident]
            mul = 1.0

            is_multiword = (
                ("_" in ident or "-" in ident) and any(c.isalpha() for c in ident)
            ) or (any(c.islower() for c in ident) and any(c.isupper() for c in ident))

            if ident in mentioned_idents:
                mul *= 10.0
            if is_multiword and len(ident) >= 8:
                mul *= 10.0
            if ident.startswith("_"):
                mul *= 0.1
            if len(definers) > 5:
                mul *= 0.1

            ref_counts = Counter(references[ident])
            for referencer, count in ref_counts.items():
                edge_mul = mul * (50.0 if referencer in active_files else 1.0)
                weight = edge_mul * math.sqrt(count)
                for definer in definers:
                    graph.add_edge(referencer, definer, weight=weight, ident=ident)

        # Small self-edge for unreferenced definitions so isolated entrypoints still appear
        for ident, definers in defines.items():
            if ident not in references:
                for definer in definers:
                    graph.add_edge(definer, definer, weight=0.1, ident=ident)

        if len(graph.nodes) == 0:
            return []

        pagerank_kwargs = {"weight": "weight"}
        if personalization:
            pagerank_kwargs["personalization"] = personalization
            pagerank_kwargs["dangling"] = personalization

        try:
            ranks = nx.pagerank(graph, **pagerank_kwargs)
        except Exception:
            ranks = {node: 1.0 / len(graph.nodes) for node in graph.nodes}

        # Distribute each file's PageRank across outgoing edges to (definer, ident)
        ranked_defs: Dict[Tuple[str, str], float] = defaultdict(float)
        for src in graph.nodes:
            out_edges = list(graph.out_edges(src, data=True))
            total_out = sum(data.get("weight", 1.0) for _, _, data in out_edges)
            if total_out <= 0:
                continue
            src_rank = ranks.get(src, 0.0)
            for _, dst, data in out_edges:
                ident = data.get("ident")
                if ident:
                    w = data.get("weight", 1.0)
                    ranked_defs[(dst, ident)] += src_rank * (w / total_out)

        sorted_pairs = sorted(
            ranked_defs.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
        )

        ordered_tags: List[Tag] = []
        for (rel_fname, ident), _score in sorted_pairs:
            ordered_tags.extend(definitions.get((rel_fname, ident), []))

        # Ensure every file has at least a placeholder entry if it had definitions
        seen_files = {t.rel_fname for t in ordered_tags}
        for rel_fname, tags in all_tags_by_file.items():
            if rel_fname not in seen_files:
                defs = [t for t in tags if t.kind == "def"]
                if defs:
                    ordered_tags.extend(defs)
                else:
                    ordered_tags.append(Tag(rel_fname, os.path.join(self.root_dir, rel_fname), -1, "", "file"))

        return ordered_tags

    def render_tree(self, tags_slice: List[Tag], codebase: Dict[str, str]) -> str:
        grouped: Dict[str, List[int]] = defaultdict(list)
        file_order: List[str] = []
        for tag in tags_slice:
            if tag.rel_fname not in grouped:
                file_order.append(tag.rel_fname)
            if tag.line >= 0:
                grouped[tag.rel_fname].append(tag.line)

        chunks: List[str] = []
        for rel_fname in file_order:
            code = codebase.get(rel_fname, "")
            lines_of_interest = sorted(set(grouped[rel_fname]))
            chunks.append(f"{rel_fname}:")
            if not lines_of_interest or not code.strip():
                continue

            try:
                ctx = TreeContext(
                    rel_fname,
                    code if code.endswith("\n") else code + "\n",
                    color=False,
                    line_number=False,
                    child_context=False,
                    last_line=False,
                    margin=0,
                    mark_lois=False,
                )
                ctx.lines_of_interest = set(lines_of_interest)
                ctx.add_context()
                formatted = ctx.format()
                truncated = "\n".join(line[:100] for line in formatted.splitlines())
                chunks.append(truncated)
            except Exception:
                code_lines = code.splitlines()
                for ln in lines_of_interest:
                    if 0 <= ln < len(code_lines):
                        chunks.append(f"│{code_lines[ln][:100]}")

        return "\n".join(chunks) + "\n"

    def build_repository_map(
        self,
        codebase: Dict[str, str],
        max_tokens: Optional[int] = None,
        active_files: Optional[Set[str]] = None,
        mentioned_idents: Optional[Set[str]] = None,
    ) -> dict:
        budget = max_tokens or self.max_map_tokens
        all_tags_by_file: Dict[str, List[Tag]] = {}
        exported_symbols: Dict[str, List[str]] = {}
        dependencies_by_file: Dict[str, List[str]] = {}

        for rel_fname, code in codebase.items():
            tags = self.extract_tags(rel_fname, code)
            all_tags_by_file[rel_fname] = tags
            exported_symbols[rel_fname] = sorted({t.name for t in tags if t.kind == "def"})

        # Compute file-level dependency links for display/context
        symbol_to_def_files: Dict[str, Set[str]] = defaultdict(set)
        for rel_fname, tags in all_tags_by_file.items():
            for t in tags:
                if t.kind == "def":
                    symbol_to_def_files[t.name].add(rel_fname)

        for rel_fname, tags in all_tags_by_file.items():
            deps: Set[str] = set()
            for t in tags:
                if t.kind == "ref":
                    for def_file in symbol_to_def_files.get(t.name, set()):
                        if def_file != rel_fname:
                            deps.add(def_file)
            dependencies_by_file[rel_fname] = sorted(deps)

        ranked_tags = self.rank_tags(all_tags_by_file, active_files, mentioned_idents)
        num_tags = len(ranked_tags)
        if num_tags == 0:
            return {
                "repo_map_text": "",
                "estimated_tokens": 0,
                "exported_symbols": exported_symbols,
                "dependencies_by_file": dependencies_by_file,
                "all_tags_by_file": all_tags_by_file,
            }

        # Binary search prefix length to stay within token budget
        low = 0
        high = num_tags
        mid = min(max(1, budget // 25), num_tags)
        best_tree = ""
        best_tokens = 0

        while low <= high:
            candidate_tree = self.render_tree(ranked_tags[:mid], codebase)
            tokens = self._estimate_tokens(candidate_tree)
            pct_err = abs(tokens - budget) / max(1, budget)

            if (tokens <= budget and tokens > best_tokens) or pct_err < 0.15:
                best_tree = candidate_tree
                best_tokens = tokens
                if pct_err < 0.15:
                    break

            if tokens < budget:
                low = mid + 1
            else:
                high = mid - 1

            mid = (low + high) // 2

        if not best_tree:
            best_tree = self.render_tree(ranked_tags[:1], codebase)
            best_tokens = self._estimate_tokens(best_tree)

        return {
            "repo_map_text": best_tree,
            "estimated_tokens": best_tokens,
            "exported_symbols": exported_symbols,
            "dependencies_by_file": dependencies_by_file,
            "all_tags_by_file": all_tags_by_file,
        }