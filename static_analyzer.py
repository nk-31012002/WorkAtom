# static_analyzer.py
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from dependency_graph import RepoGraphBundle, build_dependency_graphs
from symbol_extractor import FileAnalysis, SymbolRecord, analyze_file_symbols


@dataclass
class StaticRepositoryAnalysis:
    analyses_by_file: Dict[str, FileAnalysis]
    exported_symbols: Dict[str, List[str]]
    dependencies_by_file: Dict[str, List[str]]
    external_imports_by_file: Dict[str, List[str]]
    syntax_error_files: List[str]
    graph_bundle: RepoGraphBundle


class StaticAnalyzer:
    """
    Unified deterministic $0-token static analysis engine:
    1. Extracts functions, classes, methods, signatures, imports, and references via Tree-sitter.
    2. Resolves intra-repository Python & JS/TS import paths accurately (eliminating false
       symbol-collision edges while falling back to symbol-reference matching for dynamic calls).
    3. Builds weighted NetworkX dependency graphs & PageRank centrality scores.
    """

    def __init__(self, root_dir: str):
        self.root_dir = os.path.abspath(root_dir)

    @staticmethod
    def _build_file_lookup(codebase: Dict[str, str]) -> Dict[str, str]:
        """Maps normalized module paths (without extensions & index/__init__ variants) -> rel_path."""
        lookup: Dict[str, str] = {}
        for rel_path in codebase.keys():
            norm = rel_path.replace("\\", "/")
            no_ext = os.path.splitext(norm)[0]
            lookup[norm] = rel_path
            lookup[no_ext] = rel_path
            if no_ext.endswith("/__init__"):
                lookup[no_ext[: -len("/__init__")]] = rel_path
            elif no_ext.endswith("/index"):
                lookup[no_ext[: -len("/index")]] = rel_path
        return lookup

    def _resolve_import_target(
        self,
        src_rel_path: str,
        module: str,
        imported_names: tuple[str, ...],
        relative_level: int,
        lookup: Dict[str, str],
    ) -> Optional[str]:
        src_dir = os.path.dirname(src_rel_path.replace("\\", "/"))

        # 1. JS/TS relative import (`./foo`, `../bar/baz`) or `@/` alias
        if module.startswith("."):
            joined = os.path.normpath(os.path.join(src_dir, module)).replace("\\", "/")
            return lookup.get(joined)

        if module.startswith("@/"):
            sub = module[2:]
            for prefix in ("frontend/src/", "src/", ""):
                hit = lookup.get(f"{prefix}{sub}")
                if hit:
                    return hit

        # 2. Python relative import (`from . import x`, `from ..core import security`)
        if relative_level > 0:
            base = src_dir
            for _ in range(relative_level - 1):
                base = os.path.dirname(base)
            mod_path = module.replace(".", "/") if module else ""
            candidate = os.path.normpath(os.path.join(base, mod_path)).replace("\\", "/") if mod_path else base
            if candidate in lookup:
                return lookup[candidate]
            for name in imported_names:
                sub_cand = f"{candidate}/{name}".strip("/")
                if sub_cand in lookup:
                    return lookup[sub_cand]
            return None

        # 3. Python absolute intra-repo import (`from app.core.security import ...` or `import utils`)
        mod_slash = module.replace(".", "/")
        for prefix in ("", "backend/", "src/"):
            cand = f"{prefix}{mod_slash}"
            if cand in lookup:
                return lookup[cand]
            for name in imported_names:
                sub_cand = f"{cand}/{name}"
                if sub_cand in lookup:
                    return lookup[sub_cand]

        return None

    def analyze_repository(self, codebase: Dict[str, str]) -> StaticRepositoryAnalysis:
        analyses_by_file: Dict[str, FileAnalysis] = {}
        exported_symbols: Dict[str, List[str]] = {}
        dependencies_by_file: Dict[str, List[str]] = {}
        external_imports_by_file: Dict[str, List[str]] = {}
        syntax_error_files: List[str] = []

        lookup = self._build_file_lookup(codebase)
        symbol_to_def_files: Dict[str, Set[str]] = defaultdict(set)

        for rel_path, code in codebase.items():
            analysis = analyze_file_symbols(rel_path, code)
            analyses_by_file[rel_path] = analysis
            if analysis.has_syntax_errors:
                syntax_error_files.append(rel_path)

            defs = sorted({d.name for d in analysis.declarations})
            exported_symbols[rel_path] = defs
            for d_name in defs:
                symbol_to_def_files[d_name].add(rel_path)

        for rel_path, analysis in analyses_by_file.items():
            resolved_deps: Set[str] = set()
            ext_pkgs: Set[str] = set()

            # Primary: deterministic import resolution
            for imp in analysis.imports:
                target = self._resolve_import_target(
                    src_rel_path=rel_path,
                    module=imp.module,
                    imported_names=imp.imported_names,
                    relative_level=imp.relative_level,
                    lookup=lookup,
                )
                if target and target != rel_path:
                    resolved_deps.add(target)
                elif imp.module and imp.relative_level == 0 and not imp.module.startswith("."):
                    ext_pkgs.add(imp.module.split(".")[0].split("/")[0])

            # Secondary: if a file has no explicit imports (e.g., same-package script), match unique symbol refs
            if not resolved_deps:
                for ref in analysis.references:
                    definers = symbol_to_def_files.get(ref.name, set())
                    if len(definers) == 1:
                        only_def = next(iter(definers))
                        if only_def != rel_path:
                            resolved_deps.add(only_def)

            dependencies_by_file[rel_path] = sorted(resolved_deps)
            external_imports_by_file[rel_path] = sorted(ext_pkgs)

        graph_bundle = build_dependency_graphs(
            codebase=codebase,
            dependencies_by_file=dependencies_by_file,
            exported_symbols=exported_symbols,
        )

        return StaticRepositoryAnalysis(
            analyses_by_file=analyses_by_file,
            exported_symbols=exported_symbols,
            dependencies_by_file=dependencies_by_file,
            external_imports_by_file=external_imports_by_file,
            syntax_error_files=syntax_error_files,
            graph_bundle=graph_bundle,
        )

    def extract_symbol_slice(
        self,
        rel_path: str,
        raw_code: str,
        symbol_name: str,
        static_repo: Optional[StaticRepositoryAnalysis] = None,
    ) -> Optional[str]:
        """Extracts exact byte-sliced declaration + referenced helper signatures using shared AST analysis."""
        analysis = (
            static_repo.analyses_by_file.get(rel_path)
            if static_repo is not None
            else None
        ) or analyze_file_symbols(rel_path, raw_code)

        matched: Optional[SymbolRecord] = next(
            (d for d in analysis.declarations if d.name == symbol_name),
            None,
        )
        if matched is None:
            return None

        source_bytes = raw_code.encode("utf-8", errors="replace")
        sliced = source_bytes[matched.start_byte : matched.end_byte].decode("utf-8", errors="replace")

        if static_repo is not None:
            called_names = {r.name for r in analysis.references if r.line >= matched.start_line and r.line <= matched.end_line} - {symbol_name}
            helper_sigs: List[str] = []
            for other_file, other_analysis in static_repo.analyses_by_file.items():
                for decl in other_analysis.declarations:
                    if decl.name in called_names and decl.signature not in sliced:
                        helper_sigs.append(f"# {other_file}:{decl.start_line + 1} -> {decl.signature}")
            if helper_sigs:
                sliced += "\n\n# --- Referenced Helper Signatures ---\n" + "\n".join(sorted(set(helper_sigs)))

        return sliced