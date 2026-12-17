# ignore_manager.py
import os
from typing import Dict, List, Optional, Tuple

import pathspec


# Built-in default ignore patterns modeled on Repomix's `defaultIgnore.ts`
DEFAULT_IGNORE_PATTERNS: List[str] = [
    # VCS & IDE
    ".git/",
    ".svn/",
    ".hg/",
    ".idea/",
    ".vscode/",
    # Dependencies & Virtual Environments
    "node_modules/",
    ".venv/",
    "venv/",
    "env/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    # Build & Bundle Outputs
    "dist/",
    "build/",
    "out/",
    "target/",
    ".next/",
    ".nuxt/",
    "coverage/",
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.chunk.js",
    "*.map",
    # Lockfiles
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    # Sensitive Secrets & Local Caches
    ".env",
    ".env.*",
    "!.env.example",
    "*.pem",
    "*.key",
    ".workatom.tags.cache/",
    ".workatom.llm.cache/",
    ".workatom.artifacts.cache/",
    ".workatom.index.sqlite*",
    "repomix-output.xml",
    "WorkAtom-doc.xml",
]

IGNORE_CONTROL_FILES = {".gitignore", ".ignore", ".atomicignore"}


def _to_posix_rel(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return "" if norm == "." else norm


class IgnoreManager:
    """
    Repomix + PathSpec layered ignore engine:
    - Evaluates built-in defaults, root/nested `.gitignore`, `.ignore`, and `.atomicignore`
      using `pathspec` (`gitwildmatch`).
    - Preserves Git semantics: deeper directory ignore rules override ancestor rules,
      `!pattern` re-includes files inside non-excluded directories, and pruned parent
      directories are never traversed.
    - Supports optional candidate `include_patterns` (selection filter, never overrides hard ignores).
    """

    def __init__(
        self,
        root_dir: str,
        use_defaults: bool = True,
        use_gitignore: bool = True,
        use_dot_ignore: bool = True,
        include_patterns: Optional[List[str]] = None,
        extra_exclude_patterns: Optional[List[str]] = None,
    ):
        self.root_dir = os.path.abspath(root_dir)
        self.use_defaults = use_defaults
        self.use_gitignore = use_gitignore
        self.use_dot_ignore = use_dot_ignore

        base_rules: List[str] = []
        if use_defaults:
            base_rules.extend(DEFAULT_IGNORE_PATTERNS)
        if extra_exclude_patterns:
            base_rules.extend(extra_exclude_patterns)

        self._base_spec = pathspec.PathSpec.from_lines("gitwildmatch", base_rules)
        self._include_spec = (
            pathspec.PathSpec.from_lines("gitwildmatch", include_patterns)
            if include_patterns
            else None
        )
        # Cache of compiled per-directory specs: rel_dir ("" for root) -> Optional[PathSpec]
        self._dir_specs: Dict[str, Optional[pathspec.PathSpec]] = {}
        self.load_directory_rules("")

    def load_directory_rules(self, rel_dir: str) -> None:
        """Loads `.gitignore`, `.ignore`, and `.atomicignore` for `rel_dir` if not already cached."""
        rel_dir = _to_posix_rel(rel_dir)
        if rel_dir in self._dir_specs:
            return

        abs_dir = os.path.join(self.root_dir, rel_dir) if rel_dir else self.root_dir
        collected_lines: List[str] = []

        ordered_files: List[str] = []
        if self.use_gitignore:
            ordered_files.append(".gitignore")
        if self.use_dot_ignore:
            ordered_files.append(".ignore")
        ordered_files.append(".atomicignore")

        for fname in ordered_files:
            fpath = os.path.join(abs_dir, fname)
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                        collected_lines.extend(fh.read().splitlines())
                except OSError:
                    pass

        self._dir_specs[rel_dir] = (
            pathspec.PathSpec.from_lines("gitwildmatch", collected_lines)
            if collected_lines
            else None
        )

    def _ancestor_dirs(self, rel_path: str) -> List[str]:
        parts = [p for p in _to_posix_rel(rel_path).split("/") if p]
        ancestors = [""]
        for i in range(1, len(parts)):
            ancestors.append("/".join(parts[:i]))
        return ancestors

    def is_ignored(self, rel_path: str, is_dir: bool = False) -> Tuple[bool, str]:
        """
        Returns `(ignored, reason)` by checking built-in defaults followed by ancestor-to-leaf
        directory ignore specs so deeper `.gitignore` / `.atomicignore` negations win cleanly.
        """
        posix = _to_posix_rel(rel_path)
        if not posix:
            return False, ""

        base_name = posix.rsplit("/", 1)[-1]
        if not is_dir and base_name in IGNORE_CONTROL_FILES:
            return True, "ignore_control_file"

        probe = f"{posix}/" if is_dir else posix
        ignored = False
        reason = ""

        # 1. Built-in & config excludes
        base_res = self._base_spec.check_file(probe)
        if base_res.include is not None:
            ignored = bool(base_res.include)
            reason = "default_or_custom_ignore" if ignored else ""

        # 2. Layered ancestor -> child directory ignore files (.gitignore, .ignore, .atomicignore)
        for anc in self._ancestor_dirs(posix):
            self.load_directory_rules(anc)
            spec = self._dir_specs.get(anc)
            if spec is None:
                continue
            sub_probe = probe[len(anc) + 1 :] if anc else probe
            res = spec.check_file(sub_probe)
            if res.include is not None:
                ignored = bool(res.include)
                reason = f"ignore_rule({anc or 'root'})" if ignored else ""

        return ignored, reason

    def matches_include_filter(self, rel_path: str) -> bool:
        """Optional candidate inclusion filter (does not bypass `is_ignored`)."""
        if self._include_spec is None:
            return True
        return self._include_spec.match_file(_to_posix_rel(rel_path))