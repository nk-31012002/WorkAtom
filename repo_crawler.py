# repo_crawler.py
import os
from collections import Counter
from typing import Dict, List, Optional

from file_filter import FileFilter
from ignore_manager import IgnoreManager


class RepositoryCrawler:
    def __init__(
        self,
        target_directory: str,
        max_file_bytes: int = 512 * 1024,
        include_patterns: Optional[List[str]] = None,
        extra_exclude_patterns: Optional[List[str]] = None,
        skip_generated: bool = True,
        skip_minified: bool = True,
    ):
        self.target_directory = os.path.abspath(target_directory)
        self.ignore_manager = IgnoreManager(
            root_dir=self.target_directory,
            include_patterns=include_patterns,
            extra_exclude_patterns=extra_exclude_patterns,
        )
        self.file_filter = FileFilter(
            ignore_manager=self.ignore_manager,
            max_file_bytes=max_file_bytes,
            skip_generated=skip_generated,
            skip_minified=skip_minified,
        )
        self.last_skip_stats: Counter[str] = Counter()
        self.file_tiers: Dict[str, str] = {}

    def scan_repository(self) -> Dict[str, str]:
        """
        Crawls the target directory using Repomix-style layered ignore rules + pre-AST
        generated/minified/binary filtering.
        Returns `{ "relative/path/to/file.py": "source_text" }`.
        """
        codebase_matrix: Dict[str, str] = {}
        self.last_skip_stats.clear()
        self.file_tiers.clear()

        print(f"\n🔍 [Crawler] Initializing intelligent filesystem scan of: {self.target_directory}")

        if not os.path.exists(self.target_directory):
            print(f"[!] Error: Target directory '{self.target_directory}' does not exist.")
            return codebase_matrix

        for root, dirs, files in os.walk(self.target_directory):
            rel_dir = os.path.relpath(root, self.target_directory)
            rel_dir = "" if rel_dir == "." else rel_dir
            self.ignore_manager.load_directory_rules(rel_dir)

            # Prune ignored subdirectories before descending (matches Git & Repomix traversal)
            kept_dirs: List[str] = []
            for d in sorted(dirs):
                d_rel = os.path.join(rel_dir, d) if rel_dir else d
                ignored, reason = self.ignore_manager.is_ignored(d_rel, is_dir=True)
                if ignored:
                    self.last_skip_stats[reason] += 1
                else:
                    kept_dirs.append(d)
            dirs[:] = kept_dirs

            for fname in sorted(files):
                rel_path = os.path.join(rel_dir, fname) if rel_dir else fname
                full_path = os.path.join(root, fname)

                pre_decision = self.file_filter.evaluate_path_before_read(rel_path, full_path)
                if not pre_decision.include:
                    if pre_decision.reason != "unsupported_extension":
                        self.last_skip_stats[pre_decision.reason] += 1
                    continue

                try:
                    with open(full_path, "rb") as fh:
                        raw_bytes = fh.read()
                except OSError:
                    self.last_skip_stats["unreadable_file"] += 1
                    continue

                text, post_decision = self.file_filter.evaluate_bytes(rel_path, raw_bytes)
                if not post_decision.include or text is None:
                    self.last_skip_stats[post_decision.reason] += 1
                    continue

                codebase_matrix[rel_path] = text
                self.file_tiers[rel_path] = post_decision.tier

        skipped_summary = ", ".join(f"{k}={v}" for k, v in sorted(self.last_skip_stats.items()))
        print(
            f"✅ [Crawler] Scan complete. Selected {len(codebase_matrix)} clean source modules"
            + (f" (Filtered out: {skipped_summary})." if skipped_summary else ".")
        )
        return codebase_matrix


if __name__ == "__main__":
    crawler = RepositoryCrawler(".")
    found_files = crawler.scan_repository()
    print("\nDiscovered Modules:")
    for path in found_files.keys():
        print(f" -> {path} [{crawler.file_tiers.get(path, 'full')}]")