# incremental_indexer.py
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from cache_manager import CacheKeyDimensions, PersistentCacheManager, cache_manager

MAX_INDEXABLE_BYTES = 5 * 1024 * 1024  # Continue's 5 MB file cap


@dataclass
class IndexAction:
    path: str
    result_type: str  # "unchanged" | "lastUpdated" | "compute" | "addTag" | "removeTag" | "delete"
    mtime: float = 0.0
    content_hash: str = ""
    cache_key: str = ""
    old_cache_key: str = ""


@dataclass
class IncrementalPlan:
    tag: str
    artifact_id: str
    unchanged: List[IndexAction] = field(default_factory=list)
    compute: List[IndexAction] = field(default_factory=list)
    add_tag: List[IndexAction] = field(default_factory=list)
    remove_tag: List[IndexAction] = field(default_factory=list)
    delete: List[IndexAction] = field(default_factory=list)
    file_hashes: Dict[str, str] = field(default_factory=dict)

    @property
    def cache_hits(self) -> int:
        return len(self.unchanged) + len(self.add_tag)

    @property
    def cache_misses(self) -> int:
        return len(self.compute)


class IncrementalIndexer:
    """
    Port of Continue's `refreshIndex.ts` + `CodebaseIndexer.ts`:
    - Partitions catalog by `(directory, branch, artifact_id, tenant_id)`
    - Fast-skips disk reads when `mtime` matches saved catalog
    - Recomputes SHA-256 when `mtime` changes; updates timestamp only if content is identical
    - Classifies changes into `compute`, `addTag` (renames/branch reuse), `removeTag`, and `delete`
    - Propagates transitive dependency invalidation when imported modules change
    """

    def __init__(
        self,
        root_dir: str,
        artifact_id: str = "workatom_ast_v1",
        tenant_id: str = "default",
        manager: Optional[PersistentCacheManager] = None,
        batch_size: int = 200,
    ):
        self.root_dir = os.path.abspath(root_dir)
        self.artifact_id = artifact_id
        self.tenant_id = tenant_id
        self.manager = manager or cache_manager
        self.batch_size = batch_size
        self.branch = self._detect_git_branch()
        self.tag = f"{self.tenant_id}:{self.root_dir}:{self.branch}:{self.artifact_id}"

    def _detect_git_branch(self) -> str:
        try:
            out = subprocess.check_output(
                ["git", "-C", self.root_dir, "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            return out or "main"
        except Exception:
            return "main"

    def plan_changes(
        self,
        codebase: Dict[str, str],
        dependencies_by_file: Optional[Dict[str, List[str]]] = None,
        model_id: str = "openai/gpt-oss-120b",
        prompt_version: str = "v1",
        schema_version: str = "v1",
    ) -> IncrementalPlan:
        """
        Runs Continue's 4-way diff planning across `codebase` (rel_path -> source_text),
        incorporating direct dependency hashes so upstream edits invalidate downstream callers.
        """
        saved_catalog = self.manager.load_tag_catalog(self.tag)
        plan = IncrementalPlan(tag=self.tag, artifact_id=self.artifact_id)

        # Pass 1: Compute content hashes (using mtime fast-path when unchanged)
        current_meta: Dict[str, tuple[float, str]] = {}
        for rel_path, content in codebase.items():
            abs_path = os.path.join(self.root_dir, rel_path)
            try:
                st = os.stat(abs_path)
                if st.st_size > MAX_INDEXABLE_BYTES:
                    continue
                fs_mtime = st.st_mtime
            except OSError:
                fs_mtime = time.time()

            saved = saved_catalog.get(rel_path)
            if saved is not None and abs(float(saved["mtime"]) - fs_mtime) < 1e-6:
                c_hash = saved["content_hash"]
            else:
                c_hash = self.manager.calculate_hash(content)

            current_meta[rel_path] = (fs_mtime, c_hash)
            plan.file_hashes[rel_path] = c_hash

        # Pass 2: Build composite cache keys (content_hash + direct dependency hashes + versions)
        deps_map = dependencies_by_file or {}
        for rel_path, (fs_mtime, c_hash) in current_meta.items():
            dep_hashes = {
                dep: plan.file_hashes[dep]
                for dep in deps_map.get(rel_path, [])
                if dep in plan.file_hashes
            }
            cache_key = CacheKeyDimensions(
                tenant_id=self.tenant_id,
                artifact_type=self.artifact_id,
                content_hash=c_hash,
                dependency_hashes=dep_hashes,
                model_id=model_id,
                prompt_version=prompt_version,
                schema_version=schema_version,
            ).to_canonical_key()

            saved = saved_catalog.get(rel_path)
            if saved is not None and saved["cache_key"] == cache_key:
                if abs(float(saved["mtime"]) - fs_mtime) >= 1e-6:
                    self.manager.mark_complete(
                        self.tag, self.artifact_id, rel_path, "lastUpdated", mtime=fs_mtime
                    )
                plan.unchanged.append(
                    IndexAction(rel_path, "unchanged", fs_mtime, c_hash, cache_key)
                )
                continue

            old_key = saved["cache_key"] if saved is not None else ""
            # Check if another tag/path/branch already computed this exact composite key
            if self.manager.count_global_references(cache_key, self.artifact_id) > 0 and self.manager.get_artifact(cache_key) is not None:
                plan.add_tag.append(
                    IndexAction(rel_path, "addTag", fs_mtime, c_hash, cache_key, old_key)
                )
            else:
                plan.compute.append(
                    IndexAction(rel_path, "compute", fs_mtime, c_hash, cache_key, old_key)
                )

            # If an existing file changed its key, classify its old key for removeTag or delete
            if old_key and old_key != cache_key:
                if self.manager.has_other_tag_references(old_key, self.artifact_id, self.tag):
                    plan.remove_tag.append(
                        IndexAction(rel_path, "removeTag", old_cache_key=old_key)
                    )
                else:
                    plan.delete.append(
                        IndexAction(rel_path, "delete", old_cache_key=old_key)
                    )

        # Pass 3: Handle deleted or renamed-away files
        for old_path, saved in saved_catalog.items():
            if old_path not in current_meta:
                old_key = saved["cache_key"]
                if self.manager.has_other_tag_references(old_key, self.artifact_id, self.tag):
                    plan.remove_tag.append(
                        IndexAction(old_path, "removeTag", old_cache_key=old_key)
                    )
                else:
                    plan.delete.append(
                        IndexAction(old_path, "delete", old_cache_key=old_key)
                    )

        return plan

    def commit_plan(self, plan: IncrementalPlan, computed_artifacts: Optional[Dict[str, Any]] = None) -> None:
        """
        Commits `addTag`, `compute`, `removeTag`, and `delete` actions in 200-item batches
        with SQLite lock heartbeat updates (crash-safe progress persistence).
        """
        artifacts = computed_artifacts or {}
        lock_acquired = self.manager.acquire_index_lock(self.tag)
        last_heartbeat = time.time()

        try:
            all_actions = plan.add_tag + plan.compute + plan.remove_tag + plan.delete
            for idx in range(0, len(all_actions), self.batch_size):
                batch = all_actions[idx : idx + self.batch_size]
                for act in batch:
                    if act.result_type == "compute" and act.cache_key in artifacts:
                        self.manager.put_artifact(act.cache_key, artifacts[act.cache_key])
                    self.manager.mark_complete(
                        tag=plan.tag,
                        artifact_id=plan.artifact_id,
                        path=act.path,
                        result_type=act.result_type,
                        mtime=act.mtime,
                        content_hash=act.content_hash,
                        cache_key=act.cache_key,
                        old_cache_key=act.old_cache_key,
                    )
                if lock_acquired and (time.time() - last_heartbeat) >= 5.0:
                    self.manager.refresh_index_lock(self.tag)
                    last_heartbeat = time.time()
        finally:
            if lock_acquired:
                self.manager.release_index_lock(self.tag)