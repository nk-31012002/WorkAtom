# async_map_reduce.py
import os
import asyncio
import time
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from cache_manager import cache_manager
from dependency_graph import build_dependency_graphs
from hierarchical_reducer import reduce_hierarchy_to_overview
from incremental_indexer import IncrementalIndexer
from module_clusterer import cluster_repository_modules
from repo_crawler import RepositoryCrawler
from repo_map_engine import RepoMapEngine
from token_budget import budget_manager


class FileSummary(BaseModel):
    filename: str
    exported_functions: List[str] = Field(
        description="Names of top-level functions or classes found in this file."
    )
    dependencies: List[str] = Field(
        default_factory=list,
        description="Other repository files referenced by this module.",
    )
    core_purpose: str = Field(
        description="One-sentence high-level summary of what this module handles."
    )


class SystemArchitectureMap(BaseModel):
    total_files_processed: int
    system_overview: str = Field(
        description="A cohesive summary explaining how these files collaborate."
    )
    module_index: List[FileSummary]



async def build_architecture_from_repomap(
    target_dir: str,
    codebase: Dict[str, str],
    max_map_tokens: int = 2048,
) -> tuple[SystemArchitectureMap, dict]:
    """
    Replaces N-file full-source LLM map calls with:
    1) Local Tree-sitter + mtime cache + PageRank RepoMap generation (0 LLM calls)
    2) A single token-budgeted Reduce Architect LLM call
    """
    start_time = time.time()
    engine = RepoMapEngine(target_dir, max_map_tokens=max_map_tokens)
    map_bundle = engine.build_repository_map(codebase, max_tokens=max_map_tokens)

    raw_total_chars = sum(len(code) for code in codebase.values())
    map_chars = len(map_bundle["repo_map_text"])
    print(
        f"[RepoMap Engine] ⚡ Compressed {len(codebase)} files "
        f"({raw_total_chars:,} chars -> {map_chars:,} chars, ~{map_bundle['estimated_tokens']} tokens) "
        f"in {time.time() - start_time:.2f}s"
    )

    # Continue-style 4-way incremental diff (mtime + SHA-256 + dependency invalidation)
    indexer = IncrementalIndexer(root_dir=target_dir, artifact_id="repomap_summary_v1")
    inc_plan = indexer.plan_changes(
        codebase=codebase,
        dependencies_by_file=map_bundle["dependencies_by_file"],
        prompt_version="arch_v1",
        schema_version="v1",
    )
    print(
        f"[Incremental Indexer] ♻️ {inc_plan.cache_hits} cached/reused files | "
        f"{inc_plan.cache_misses} new/modified files | "
        f"{len(inc_plan.delete) + len(inc_plan.remove_tag)} removed"
    )

    # Load previously cached per-file summaries for unchanged / renamed (`addTag`) files
    cached_summaries: Dict[str, str] = {}
    for act in inc_plan.unchanged + inc_plan.add_tag:
        art = cache_manager.get_artifact(act.cache_key)
        if isinstance(art, dict) and art.get("core_purpose"):
            cached_summaries[act.path] = art["core_purpose"]

    # 1. Reuse StaticAnalyzer's pre-computed NetworkX dependency graph & PageRank bundle ($0 tokens)
    static_repo = map_bundle.get("static_analysis")
    graph_bundle = (
        static_repo.graph_bundle
        if static_repo is not None
        else build_dependency_graphs(
            codebase=codebase,
            dependencies_by_file=map_bundle["dependencies_by_file"],
            exported_symbols=map_bundle["exported_symbols"],
        )
    )

    # 2. Cluster files into hierarchical module communities ($0 tokens)
    hierarchy_levels = cluster_repository_modules(graph_bundle, max_leaf_files=12)
    root_clusters = hierarchy_levels.get(0, [])
    print(
        f"[Module Clusterer] 🧩 Grouped {len(codebase)} files into "
        f"{len(root_clusters)} top-level module(s) across {len(hierarchy_levels)} hierarchy level(s)."
    )

    # 3. Bottom-up token-budgeted hierarchical Map-Reduce (Function -> File -> Module -> Repository)
    system_overview = await reduce_hierarchy_to_overview(
        levels=hierarchy_levels,
        graph_bundle=graph_bundle,
        cached_file_purposes=cached_summaries,
        file_hashes=inc_plan.file_hashes,
    )
    map_bundle["module_clusters"] = root_clusters

    # 4. Python deterministically assembles the final module index (never regenerated via LLM)
    cluster_label_by_file: Dict[str, str] = {}
    for comm in root_clusters:
        for f in comm.member_files:
            cluster_label_by_file[f] = comm.label

    final_modules: List[FileSummary] = []
    resolved_purpose_by_file: Dict[str, str] = {}

    for fname in codebase.keys():
        mod_label = cluster_label_by_file.get(fname, "Core")
        purpose = cached_summaries.get(fname, f"[{mod_label}] Module indexed via AST dependency graph.")
        resolved_purpose_by_file[fname] = purpose
        final_modules.append(
            FileSummary(
                filename=fname,
                exported_functions=map_bundle["exported_symbols"].get(fname, []),
                dependencies=map_bundle["dependencies_by_file"].get(fname, []),
                core_purpose=purpose,
            )
        )

    architecture_map = SystemArchitectureMap(
        total_files_processed=len(codebase),
        system_overview=system_overview,
        module_index=final_modules,
    )

    # Persist newly computed file entries in SQLite WAL & clean up deleted/renamed tags
    computed_artifacts = {
        act.cache_key: {
            "core_purpose": resolved_purpose_by_file.get(act.path, "Module indexed via AST structural map."),
            "deps": map_bundle["dependencies_by_file"].get(act.path, []),
        }
        for act in inc_plan.compute
    }
    indexer.commit_plan(inc_plan, computed_artifacts=computed_artifacts)

    stats = budget_manager.summary_stats()
    if stats["calls"] > 0:
        print(
            f"[Token Budget] 📊 Pre-call estimate drift: {stats['avg_input_drift']:+.1f} tokens "
            f"(Total tracked: {stats['total_tokens']} tokens)"
        )

    architecture_map.total_files_processed = len(codebase)
    architecture_map.module_index = final_modules
    return architecture_map, map_bundle


async def main():
    target_repo_folder = "."
    crawler = RepositoryCrawler(target_repo_folder)
    live_codebase = crawler.scan_repository()

    if not live_codebase:
        print("[!] No scan targets resolved. Terminating process.")
        return

    print("\n⚡ Initializing RepoMap-Powered Architecture Pipeline...")
    global_start = time.time()

    final_architecture_map, _ = await build_architecture_from_repomap(
        target_repo_folder, live_codebase
    )

    total_elapsed = time.time() - global_start
    print("\n==================================================")
    print(f"🎯 REPOSITORY COMPILATION COMPLETE (Total Time: {total_elapsed:.2f}s)")
    print("==================================================")
    print(f"System Overview:\n{final_architecture_map.system_overview}\n")
    print("Compiled Module Index:")
    for module in final_architecture_map.module_index:
        print(f" 📂 {module.filename}")
        print(f"    ↳ Symbols: {module.exported_functions}")
        print(f"    ↳ Dependencies: {module.dependencies}")
        print(f"    ↳ Responsibility: {module.core_purpose}")


if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        print("[!] ERROR: Please set your GROQ_API_KEY environment variable.")
    else:
        asyncio.run(main())