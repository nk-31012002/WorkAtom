# async_map_reduce.py
import os
import asyncio
import time
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from cache_manager import cache_manager
from code_chunker import chunk_code
from incremental_indexer import IncrementalIndexer
from llm_gateway import gateway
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

    # Prioritize the top 15 files ranked highest in the PageRank RepoMap instead of alphabetical order
    ranked_files = [
        line[:-1]
        for line in map_bundle["repo_map_text"].splitlines()
        if line.endswith(":") and line[:-1] in codebase
    ]
    for fname in codebase.keys():
        if fname not in ranked_files:
            ranked_files.append(fname)
    top_files = ranked_files[:15]
    structural_manifest = "\n".join(
        f"- {fname} | Symbols: {map_bundle['exported_symbols'].get(fname, [])} "
        f"| Dependencies: {map_bundle['dependencies_by_file'].get(fname, [])}"
        for fname in top_files
    )

    prompt = f"""
    You are the Lead Systems Architect. Analyze this PageRank-ordered, AST-elided repository map
    and structural dependency manifest. Produce a unified global architecture summary and a
    one-sentence core purpose for each listed module.

    Dependency Manifest:
    {structural_manifest}

    Ranked Structural Repository Map:
    ```text
    {chunk_code(map_bundle['repo_map_text'], filename='repo_map.txt', max_chunk_tokens=max_map_tokens)[0].content if map_bundle['repo_map_text'].strip() else ''}
    ```
    """

    architecture_map = await gateway.complete_async(
        messages=[{"role": "user", "content": prompt}],
        response_model=SystemArchitectureMap,
        temperature=0.2,
        max_tokens=3072,
        prefer_non_reasoning=True,
    )

    # Guarantee deterministic AST symbols & dependencies on every FileSummary, reusing cached purposes
    by_name = {m.filename: m for m in architecture_map.module_index}
    final_modules: List[FileSummary] = []
    resolved_purpose_by_file: Dict[str, str] = {}

    for fname in codebase.keys():
        existing = by_name.get(fname)
        purpose = (
            existing.core_purpose
            if existing
            else cached_summaries.get(fname, "Module indexed via AST structural map.")
        )
        resolved_purpose_by_file[fname] = purpose
        final_modules.append(
            FileSummary(
                filename=fname,
                exported_functions=map_bundle["exported_symbols"].get(fname, []),
                dependencies=map_bundle["dependencies_by_file"].get(fname, []),
                core_purpose=purpose,
            )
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