# hierarchical_reducer.py
import asyncio
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from cache_manager import CacheKeyDimensions, cache_manager
from code_chunker import chunk_code
from dependency_graph import RepoGraphBundle
from llm_gateway import gateway
from module_clusterer import ModuleCommunity
from token_budget import budget_manager


class CommunitySummaryOutput(BaseModel):
    module_name: str = Field(description="Concise architectural name for this module cluster.")
    architectural_role: str = Field(
        description="2-3 sentence synthesis of what this module does and how its members collaborate."
    )
    key_interactions: List[str] = Field(
        default_factory=list,
        description="Key cross-file interactions or dependencies exposed by this module.",
    )


class RepositorySynthesisOutput(BaseModel):
    system_overview: str = Field(
        description="Cohesive 3-5 sentence global architecture overview explaining how all modules collaborate."
    )


def _pack_items_into_token_batches(
    items: List[str],
    base_prompt_overhead: str,
    response_model,
    max_input_tokens: int = 3200,
) -> List[List[str]]:
    """
    GraphRAG + LlamaIndex TreeSummarize token-budgeted packer:
    - Measures full prompt + schema overhead via `token_budget.py`
    - Splits oversized communities into multiple sub-batches instead of overflowing context
    - Compacts any single oversized item safely via `chunk_code`
    """
    available = budget_manager.compute_available_code_budget(
        instruction_overhead=base_prompt_overhead,
        response_model=response_model,
        reserved_output_tokens=1536,
        tpm_ceiling=max_input_tokens + 2000,
    )
    batches: List[List[str]] = []
    cur_batch: List[str] = []
    cur_tokens = 0

    for item in items:
        item_toks = budget_manager.count_text_tokens(item)
        if item_toks > available:
            # Compact oversized single item safely instead of exceeding budget
            compacted = chunk_code(item, filename="module_item.txt", max_chunk_tokens=max(200, available // 2))[0].content
            item = compacted
            item_toks = budget_manager.count_text_tokens(item)

        if cur_batch and (cur_tokens + item_toks > available):
            batches.append(cur_batch)
            cur_batch = [item]
            cur_tokens = item_toks
        else:
            cur_batch.append(item)
            cur_tokens += item_toks

    if cur_batch:
        batches.append(cur_batch)

    return batches or [[]]


async def _summarize_single_community(
    comm: ModuleCommunity,
    levels: Dict[int, List[ModuleCommunity]],
    graph_bundle: RepoGraphBundle,
    cached_file_purposes: Dict[str, str],
    file_hashes: Dict[str, str],
    semaphore: asyncio.Semaphore,
    tenant_id: str = "default",
) -> str:
    """
    Bottom-up community summarizer:
    - Leaf level: packs PageRank-ordered file symbols, dependencies, and cached file purposes.
    - Parent level: substitutes already-generated child community summaries (`level + 1`)!
    - Checks SQLite persistent cache by cluster member hashes so unchanged modules cost $0.
    """
    # Compute composite content hash for this community's members & dependencies
    member_hash_map = {
        f: file_hashes.get(f, f)
        for f in comm.member_files
    }
    cluster_digest = cache_manager.calculate_hash(
        f"{comm.level}:{comm.label}:{sorted(member_hash_map.items())}"
    )
    persist_key = CacheKeyDimensions(
        tenant_id=tenant_id,
        artifact_type="module_community_summary",
        content_hash=cluster_digest,
        dependency_hashes=member_hash_map,
        prompt_version="hier_mod_v1",
        schema_version="v1",
    ).to_canonical_key()

    cached = cache_manager.get_artifact(persist_key)
    if isinstance(cached, dict) and cached.get("rendered"):
        comm.summary = cached["rendered"]
        return comm.summary

    # Build context items: child community summaries if available, else leaf file facts
    child_map = {c.community_id: c for c in levels.get(comm.level + 1, [])}
    child_objs = [child_map[cid] for cid in comm.child_community_ids if cid in child_map and child_map[cid].summary]

    context_items: List[str] = []
    if child_objs:
        for ch in sorted(child_objs, key=lambda c: c.importance, reverse=True):
            context_items.append(f"[Sub-Module: {ch.label}] {ch.summary}")
    else:
        for f in comm.member_files:
            syms = graph_bundle.exported_symbols.get(f, [])[:8]
            deps = graph_bundle.dependencies_by_file.get(f, [])[:6]
            purpose = cached_file_purposes.get(f, "")
            line = f"- {f} | Exports: {syms} | Deps: {deps}"
            if purpose and purpose != "Module indexed via AST structural map.":
                line += f" | Note: {purpose}"
            context_items.append(line)

    base_instruction = (
        f"You are a Software Architect summarizing module cluster '{comm.label}' "
        f"(Level {comm.level}, {len(comm.member_files)} files)."
    )
    batches = _pack_items_into_token_batches(
        items=context_items,
        base_prompt_overhead=base_instruction,
        response_model=CommunitySummaryOutput,
        max_input_tokens=2800,
    )

    async with semaphore:
        partial_summaries: List[str] = []
        for b_idx, batch in enumerate(batches, 1):
            batch_tag = f" (Part {b_idx}/{len(batches)})" if len(batches) > 1 else ""
            prompt = f"""
            {base_instruction}{batch_tag}
            Synthesize the architectural responsibility and key cross-module interactions of this cluster.
            Do NOT list every filename verbatim; focus on functional cohesion and data/control flow.

            Module Members:
            {chr(10).join(batch)}
            """
            out = await gateway.complete_async(
                messages=[{"role": "user", "content": prompt}],
                response_model=CommunitySummaryOutput,
                temperature=0.2,
                max_tokens=1024,
                prefer_non_reasoning=True,
                stage="module_reduce",
                agent_name=f"cluster_{comm.community_id}",
            )
            interactions = "; ".join(out.key_interactions[:3])
            rendered = f"{out.module_name}: {out.architectural_role}"
            if interactions:
                rendered += f" (Key flows: {interactions})"
            partial_summaries.append(rendered)

    # TreeSummarize: if split into multiple sub-batches, merge into one concise module summary
    if len(partial_summaries) == 1:
        final_rendered = partial_summaries[0]
    else:
        merge_prompt = f"""
        Merge these partial module summaries for '{comm.label}' into one cohesive 2-3 sentence architectural summary:
        {chr(10).join('- ' + p for p in partial_summaries)}
        """
        async with semaphore:
            merged = await gateway.complete_async(
                messages=[{"role": "user", "content": merge_prompt}],
                response_model=CommunitySummaryOutput,
                temperature=0.2,
                max_tokens=1024,
                prefer_non_reasoning=True,
                stage="module_reduce",
                agent_name=f"cluster_{comm.community_id}",
            )
        final_rendered = f"{merged.module_name}: {merged.architectural_role}"

    comm.summary = final_rendered
    cache_manager.put_artifact(persist_key, {"rendered": final_rendered})
    return final_rendered


async def reduce_hierarchy_to_overview(
    levels: Dict[int, List[ModuleCommunity]],
    graph_bundle: RepoGraphBundle,
    cached_file_purposes: Optional[Dict[str, str]] = None,
    file_hashes: Optional[Dict[str, str]] = None,
    max_concurrency: int = 3,
    tenant_id: str = "default",
) -> str:
    """
    Executes bottom-up hierarchical Map-Reduce (`max_level -> 0 -> Repository Overview`):
    1. Builds contexts dynamically inside each level loop so lower-level community summaries
       propagate cleanly into parent communities (fixing GraphRAG's precomputation caveat).
    2. Recursively reduces top-level module summaries via LlamaIndex-style TreeSummarize
       until a single repository architecture overview remains.
    """
    if not levels:
        return "Empty repository; no modules to synthesize."

    file_purposes = cached_file_purposes or {}
    f_hashes = file_hashes or {}
    semaphore = asyncio.Semaphore(max_concurrency)

    # Process bottom-up: finest (`max_level`) -> coarsest (`0`)
    for lvl in sorted(levels.keys(), reverse=True):
        lvl_comms = levels[lvl]
        print(f"[Hierarchical Reducer] 🌲 Synthesizing Level {lvl} ({len(lvl_comms)} module cluster(s))...")
        await asyncio.gather(
            *(
                _summarize_single_community(
                    comm=c,
                    levels=levels,
                    graph_bundle=graph_bundle,
                    cached_file_purposes=file_purposes,
                    file_hashes=f_hashes,
                    semaphore=semaphore,
                    tenant_id=tenant_id,
                )
                for c in lvl_comms
            )
        )

    # Final TreeSummarize over Level 0 root module summaries
    root_summaries = [
        f"- [{c.label} ({len(c.member_files)} files)] {c.summary}"
        for c in levels[0]
        if c.summary
    ]

    while len(root_summaries) > 1:
        batches = _pack_items_into_token_batches(
            items=root_summaries,
            base_prompt_overhead="Synthesize these module summaries into a cohesive repository architecture overview.",
            response_model=RepositorySynthesisOutput,
            max_input_tokens=3000,
        )
        if len(batches) == 1:
            break

        async def _merge_batch(batch: List[str]) -> str:
            async with semaphore:
                res = await gateway.complete_async(
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "Combine these subsystem summaries into one concise 3-sentence architectural synthesis:\n"
                                + "\n".join(batch)
                            ),
                        }
                    ],
                    response_model=RepositorySynthesisOutput,
                    temperature=0.2,
                    max_tokens=1024,
                    prefer_non_reasoning=True,
                    stage="repo_synthesis",
                    agent_name="tree_summarizer",
                )
                return res.system_overview

        root_summaries = await asyncio.gather(*(_merge_batch(b) for b in batches))

    final_prompt = f"""
    You are the Principal Software Architect. Based on these hierarchical module summaries,
    write a clear, cohesive 3-5 sentence Global System Architecture Overview explaining how the
    subsystems interact end-to-end.

    Module Summaries:
    {chr(10).join(root_summaries)}
    """
    final_out = await gateway.complete_async(
        messages=[{"role": "user", "content": final_prompt}],
        response_model=RepositorySynthesisOutput,
        temperature=0.2,
        max_tokens=1200,
        prefer_non_reasoning=True,
        stage="repo_synthesis",
        agent_name="tree_summarizer",
    )
    return final_out.system_overview