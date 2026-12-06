# module_clusterer.py
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities, louvain_partitions

from dependency_graph import RepoGraphBundle


@dataclass
class ModuleCommunity:
    community_id: str
    level: int                     # max_level = finest leaf clusters -> 0 = coarsest top-level modules
    label: str
    member_files: List[str] = field(default_factory=list)
    child_community_ids: List[str] = field(default_factory=list)
    parent_community_id: Optional[str] = None
    importance: float = 0.0
    summary: str = ""


def _infer_cluster_label(files: List[str]) -> str:
    """Derives a clean human-readable module label from dominant directory/file names ($0 tokens)."""
    if not files:
        return "Core Module"
    if len(files) == 1:
        return os.path.splitext(os.path.basename(files[0]))[0]

    dir_counts: Counter[str] = Counter()
    for f in files:
        parts = [p for p in os.path.dirname(f).replace("\\", "/").split("/") if p and p not in {"src", "app"}]
        if parts:
            dir_counts["/".join(parts[-2:])] += 1
        else:
            dir_counts["root"] += 1

    top_dir, _ = dir_counts.most_common(1)[0]
    return top_dir.replace("_", " ").replace("-", " ").title()


def cluster_repository_modules(
    graph_bundle: RepoGraphBundle,
    max_leaf_files: int = 12,
    seed: int = 42,
) -> Dict[int, List[ModuleCommunity]]:
    """
    Clusters files into a multi-level hierarchy (`max_level` finest -> `0` coarsest):
    - Uses deterministic `louvain_partitions(..., seed=42)` with greedy-modularity fallback.
    - Maps fine-to-coarse partitions to `level = max_level .. 0` and links parent/child communities
      by set inclusion so `hierarchical_reducer.py` can summarize bottom-up.
    """
    ug = graph_bundle.undirected_graph
    pr = graph_bundle.pagerank_scores

    if ug.number_of_nodes() == 0:
        return {}

    # 1. Extract fine-to-coarse partitions via Louvain (with greedy modularity fallback)
    raw_partitions: List[List[Set[str]]] = []
    try:
        for part in louvain_partitions(ug, weight="weight", resolution=1.1, seed=seed):
            raw_partitions.append([set(c) for c in part if c])
    except Exception:
        pass

    if not raw_partitions:
        try:
            comms = list(greedy_modularity_communities(ug, weight="weight"))
            raw_partitions = [[set(c) for c in comms if c]]
        except Exception:
            raw_partitions = [[{n} for n in ug.nodes()]]

    # Ensure finest partition splits any oversized cluster > max_leaf_files
    finest: List[Set[str]] = []
    for group in raw_partitions[0]:
        sorted_members = sorted(group, key=lambda f: pr.get(f, 0.0), reverse=True)
        for i in range(0, len(sorted_members), max_leaf_files):
            finest.append(set(sorted_members[i : i + max_leaf_files]))
    raw_partitions[0] = finest

    # Deduplicate identical consecutive partition levels
    deduped: List[List[Set[str]]] = []
    for part in raw_partitions:
        sig = tuple(sorted(tuple(sorted(c)) for c in part))
        if not deduped or sig != tuple(sorted(tuple(sorted(c)) for c in deduped[-1])):
            deduped.append(part)

    # Reverse so level 0 is coarsest and `max_level` is finest (GraphRAG convention)
    coarse_to_fine = list(reversed(deduped))
    max_level = len(coarse_to_fine) - 1

    levels: Dict[int, List[ModuleCommunity]] = {}
    for lvl, groups in enumerate(coarse_to_fine):
        # Deterministic ordering by total PageRank importance descending
        ordered_groups = sorted(
            groups,
            key=lambda g: (-sum(pr.get(f, 0.0) for f in g), sorted(g)[0]),
        )
        lvl_comms: List[ModuleCommunity] = []
        for idx, members in enumerate(ordered_groups):
            sorted_files = sorted(members, key=lambda f: pr.get(f, 0.0), reverse=True)
            imp = sum(pr.get(f, 0.0) for f in sorted_files)
            cid = f"L{lvl}_M{idx}"
            lvl_comms.append(
                ModuleCommunity(
                    community_id=cid,
                    level=lvl,
                    label=_infer_cluster_label(sorted_files),
                    member_files=sorted_files,
                    importance=imp,
                )
            )
        levels[lvl] = lvl_comms

    # Link child communities (`lvl + 1`) to enclosing parent communities (`lvl`) by set overlap
    for lvl in range(max_level):
        parents = levels[lvl]
        children = levels[lvl + 1]
        for child in children:
            c_set = set(child.member_files)
            best_parent = max(
                parents,
                key=lambda p: len(c_set & set(p.member_files)),
            )
            child.parent_community_id = best_parent.community_id
            best_parent.child_community_ids.append(child.community_id)

    return levels