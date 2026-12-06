# dependency_graph.py
import os
from dataclasses import dataclass, field
from typing import Dict, List

import networkx as nx


@dataclass
class RepoGraphBundle:
    directed_graph: nx.DiGraph
    undirected_graph: nx.Graph
    pagerank_scores: Dict[str, float]
    dependencies_by_file: Dict[str, List[str]] = field(default_factory=dict)
    exported_symbols: Dict[str, List[str]] = field(default_factory=dict)


def build_dependency_graphs(
    codebase: Dict[str, str],
    dependencies_by_file: Dict[str, List[str]],
    exported_symbols: Dict[str, List[str]],
    dir_affinity_weight: float = 0.25,
) -> RepoGraphBundle:
    """
    Constructs:
    1. A directed `nx.DiGraph` capturing exact import/reference edges (weight = 1.0 per dependency link).
    2. A weighted undirected `nx.Graph` combining dependency weights + mild directory-affinity edges
       so Louvain/modularity clustering respects both code coupling and folder layout.
    3. Weighted PageRank centrality scores for ranking files inside token budgets.
    """
    dg = nx.DiGraph()
    ug = nx.Graph()

    all_files = sorted(codebase.keys())
    for f in all_files:
        dg.add_node(f)
        ug.add_node(f)

    # 1. Add real AST import/symbol dependency edges
    for src, deps in dependencies_by_file.items():
        if src not in dg:
            continue
        for dst in deps:
            if dst in dg and dst != src:
                if dg.has_edge(src, dst):
                    dg[src][dst]["weight"] += 1.0
                else:
                    dg.add_edge(src, dst, weight=1.0)

                if ug.has_edge(src, dst):
                    ug[src][dst]["weight"] += 1.0
                else:
                    ug.add_edge(src, dst, weight=1.0)

    # 2. Add normalized directory-affinity edges (small weight so real imports always dominate)
    by_dir: Dict[str, List[str]] = {}
    for f in all_files:
        parent = os.path.dirname(f) or "."
        by_dir.setdefault(parent, []).append(f)

    for parent, members in by_dir.items():
        if len(members) < 2 or len(members) > 40:
            continue
        scaled_weight = dir_affinity_weight / max(1.0, (len(members) - 1) ** 0.5)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                u, v = members[i], members[j]
                if ug.has_edge(u, v):
                    ug[u][v]["weight"] += scaled_weight
                else:
                    ug.add_edge(u, v, weight=scaled_weight)

    # 3. Compute PageRank importance scores
    if len(dg) > 0:
        try:
            pr = nx.pagerank(dg, alpha=0.85, weight="weight")
        except Exception:
            pr = {f: 1.0 / len(dg) for f in all_files}
    else:
        pr = {}

    return RepoGraphBundle(
        directed_graph=dg,
        undirected_graph=ug,
        pagerank_scores=pr,
        dependencies_by_file=dependencies_by_file,
        exported_symbols=exported_symbols,
    )