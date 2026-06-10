from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.layout import load_edge_csv
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json


SEED = 42
K_MAX = 30
MC_RUNS = 50


def make_bidirected_edges(G: nx.Graph, node_to_idx: dict[int, int]) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for u, v in G.edges():
        edges.append((node_to_idx[int(u)], node_to_idx[int(v)]))
        edges.append((node_to_idx[int(v)], node_to_idx[int(u)]))
    return edges


def build_live_edge_scenarios(G: nx.Graph, nodes: list[int]) -> list[list[list[int]]]:
    rng = np.random.default_rng(SEED)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    directed_edges = make_bidirected_edges(G, node_to_idx)
    degrees = np.array([G.degree(node) for node in nodes], dtype=float)
    scenarios: list[list[list[int]]] = []
    for _run in range(MC_RUNS):
        adj = [[] for _ in nodes]
        draws = rng.random(len(directed_edges))
        for draw, (u_idx, v_idx) in zip(draws, directed_edges):
            p_uv = 1.0 / max(float(degrees[v_idx]), 1.0)
            if draw < p_uv:
                adj[u_idx].append(v_idx)
        scenarios.append(adj)
    return scenarios


def reach_mask(adj: list[list[int]], seed_idx: int) -> int:
    seen = 1 << seed_idx
    stack = [seed_idx]
    while stack:
        node = stack.pop()
        for nb in adj[node]:
            bit = 1 << nb
            if seen & bit:
                continue
            seen |= bit
            stack.append(nb)
    return seen


@dataclass
class LiveEdgeEngine:
    scenarios: list[list[list[int]]]

    def __post_init__(self) -> None:
        self.cache: dict[int, list[int]] = {}

    def reaches(self, seed_idx: int) -> list[int]:
        if seed_idx not in self.cache:
            self.cache[seed_idx] = [reach_mask(adj, seed_idx) for adj in self.scenarios]
        return self.cache[seed_idx]

    def marginal_gain(self, seed_idx: int, covered: list[int]) -> float:
        reaches = self.reaches(seed_idx)
        return float(sum((mask & ~covered[i]).bit_count() for i, mask in enumerate(reaches)) / len(self.scenarios))

    def add_seed(self, seed_idx: int, covered: list[int]) -> list[int]:
        reaches = self.reaches(seed_idx)
        return [covered[i] | reaches[i] for i in range(len(self.scenarios))]

    @staticmethod
    def spread(covered: list[int]) -> float:
        return float(sum(mask.bit_count() for mask in covered) / len(covered))


def celf(engine: LiveEdgeEngine, n: int, k_max: int) -> tuple[list[int], list[float], float]:
    started = time.time()
    covered = [0 for _ in engine.scenarios]
    heap: list[tuple[float, int, int]] = []
    for seed_idx in range(n):
        gain = engine.marginal_gain(seed_idx, covered)
        heapq.heappush(heap, (-gain, seed_idx, 0))

    selected: list[int] = []
    selected_set: set[int] = set()
    spreads: list[float] = []
    while len(selected) < k_max:
        neg_gain, seed_idx, last_updated = heapq.heappop(heap)
        if seed_idx in selected_set:
            continue
        if last_updated == len(selected):
            selected.append(seed_idx)
            selected_set.add(seed_idx)
            covered = engine.add_seed(seed_idx, covered)
            spread = engine.spread(covered)
            spreads.append(spread)
            print(f"[m6] CELF K={len(selected)} gain={-neg_gain:.2f} spread={spread:.2f}", flush=True)
        else:
            gain = engine.marginal_gain(seed_idx, covered)
            heapq.heappush(heap, (-gain, seed_idx, len(selected)))
    return selected, spreads, time.time() - started


def evaluate_order(engine: LiveEdgeEngine, order: list[int], k_max: int) -> list[float]:
    covered = [0 for _ in engine.scenarios]
    spreads = []
    for seed_idx in order[:k_max]:
        covered = engine.add_seed(seed_idx, covered)
        spreads.append(engine.spread(covered))
    return spreads


def draw_curves(curves: pd.DataFrame, out_path: str | Path) -> None:
    out = resolve_path(out_path)
    fig, ax = plt.subplots(figsize=(9.8, 6), facecolor="white")
    styles = {
        "CELF": {"color": "#2563eb", "marker": "o"},
        "Degree": {"color": "#f97316", "marker": "s"},
        "PageRank": {"color": "#16a34a", "marker": "^"},
    }
    for method, group in curves.groupby("method"):
        group = group.sort_values("K")
        ax.plot(
            group["K"],
            group["spread_mean"],
            label=method,
            color=styles[method]["color"],
            marker=styles[method]["marker"],
            markersize=4.5,
            linewidth=2.2,
        )
    ax.set_xlabel("Seed budget K")
    ax.set_ylabel("Expected influence sigma(S) / activated nodes")
    ax.grid(True, color="#e2e8f0", linewidth=0.7)
    ax.legend(frameon=True, framealpha=0.96, loc="lower right")
    ax.set_title("Influence maximization under IC live-edge simulations", fontsize=14, pad=11)
    fig.tight_layout()
    fig.savefig(out, dpi=240)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    ensure_dirs("results", "figures")
    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    nodes = sorted(int(node) for node in G.nodes())
    n = len(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    scenarios = build_live_edge_scenarios(G, nodes)
    engine = LiveEdgeEngine(scenarios)

    celf_selected_idx, celf_spreads, celf_time = celf(engine, n, K_MAX)
    degree_order = [node_to_idx[node] for node, _ in sorted(G.degree(), key=lambda item: (item[1], item[0]), reverse=True)]
    pagerank = nx.pagerank(G, alpha=0.85, tol=1e-8)
    pagerank_order = [node_to_idx[node] for node, _ in sorted(pagerank.items(), key=lambda item: item[1], reverse=True)]
    degree_spreads = evaluate_order(engine, degree_order, K_MAX)
    pagerank_spreads = evaluate_order(engine, pagerank_order, K_MAX)

    rows = []
    for method, spreads in [("CELF", celf_spreads), ("Degree", degree_spreads), ("PageRank", pagerank_spreads)]:
        for k, spread in enumerate(spreads, start=1):
            rows.append({"method": method, "K": k, "spread_mean": spread, "spread_fraction": spread / n})
    curves = pd.DataFrame(rows)
    curves.to_csv(resolve_path("results/m6_influence_curves.csv"), index=False)
    draw_curves(curves, "figures/m6_influence_maximization.png")

    seed_rows = []
    for method, order in [("CELF", celf_selected_idx), ("Degree", degree_order[:K_MAX]), ("PageRank", pagerank_order[:K_MAX])]:
        for rank, idx in enumerate(order, start=1):
            seed_rows.append({"method": method, "rank": rank, "node_id": nodes[idx], "degree": int(G.degree(nodes[idx])), "pagerank": float(pagerank[nodes[idx]])})
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(resolve_path("results/m6_seed_sets.csv"), index=False)

    final = curves[curves["K"] == K_MAX].set_index("method")["spread_mean"].to_dict()
    summary = {
        "module": "M6",
        "k_max": K_MAX,
        "mc_runs": MC_RUNS,
        "ic_probability": "p_uv = 1 / degree(v) on bidirected live edges",
        "celf_runtime_s": celf_time,
        "final_spread": final,
        "celf_gain_vs_degree_pct": 100 * (final["CELF"] / final["Degree"] - 1.0),
        "celf_gain_vs_pagerank_pct": 100 * (final["CELF"] / final["PageRank"] - 1.0),
        "figure": str(resolve_path("figures/m6_influence_maximization.png")),
        "curves": str(resolve_path("results/m6_influence_curves.csv")),
        "seeds": str(resolve_path("results/m6_seed_sets.csv")),
    }
    write_json("results/m6_summary.json", summary)

    top_celf = ", ".join(str(node) for node in seeds[seeds["method"] == "CELF"].head(5)["node_id"])
    report = f"""
## M6 Report

IC influence model: p_uv = 1 / k_v on bidirected live-edge Monte Carlo ({MC_RUNS} scenarios).
Budget range: K=1..{K_MAX}

Final sigma(S) at K={K_MAX}:
- CELF: {final['CELF']:.2f} nodes
- Degree: {final['Degree']:.2f} nodes
- PageRank: {final['PageRank']:.2f} nodes

CELF gain: {summary['celf_gain_vs_degree_pct']:.1f}% vs Degree, {summary['celf_gain_vs_pagerank_pct']:.1f}% vs PageRank
CELF top-5 seeds: {top_celf}
CELF runtime: {celf_time:.2f}s

Influence curve: `figures/m6_influence_maximization.png`
Curves: `results/m6_influence_curves.csv`
Seed sets: `results/m6_seed_sets.csv`
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
