from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import igraph as ig
import leidenalg
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from src.layout import load_edge_csv, load_positions
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json


SEED = 42


def normalize(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    lo = float(values.min())
    hi = float(values.max())
    if hi <= lo:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def run_leiden(G: nx.Graph, nodes: list[int]) -> tuple[dict[int, int], float]:
    idx = {node: i for i, node in enumerate(nodes)}
    edges = [(idx[u], idx[v]) for u, v in G.edges()]
    g = ig.Graph(n=len(nodes), edges=edges, directed=False)
    partition = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, seed=SEED)
    membership = [int(c) for c in partition.membership]
    q = float(g.modularity(membership))
    return {node: membership[i] for i, node in enumerate(nodes)}, q


def community_palette(communities: dict[int, int]) -> dict[int, tuple[float, float, float, float]]:
    counts = Counter(communities.values())
    ordered = [cid for cid, _ in counts.most_common()]
    cmap = plt.get_cmap("tab20")
    return {cid: cmap(i % 20) for i, cid in enumerate(ordered)}


def draw_community_main(
    G: nx.Graph,
    pos: dict[int, np.ndarray],
    node_df: pd.DataFrame,
    out_path: str | Path,
    q: float,
) -> None:
    out = resolve_path(out_path)
    nodes = node_df["node_id"].astype(int).tolist()
    coords = np.array([pos[node] for node in nodes], dtype=float)
    node_index = {node: i for i, node in enumerate(nodes)}
    segments = [(coords[node_index[u]], coords[node_index[v]]) for u, v in G.edges()]

    palette = community_palette(dict(zip(node_df["node_id"], node_df["community"])))
    colors = [palette[int(cid)] for cid in node_df["community"]]
    centrality = node_df["centrality"].to_numpy(dtype=float)
    sizes = 10 + 150 * np.power(normalize(centrality), 0.65)
    top_labels = node_df.nlargest(10, "centrality").copy()

    fig, ax = plt.subplots(figsize=(12.5, 10.5), facecolor="white")
    ax.add_collection(LineCollection(segments, colors="#64748b", linewidths=0.22, alpha=0.12, zorder=1))
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=sizes + 35,
        c="#ffffff",
        alpha=0.92,
        linewidths=0,
        zorder=2,
    )
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=sizes,
        c=colors,
        alpha=0.92,
        edgecolors="#172033",
        linewidths=0.18,
        zorder=3,
    )

    for rank, row in enumerate(top_labels.itertuples(index=False), start=1):
        xy = np.array([pos[int(row.node_id)][0], pos[int(row.node_id)][1]], dtype=float)
        ax.scatter(
            [xy[0]],
            [xy[1]],
            s=190,
            c="#f8fafc",
            edgecolors="#0f172a",
            linewidths=0.75,
            zorder=5,
        )
        ax.text(
            xy[0],
            xy[1],
            str(rank),
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#0f172a",
            zorder=6,
        )

    key_lines = [
        f"{rank}. {int(row.node_id)}  C{int(row.community)}  k={int(row.degree)}"
        for rank, row in enumerate(top_labels.itertuples(index=False), start=1)
    ]
    ax.text(
        0.014,
        0.02,
        "Key nodes\n" + "\n".join(key_lines),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color="#0f172a",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.42", "fc": "white", "ec": "#cbd5e1", "lw": 0.7, "alpha": 0.94},
        zorder=7,
    )

    counts = Counter(node_df["community"].astype(int))
    handles = []
    for cid, count in counts.most_common():
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markerfacecolor=palette[cid],
                markeredgecolor="#172033",
                markeredgewidth=0.3,
                markersize=7,
                label=f"C{cid} ({count})",
            )
        )
    community_legend = ax.legend(
        handles=handles,
        title="Communities",
        loc="upper right",
        frameon=True,
        framealpha=0.96,
        borderpad=0.7,
        labelspacing=0.45,
        fontsize=8,
        title_fontsize=9,
    )
    ax.add_artist(community_legend)

    size_handles = [plt.scatter([], [], s=s, c="#94a3b8", edgecolors="#172033", linewidths=0.2) for s in np.quantile(sizes, [0.25, 0.6, 0.9])]
    ax.legend(
        size_handles,
        ["low", "medium", "high"],
        title="centrality size",
        loc="lower right",
        frameon=True,
        framealpha=0.96,
        fontsize=8,
        title_fontsize=9,
    )

    ax.set_title(f"Propagation-aware layout with Leiden communities (Q={q:.3f})", fontsize=16, pad=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    ensure_dirs("results", "figures")
    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    nodes = sorted(int(node) for node in G.nodes())
    pos = load_positions("results/m3_positions_propaware_seed42.csv")
    communities, modularity_q = run_leiden(G, nodes)
    degree = dict(G.degree())
    pagerank = nx.pagerank(G, alpha=0.85, tol=1e-8)
    deg_arr = np.array([degree[node] for node in nodes], dtype=float)
    pr_arr = np.array([pagerank[node] for node in nodes], dtype=float)
    centrality = 0.6 * normalize(deg_arr) + 0.4 * normalize(pr_arr)
    node_df = pd.DataFrame(
        {
            "node_id": nodes,
            "community": [communities[node] for node in nodes],
            "degree": deg_arr.astype(int),
            "pagerank": pr_arr,
            "centrality": centrality,
        }
    )
    node_df.to_csv(resolve_path("results/m4_nodes.csv"), index=False)

    counts = Counter(node_df["community"].astype(int))
    summary = {
        "module": "M4",
        "layout_source": "results/m3_positions_propaware_seed42.csv",
        "communities": int(len(counts)),
        "modularity_Q": modularity_q,
        "largest_community_size": int(max(counts.values())),
        "top_nodes": node_df.nlargest(12, "centrality")[["node_id", "community", "degree", "pagerank", "centrality"]].to_dict(orient="records"),
        "figure": str(resolve_path("figures/m4_community_main.png")),
        "nodes": str(resolve_path("results/m4_nodes.csv")),
    }
    write_json("results/m4_summary.json", summary)
    draw_community_main(G, pos, node_df, "figures/m4_community_main.png", modularity_q)

    top = node_df.nlargest(5, "centrality")
    top_line = ", ".join(f"{int(row.node_id)}(C{int(row.community)}, k={int(row.degree)})" for row in top.itertuples(index=False))
    report = f"""
## M4 Report

Display layout: PropAware M3 FA2-initialized fine-tuning (`results/m3_positions_propaware_seed42.csv`).

Leiden communities: {len(counts)}
Modularity Q: {modularity_q:.4f}
Largest community: {max(counts.values()):,} / {G.number_of_nodes():,} nodes
Top central nodes: {top_line}

Main figure: `figures/m4_community_main.png`
Node table: `results/m4_nodes.csv`
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
