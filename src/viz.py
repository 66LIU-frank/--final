from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

from .utils import resolve_path


def draw_layout(G: nx.Graph, pos: dict[int, np.ndarray], out_path: str | Path, title: str) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nodes = sorted(G.nodes())
    X = np.array([pos[node] for node in nodes], dtype=float)
    degree = np.array([G.degree(node) for node in nodes], dtype=float)
    sizes = 8 + 30 * np.sqrt(degree / max(degree.max(), 1.0))
    node_index = {node: i for i, node in enumerate(nodes)}
    segments = [(X[node_index[u]], X[node_index[v]]) for u, v in G.edges()]

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.add_collection(LineCollection(segments, colors="#9aa4b2", linewidths=0.25, alpha=0.18))
    sc = ax.scatter(
        X[:, 0],
        X[:, 1],
        c=np.log1p(degree),
        s=sizes,
        cmap="viridis",
        alpha=0.88,
        linewidths=0,
    )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
    cbar.set_label("log(1 + degree)")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
