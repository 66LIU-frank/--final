from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import networkx as nx
import numpy as np
import pandas as pd

from .utils import resolve_path


LayoutResult = tuple[dict[int, np.ndarray], float]


def load_edge_csv(path: str | Path) -> nx.Graph:
    path = resolve_path(path)
    df = pd.read_csv(path)
    G = nx.Graph()
    G.add_edges_from((int(row.source), int(row.target)) for row in df.itertuples(index=False))
    return G


def normalize_positions(pos: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    nodes = list(pos)
    X = np.array([pos[node] for node in nodes], dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.mean(np.sum(X**2, axis=1)))
    if scale > 0:
        X = X / scale
    return {node: X[i] for i, node in enumerate(nodes)}


def fr_layout(G: nx.Graph, seed: int, iterations: int = 250) -> LayoutResult:
    started = time.time()
    pos = nx.spring_layout(G, seed=seed, iterations=iterations, weight=None, dim=2)
    elapsed = time.time() - started
    return normalize_positions(pos), elapsed


def fa2_layout(G: nx.Graph, seed: int, iterations: int = 300) -> LayoutResult:
    started = time.time()
    pos = nx.forceatlas2_layout(
        G,
        seed=seed,
        max_iter=iterations,
        scaling_ratio=2.0,
        gravity=1.0,
        strong_gravity=False,
        linlog=False,
        weight=None,
        dim=2,
    )
    elapsed = time.time() - started
    return normalize_positions(pos), elapsed


LAYOUTS: dict[str, Callable[..., LayoutResult]] = {
    "FR": fr_layout,
    "FA2": fa2_layout,
}


def save_positions(path: str | Path, pos: dict[int, np.ndarray]) -> None:
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"node_id": node, "x": float(coord[0]), "y": float(coord[1])} for node, coord in pos.items()]
    pd.DataFrame(rows).sort_values("node_id").to_csv(out, index=False)
