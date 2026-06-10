from __future__ import annotations

import itertools
import math
import random
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .utils import resolve_path, write_json


def node_order(G: nx.Graph) -> list[int]:
    return sorted(int(node) for node in G.nodes())


def positions_array(nodes: list[int], pos: dict[int, np.ndarray]) -> np.ndarray:
    return np.array([pos[node] for node in nodes], dtype=float)


def graph_distance_matrix(G: nx.Graph, nodes: list[int]) -> np.ndarray:
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    D = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(D, 0.0)
    for source in nodes:
        i = index[source]
        lengths = nx.single_source_shortest_path_length(G, source)
        for target, dist in lengths.items():
            j = index[int(target)]
            D[i, j] = dist
    return D


def save_distance_matrix(path: str | Path, D: np.ndarray) -> None:
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, D)


def load_distance_matrix(path: str | Path) -> np.ndarray:
    return np.load(resolve_path(path))


def pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X * X, axis=1, keepdims=True)
    D2 = sq + sq.T - 2 * (X @ X.T)
    np.maximum(D2, 0.0, out=D2)
    return np.sqrt(D2)


def normalized_stress(X: np.ndarray, graph_dist: np.ndarray) -> float:
    geom = pairwise_euclidean(X)
    mask = np.triu(np.isfinite(graph_dist) & (graph_dist > 0), k=1)
    d = graph_dist[mask].astype(np.float64)
    r = geom[mask].astype(np.float64)
    valid = r > 1e-12
    d = d[valid]
    r = r[valid]
    if d.size == 0:
        return math.nan
    w = 1.0 / np.square(d)
    scale = float(np.sum(w * r * d) / np.sum(w * r * r))
    numer = float(np.sum(w * np.square(scale * r - d)))
    denom = float(np.sum(w * np.square(d)))
    return numer / denom


def neighborhood_preservation(X: np.ndarray, graph_dist: np.ndarray, k: int = 10) -> float:
    geom = pairwise_euclidean(X)
    n = X.shape[0]
    graph_scores = graph_dist.copy()
    geom_scores = geom.copy()
    np.fill_diagonal(graph_scores, np.inf)
    np.fill_diagonal(geom_scores, np.inf)
    graph_knn = np.argpartition(graph_scores, kth=k - 1, axis=1)[:, :k]
    geom_knn = np.argpartition(geom_scores, kth=k - 1, axis=1)[:, :k]
    overlaps = []
    for i in range(n):
        overlaps.append(len(set(graph_knn[i]).intersection(geom_knn[i])) / k)
    return float(np.mean(overlaps))


def neighborhood_preservation_diagnostics(X: np.ndarray, graph_dist: np.ndarray, k: int = 10) -> dict[str, Any]:
    geom = pairwise_euclidean(X)
    graph_scores = graph_dist.copy()
    geom_scores = geom.copy()
    np.fill_diagonal(graph_scores, np.inf)
    np.fill_diagonal(geom_scores, np.inf)
    graph_knn = np.argpartition(graph_scores, kth=k - 1, axis=1)[:, :k]
    geom_knn = np.argpartition(geom_scores, kth=k - 1, axis=1)[:, :k]
    strict = []
    tolerant = []
    mean_graph_d = []
    frac_d1 = []
    frac_d2 = []
    frac_d3 = []
    kth_radii = []
    tie_counts = []
    for i in range(X.shape[0]):
        gset = set(graph_knn[i])
        q = geom_knn[i]
        strict.append(len(gset.intersection(q)) / k)
        kth_radius = float(np.partition(graph_scores[i], kth=k - 1)[k - 1])
        kth_radii.append(kth_radius)
        tie_counts.append(int(np.sum(graph_scores[i] <= kth_radius)))
        q_graph_dist = graph_dist[i, q]
        tolerant.append(float(np.mean(q_graph_dist <= kth_radius)))
        mean_graph_d.append(float(np.mean(q_graph_dist)))
        frac_d1.append(float(np.mean(q_graph_dist <= 1)))
        frac_d2.append(float(np.mean(q_graph_dist <= 2)))
        frac_d3.append(float(np.mean(q_graph_dist <= 3)))
    return {
        f"NP@{k}_strict": float(np.mean(strict)),
        f"NP@{k}_tolerant_ties": float(np.mean(tolerant)),
        "geom_knn_mean_graph_distance": float(np.mean(mean_graph_d)),
        "geom_knn_frac_graph_dist_le_1": float(np.mean(frac_d1)),
        "geom_knn_frac_graph_dist_le_2": float(np.mean(frac_d2)),
        "geom_knn_frac_graph_dist_le_3": float(np.mean(frac_d3)),
        "graph_knn_mean_kth_radius": float(np.mean(kth_radii)),
        "graph_knn_mean_tie_count_at_kth_radius": float(np.mean(tie_counts)),
        "graph_knn_median_tie_count_at_kth_radius": float(np.median(tie_counts)),
    }


def _orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def edge_crossings(
    G: nx.Graph,
    nodes: list[int],
    X: np.ndarray,
    *,
    seed: int = 42,
    sample_pairs: int = 250_000,
    exact_pair_limit: int = 1_000_000,
) -> dict[str, Any]:
    index = {node: i for i, node in enumerate(nodes)}
    edges = [(index[int(u)], index[int(v)]) for u, v in G.edges()]
    m = len(edges)
    deg = dict(G.degree())
    total_pairs = m * (m - 1) // 2
    adjacent_pairs = sum(d * (d - 1) // 2 for d in deg.values())
    nonadjacent_pairs = total_pairs - adjacent_pairs

    def count_pair(e1: tuple[int, int], e2: tuple[int, int]) -> int:
        if e1[0] in e2 or e1[1] in e2:
            return 0
        return int(_segments_cross(X[e1[0]], X[e1[1]], X[e2[0]], X[e2[1]]))

    if total_pairs <= exact_pair_limit:
        crossings = 0
        tested = 0
        for e1, e2 in itertools.combinations(edges, 2):
            if e1[0] in e2 or e1[1] in e2:
                continue
            tested += 1
            crossings += count_pair(e1, e2)
        return {
            "crossings": int(crossings),
            "mode": "exact",
            "tested_nonadjacent_pairs": int(tested),
            "total_nonadjacent_pairs": int(nonadjacent_pairs),
        }

    rng = random.Random(seed)
    crossings = 0
    tested = 0
    attempts = 0
    max_attempts = sample_pairs * 20
    while tested < sample_pairs and attempts < max_attempts:
        attempts += 1
        i = rng.randrange(m)
        j = rng.randrange(m - 1)
        if j >= i:
            j += 1
        e1, e2 = edges[i], edges[j]
        if e1[0] in e2 or e1[1] in e2:
            continue
        tested += 1
        crossings += count_pair(e1, e2)
    rate = crossings / tested if tested else math.nan
    estimate = rate * nonadjacent_pairs if tested else math.nan
    return {
        "crossings": float(estimate),
        "mode": "sampled",
        "sample_crossings": int(crossings),
        "tested_nonadjacent_pairs": int(tested),
        "total_nonadjacent_pairs": int(nonadjacent_pairs),
    }


def layout_metrics(
    G: nx.Graph,
    pos: dict[int, np.ndarray],
    graph_dist: np.ndarray,
    *,
    k: int = 10,
    seed: int = 42,
    crossing_sample_pairs: int = 250_000,
    crossing_exact_pair_limit: int = 1_000_000,
) -> dict[str, Any]:
    nodes = node_order(G)
    X = positions_array(nodes, pos)
    crossing = edge_crossings(
        G,
        nodes,
        X,
        seed=seed,
        sample_pairs=crossing_sample_pairs,
        exact_pair_limit=crossing_exact_pair_limit,
    )
    return {
        "stress": normalized_stress(X, graph_dist),
        f"NP@{k}": neighborhood_preservation(X, graph_dist, k=k),
        "crossings": crossing["crossings"],
        "crossing_mode": crossing["mode"],
        "crossing_tested_pairs": crossing["tested_nonadjacent_pairs"],
        "crossing_total_nonadjacent_pairs": crossing["total_nonadjacent_pairs"],
    }


def graph_summary(G: nx.Graph) -> dict[str, Any]:
    return {
        "nodes": int(G.number_of_nodes()),
        "edges": int(G.number_of_edges()),
        "connected": bool(nx.is_connected(G)),
        "density": float(nx.density(G)),
        "avg_degree": float(np.mean([d for _, d in G.degree()])),
    }


def propagation_path_readability(
    pos: dict[int, np.ndarray],
    cascades_path: str | Path,
    activations_path: str | Path,
    *,
    split: str = "holdout",
    min_size: int = 5,
    include_root: bool = True,
) -> dict[str, Any]:
    cascades = pd.read_csv(resolve_path(cascades_path))
    activations = pd.read_csv(resolve_path(activations_path))
    usable = cascades[(cascades["split"] == split) & (cascades["size"] >= min_size)]
    usable_ids = set(usable["cascade_id"])
    activations = activations[activations["cascade_id"].isin(usable_ids)]

    scores: list[float] = []
    skipped = 0
    for cascade_id, group in activations.groupby("cascade_id"):
        root = int(group["root"].iloc[0])
        if root not in pos:
            skipped += 1
            continue
        rows = []
        for row in group.itertuples(index=False):
            node = int(row.node_id)
            if node not in pos:
                continue
            if not include_root and node == root:
                continue
            rows.append((node, float(row.activation_time)))
        if len(rows) < min_size:
            skipped += 1
            continue
        root_xy = pos[root]
        distances = np.array([np.linalg.norm(pos[node] - root_xy) for node, _ in rows], dtype=float)
        times = np.array([ts for _, ts in rows], dtype=float)
        if np.unique(distances).size < 2 or np.unique(times).size < 2:
            skipped += 1
            continue
        score = spearmanr(distances, times).statistic
        if np.isfinite(score):
            scores.append(float(score))
        else:
            skipped += 1
    if not scores:
        return {"PPR": float("nan"), "PPR_std": float("nan"), "cascades": 0, "skipped": skipped}
    return {
        "PPR": float(np.mean(scores)),
        "PPR_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "cascades": int(len(scores)),
        "skipped": int(skipped),
    }
