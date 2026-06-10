from __future__ import annotations

import contextlib
import io
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .data_io import iter_edge_rows
from .utils import resolve_path


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.size: dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.size[x] = 1

    def find(self, x: int) -> int:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != x:
            parent = self.parent[x]
            self.parent[x] = root
            x = parent
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        del self.size[rb]

    def component_sizes(self) -> dict[int, int]:
        sizes: defaultdict[int, int] = defaultdict(int)
        for node in list(self.parent):
            sizes[self.find(node)] += 1
        return dict(sizes)


def _fit_powerlaw_alpha(degrees: np.ndarray, sample_limit: int, seed: int) -> dict[str, Any]:
    positive = degrees[degrees > 0]
    if positive.size < 50:
        return {"alpha": None, "xmin": None, "n_tail": int(positive.size), "sampled": False}
    rng = np.random.default_rng(seed)
    sampled = False
    data = positive
    if positive.size > sample_limit:
        data = rng.choice(positive, size=sample_limit, replace=False)
        sampled = True
    try:
        import powerlaw

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fit = powerlaw.Fit(data, discrete=True, estimate_discrete=False, verbose=False)
        return {
            "alpha": float(fit.power_law.alpha),
            "xmin": float(fit.power_law.xmin),
            "n_tail": int(np.sum(data >= fit.power_law.xmin)),
            "sampled": sampled,
        }
    except Exception as exc:
        return {
            "alpha": None,
            "xmin": None,
            "n_tail": int(data.size),
            "sampled": sampled,
            "error": str(exc),
        }


def _estimate_average_shortest_path(G: nx.Graph, sources: int, seed: int) -> float | None:
    if G.number_of_nodes() <= 1:
        return None
    rng = random.Random(seed)
    nodes = list(G.nodes())
    if len(nodes) > sources:
        nodes = rng.sample(nodes, sources)
    source_means: list[float] = []
    for source in nodes:
        lengths = nx.single_source_shortest_path_length(G, source)
        if len(lengths) > 1:
            source_means.append(sum(lengths.values()) / (len(lengths) - 1))
    if not source_means:
        return None
    return float(np.mean(source_means))


def _estimate_clustering(G: nx.Graph, trials: int, seed: int) -> float | None:
    if G.number_of_nodes() < 3:
        return None
    try:
        return float(nx.approximation.average_clustering(G, trials=trials, seed=seed))
    except Exception:
        sample_size = min(G.number_of_nodes(), trials)
        rng = random.Random(seed)
        nodes = rng.sample(list(G.nodes()), sample_size)
        return float(nx.average_clustering(G, nodes=nodes))


def _graph_estimates(
    graph: nx.Graph | None,
    reservoir_edges: list[tuple[int, int]],
    seed: int,
    path_sources: int,
    clustering_trials: int,
) -> dict[str, Any]:
    metric_graph = graph
    source = "full_graph"
    if metric_graph is None:
        metric_graph = nx.Graph()
        metric_graph.add_edges_from(reservoir_edges)
        source = f"edge_reservoir_sample_{len(reservoir_edges)}"

    if metric_graph.number_of_nodes() == 0:
        return {
            "metric_graph_source": source,
            "metric_graph_nodes": 0,
            "metric_graph_edges": 0,
            "avg_path_length_est": None,
            "avg_clustering_est": None,
        }

    gcc_nodes = max(nx.connected_components(metric_graph), key=len)
    gcc = metric_graph.subgraph(gcc_nodes).copy()
    return {
        "metric_graph_source": source,
        "metric_graph_nodes": int(metric_graph.number_of_nodes()),
        "metric_graph_edges": int(metric_graph.number_of_edges()),
        "metric_graph_gcc_nodes": int(gcc.number_of_nodes()),
        "metric_graph_gcc_edges": int(gcc.number_of_edges()),
        "avg_path_length_est": _estimate_average_shortest_path(gcc, path_sources, seed),
        "avg_clustering_est": _estimate_clustering(gcc, clustering_trials, seed),
    }


def profile_layer(
    layer: str,
    path: str | Path,
    *,
    seed: int = 42,
    graph_edge_limit: int = 2_000_000,
    edge_reservoir_limit: int = 250_000,
    path_sources: int = 32,
    clustering_trials: int = 1000,
    powerlaw_sample: int = 100_000,
) -> dict[str, Any]:
    started = time.time()
    path = resolve_path(path)
    rng = random.Random(seed)
    uf = UnionFind()
    degree: Counter[int] = Counter()
    edge_count = 0
    self_loops = 0
    graph: nx.Graph | None = None if layer == "social" else nx.Graph()
    reservoir_edges: list[tuple[int, int]] = []

    for u, v in iter_edge_rows(path):
        if u == v:
            self_loops += 1
            continue
        edge_count += 1
        degree[u] += 1
        degree[v] += 1
        uf.union(u, v)

        if graph is not None:
            graph.add_edge(u, v)
            if edge_count > graph_edge_limit:
                graph.clear()
                graph = None

        if edge_count % 5_000_000 == 0:
            print(f"  [{layer}] scanned {edge_count:,} edges", flush=True)

        if edge_reservoir_limit > 0:
            if len(reservoir_edges) < edge_reservoir_limit:
                reservoir_edges.append((u, v))
            else:
                j = rng.randrange(edge_count)
                if j < edge_reservoir_limit:
                    reservoir_edges[j] = (u, v)

    degrees = np.array(list(degree.values()), dtype=np.float64)
    node_count = int(degrees.size)
    mean_degree = float(degrees.mean()) if node_count else 0.0
    mean_degree_sq = float(np.mean(degrees**2)) if node_count else 0.0
    component_sizes = uf.component_sizes()
    gcc_root, gcc_nodes = max(component_sizes.items(), key=lambda item: item[1])
    gcc_edges = 0
    second_pass_edges = 0
    for u, v in iter_edge_rows(path):
        if u == v:
            continue
        second_pass_edges += 1
        if uf.find(u) == gcc_root and uf.find(v) == gcc_root:
            gcc_edges += 1
        if second_pass_edges % 5_000_000 == 0:
            print(f"  [{layer}] gcc pass {second_pass_edges:,} edges", flush=True)

    unique_degrees, degree_freq = np.unique(degrees.astype(int), return_counts=True)
    powerlaw_fit = _fit_powerlaw_alpha(degrees, powerlaw_sample, seed)
    graph_stats = _graph_estimates(graph, reservoir_edges, seed, path_sources, clustering_trials)

    elapsed = time.time() - started
    return {
        "layer": layer,
        "file": str(path),
        "file_size_mb": path.stat().st_size / 1024**2,
        "nodes": node_count,
        "edges": int(edge_count),
        "self_loops_skipped": int(self_loops),
        "mean_degree": mean_degree,
        "mean_degree_sq": mean_degree_sq,
        "degree_variance_factor": mean_degree_sq / (mean_degree**2) if mean_degree > 0 else None,
        "sis_lambda_c": mean_degree / mean_degree_sq if mean_degree_sq > 0 else None,
        "gcc_nodes": int(gcc_nodes),
        "gcc_edges": int(gcc_edges),
        "gcc_node_ratio": float(gcc_nodes / node_count) if node_count else 0.0,
        "gcc_edge_ratio": float(gcc_edges / edge_count) if edge_count else 0.0,
        "components": int(len(component_sizes)),
        "powerlaw": powerlaw_fit,
        "degree_distribution": {
            "degree": unique_degrees.astype(int).tolist(),
            "count": degree_freq.astype(int).tolist(),
        },
        "graph_estimates": graph_stats,
        "elapsed_s": elapsed,
    }


def plot_degree_distributions(profiles: dict[str, dict[str, Any]], out_path: str | Path) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9.5, 7.0))
    colors = {
        "social": "#1f77b4",
        "retweet": "#d62728",
        "reply": "#2ca02c",
        "mention": "#9467bd",
    }
    for layer, profile in profiles.items():
        dist = profile["degree_distribution"]
        degree = np.array(dist["degree"], dtype=float)
        count = np.array(dist["count"], dtype=float)
        mask = degree > 0
        degree = degree[mask]
        count = count[mask] / count[mask].sum()
        alpha = profile["powerlaw"].get("alpha")
        label = layer
        if alpha is not None and not math.isnan(alpha):
            label = f"{layer} (gamma={alpha:.2f})"
        plt.loglog(degree, count, marker=".", linestyle="none", alpha=0.75, label=label, color=colors.get(layer))
    plt.xlabel("Degree k")
    plt.ylabel("P(k)")
    plt.title("Higgs degree distributions (log-log)")
    plt.grid(True, which="both", ls=":", lw=0.5, alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close()


def profiles_to_table(profiles: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for layer, p in profiles.items():
        rows.append(
            {
                "layer": layer,
                "nodes": p["nodes"],
                "edges": p["edges"],
                "mean_degree": p["mean_degree"],
                "mean_degree_sq": p["mean_degree_sq"],
                "degree_variance_factor": p["degree_variance_factor"],
                "gamma": p["powerlaw"].get("alpha"),
                "xmin": p["powerlaw"].get("xmin"),
                "gcc_nodes": p["gcc_nodes"],
                "gcc_node_ratio": p["gcc_node_ratio"],
                "components": p["components"],
                "avg_path_length_est": p["graph_estimates"].get("avg_path_length_est"),
                "avg_clustering_est": p["graph_estimates"].get("avg_clustering_est"),
                "metric_graph_source": p["graph_estimates"].get("metric_graph_source"),
                "sis_lambda_c": p["sis_lambda_c"],
                "elapsed_s": p["elapsed_s"],
            }
        )
    return pd.DataFrame(rows)


def load_networkx_graph(path: str | Path) -> nx.Graph:
    G = nx.Graph()
    for u, v in iter_edge_rows(path):
        if u != v:
            G.add_edge(u, v)
    return G


def select_connected_degree_subgraph(G: nx.Graph, target_n: int, seed: int = 42) -> nx.Graph:
    if G.number_of_nodes() < target_n:
        raise ValueError(f"Graph has only {G.number_of_nodes()} nodes, need {target_n}")
    gcc_nodes = max(nx.connected_components(G), key=len)
    H = G.subgraph(gcc_nodes)
    if H.number_of_nodes() < target_n:
        raise ValueError(f"GCC has only {H.number_of_nodes()} nodes, need {target_n}")

    degree = dict(H.degree())
    start = max(H.nodes(), key=lambda node: degree[node])
    selected = {start}
    seen = {start}
    frontier: list[tuple[int, float, int]] = []
    rng = random.Random(seed)

    def push_neighbors(node: int) -> None:
        for nbr in H.neighbors(node):
            if nbr in seen:
                continue
            seen.add(nbr)
            frontier.append((-degree[nbr], rng.random(), nbr))

    push_neighbors(start)
    while len(selected) < target_n and frontier:
        frontier.sort(reverse=True)
        _, _, node = frontier.pop()
        if node in selected:
            continue
        selected.add(node)
        push_neighbors(node)

    if len(selected) < target_n:
        for node in sorted(H.nodes(), key=lambda item: degree[item], reverse=True):
            if node not in selected:
                selected.add(node)
                if len(selected) == target_n:
                    break

    return H.subgraph(selected).copy()


def save_subgraph_artifacts(G: nx.Graph, out_dir: str | Path, prefix: str = "m1_subgraph_2000") -> dict[str, Any]:
    out = resolve_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    edge_path = out / f"{prefix}_edges.csv"
    node_path = out / f"{prefix}_nodes.csv"
    graphml_path = out / f"{prefix}.graphml"

    nodes = sorted(G.nodes())
    pd.DataFrame({"node_id": nodes, "degree": [G.degree(n) for n in nodes]}).to_csv(node_path, index=False)
    pd.DataFrame(list(G.edges()), columns=["source", "target"]).to_csv(edge_path, index=False)
    nx.write_graphml(G, graphml_path)

    return {
        "nodes": int(G.number_of_nodes()),
        "edges": int(G.number_of_edges()),
        "density": float(nx.density(G)),
        "connected": bool(nx.is_connected(G)),
        "node_file": str(node_path),
        "edge_file": str(edge_path),
        "graphml_file": str(graphml_path),
    }
