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


def load_positions(path: str | Path) -> dict[int, np.ndarray]:
    df = pd.read_csv(resolve_path(path))
    return {int(row.node_id): np.array([float(row.x), float(row.y)], dtype=float) for row in df.itertuples(index=False)}


def random_positions(G: nx.Graph, seed: int) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    nodes = sorted(int(node) for node in G.nodes())
    X = rng.normal(size=(len(nodes), 2)).astype(float)
    return normalize_positions({node: X[i] for i, node in enumerate(nodes)})


def pair_sgd_layout(
    G: nx.Graph,
    pair_df: pd.DataFrame,
    *,
    seed: int,
    init_pos: dict[int, np.ndarray] | None = None,
    epochs: int = 1000,
    learning_rate: float = 0.03,
    batch_size: int = 4096,
) -> tuple[dict[int, np.ndarray], list[float], float]:
    import torch

    started = time.time()
    torch.manual_seed(seed)
    nodes = sorted(int(node) for node in G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)

    if init_pos is None:
        init_pos = random_positions(G, seed)
    init = np.array([init_pos[node] for node in nodes], dtype=np.float32)
    init = init - init.mean(axis=0, keepdims=True)
    rms = np.sqrt(np.mean(np.sum(init * init, axis=1)))
    if rms > 0:
        init = init / rms

    pairs = pair_df[pair_df["source"].isin(node_to_idx) & pair_df["target"].isin(node_to_idx)].copy()
    if pairs.empty:
        raise ValueError("No SGD pairs overlap the graph nodes")
    src = pairs["source"].astype(int).map(node_to_idx).to_numpy(dtype=np.int64)
    tgt = pairs["target"].astype(int).map(node_to_idx).to_numpy(dtype=np.int64)
    ell = pairs["ell"].to_numpy(dtype=np.float32)
    weights = pairs["weight"].to_numpy(dtype=np.float32)
    weights = weights / max(float(weights.mean()), 1e-12)

    device = torch.device("cpu")
    X = torch.nn.Parameter(torch.tensor(init, dtype=torch.float32, device=device))
    src_t = torch.tensor(src, dtype=torch.long, device=device)
    tgt_t = torch.tensor(tgt, dtype=torch.long, device=device)
    ell_t = torch.tensor(ell, dtype=torch.float32, device=device)
    w_t = torch.tensor(weights, dtype=torch.float32, device=device)
    opt = torch.optim.Adam([X], lr=learning_rate)
    m = len(src)

    def full_loss() -> float:
        with torch.no_grad():
            diff = X[src_t] - X[tgt_t]
            dist = torch.sqrt(torch.sum(diff * diff, dim=1) + 1e-9)
            loss = torch.mean(w_t * (dist - ell_t) ** 2)
            return float(loss.detach().cpu())

    losses = [full_loss()]
    for epoch in range(epochs):
        generator = torch.Generator(device=device)
        generator.manual_seed(seed * 1_000_003 + epoch)
        perm = torch.randperm(m, generator=generator, device=device)
        for start in range(0, m, batch_size):
            idx = perm[start : start + batch_size]
            diff = X[src_t[idx]] - X[tgt_t[idx]]
            dist = torch.sqrt(torch.sum(diff * diff, dim=1) + 1e-9)
            loss = torch.mean(w_t[idx] * (dist - ell_t[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([X], max_norm=5.0)
            opt.step()
            with torch.no_grad():
                X -= X.mean(dim=0, keepdim=True)
        losses.append(full_loss())

    coords = X.detach().cpu().numpy()
    pos = {node: coords[i] for i, node in enumerate(nodes)}
    return normalize_positions(pos), losses, time.time() - started


def propagation_aware_sgd_layout(
    G: nx.Graph,
    pi_path: str | Path,
    *,
    seed: int,
    init_pos: dict[int, np.ndarray] | None = None,
    epochs: int = 800,
    learning_rate: float = 0.05,
    batch_size: int = 4096,
    epsilon: float = 1e-3,
    ell_clip_quantile: float = 0.95,
) -> tuple[dict[int, np.ndarray], list[float], float]:
    import torch

    started = time.time()
    torch.manual_seed(seed)
    nodes = sorted(int(node) for node in G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)

    if init_pos is None:
        rng = np.random.default_rng(seed)
        init = rng.normal(size=(n, 2)).astype(np.float32)
    else:
        init = np.array([init_pos[node] for node in nodes], dtype=np.float32)
    init = init - init.mean(axis=0, keepdims=True)
    rms = np.sqrt(np.mean(np.sum(init * init, axis=1)))
    if rms > 0:
        init = init / rms

    pi_df = pd.read_csv(resolve_path(pi_path))
    pi_df = pi_df[pi_df["source"].isin(node_to_idx) & pi_df["target"].isin(node_to_idx)].copy()
    if pi_df.empty:
        raise ValueError("No pi_ij pairs overlap the graph nodes")
    src = pi_df["source"].astype(int).map(node_to_idx).to_numpy(dtype=np.int64)
    tgt = pi_df["target"].astype(int).map(node_to_idx).to_numpy(dtype=np.int64)
    pi = pi_df["pi"].to_numpy(dtype=np.float32)

    ell_raw = 1.0 / (pi + float(epsilon))
    clip_value = np.quantile(ell_raw, ell_clip_quantile)
    ell_raw = np.minimum(ell_raw, clip_value)
    median = np.median(ell_raw)
    ell = (ell_raw / median).astype(np.float32)
    weights = pi.astype(np.float32)
    weights = weights / max(float(weights.mean()), 1e-12)

    device = torch.device("cpu")
    X = torch.nn.Parameter(torch.tensor(init, dtype=torch.float32, device=device))
    src_t = torch.tensor(src, dtype=torch.long, device=device)
    tgt_t = torch.tensor(tgt, dtype=torch.long, device=device)
    ell_t = torch.tensor(ell, dtype=torch.float32, device=device)
    w_t = torch.tensor(weights, dtype=torch.float32, device=device)
    opt = torch.optim.Adam([X], lr=learning_rate)
    m = len(src)

    def full_loss() -> float:
        with torch.no_grad():
            diff = X[src_t] - X[tgt_t]
            dist = torch.sqrt(torch.sum(diff * diff, dim=1) + 1e-9)
            loss = torch.mean(w_t * (dist - ell_t) ** 2)
            return float(loss.detach().cpu())

    losses: list[float] = [full_loss()]
    for epoch in range(epochs):
        generator = torch.Generator(device=device)
        generator.manual_seed(seed * 1_000_003 + epoch)
        perm = torch.randperm(m, generator=generator, device=device)
        epoch_loss = 0.0
        seen = 0
        for start in range(0, m, batch_size):
            idx = perm[start : start + batch_size]
            diff = X[src_t[idx]] - X[tgt_t[idx]]
            dist = torch.sqrt(torch.sum(diff * diff, dim=1) + 1e-9)
            loss = torch.mean(w_t[idx] * (dist - ell_t[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([X], max_norm=5.0)
            opt.step()
            with torch.no_grad():
                X -= X.mean(dim=0, keepdim=True)
            batch_n = int(idx.numel())
            epoch_loss += float(loss.detach().cpu()) * batch_n
            seen += batch_n
        losses.append(full_loss())

    coords = X.detach().cpu().numpy()
    pos = {node: coords[i] for i, node in enumerate(nodes)}
    return normalize_positions(pos), losses, time.time() - started
