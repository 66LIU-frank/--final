from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from src.layout import load_edge_csv, load_positions
from src.utils import ensure_dirs, resolve_path, set_seed, write_json


SEED = 42
RUNS = 80
STEPS = 25
SNAPSHOT_RUNS = 80
K = 5

BLUE = "#2563eb"
GREEN = "#16a34a"
ORANGE = "#f97316"
RED = "#dc2626"
PURPLE = "#7c3aed"
SLATE = "#334155"
GRID = "#e2e8f0"
M8_REPORT_MARKER = "## M8 Visual Enhancement Report"


def replace_m8_report(text: str, path: str | Path = "REPORT.md") -> None:
    report_path = resolve_path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    new_section = text.strip() + "\n"
    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8").rstrip()
        prefix = existing.split(M8_REPORT_MARKER, 1)[0].rstrip()
        if prefix:
            report_path.write_text(prefix + "\n\n" + new_section + "\n", encoding="utf-8")
            return
    report_path.write_text(new_section + "\n", encoding="utf-8")


def make_bidirected(G: nx.Graph) -> nx.DiGraph:
    DG = nx.DiGraph()
    DG.add_nodes_from(G.nodes())
    for u, v in G.edges():
        DG.add_edge(u, v)
        DG.add_edge(v, u)
    return DG


def ic_trial(DG: nx.DiGraph, degrees: dict[int, int], seed_nodes: list[int], *, seed: int, steps: int) -> tuple[list[float], dict[int, int]]:
    rng = random.Random(seed)
    activation_time = {int(node): 0 for node in seed_nodes}
    active = set(int(node) for node in seed_nodes)
    frontier = set(active)
    rho = [len(active) / DG.number_of_nodes()]

    for step in range(1, steps + 1):
        next_frontier: set[int] = set()
        for u in frontier:
            for v in DG.successors(u):
                v = int(v)
                if v in active:
                    continue
                p_uv = 1.0 / max(float(degrees[v]), 1.0)
                if rng.random() < p_uv:
                    active.add(v)
                    next_frontier.add(v)
                    activation_time[v] = step
        frontier = next_frontier
        rho.append(len(active) / DG.number_of_nodes())
        if not frontier:
            rho.extend([rho[-1]] * (steps - step))
            break
    return rho[: steps + 1], activation_time


def aggregate_ic(DG: nx.DiGraph, degrees: dict[int, int], seed_nodes: list[int], *, runs: int, steps: int, seed_offset: int) -> pd.DataFrame:
    rows = []
    for run in range(runs):
        rho, _activation_time = ic_trial(DG, degrees, seed_nodes, seed=SEED + seed_offset + run, steps=steps)
        rows.extend({"run": run, "step": step, "rho": value} for step, value in enumerate(rho))
    return pd.DataFrame(rows)


def mean_activation_times(DG: nx.DiGraph, degrees: dict[int, int], seed_nodes: list[int], nodes: list[int]) -> pd.DataFrame:
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    activated = np.zeros(len(nodes), dtype=float)
    time_sum = np.zeros(len(nodes), dtype=float)
    for run in range(SNAPSHOT_RUNS):
        _rho, activation_time = ic_trial(DG, degrees, seed_nodes, seed=SEED + 20_000 + run, steps=STEPS)
        for node, step in activation_time.items():
            idx = node_to_idx[node]
            activated[idx] += 1.0
            time_sum[idx] += float(step)
    prob = activated / SNAPSHOT_RUNS
    mean_time = np.full(len(nodes), np.nan, dtype=float)
    mask = activated > 0
    mean_time[mask] = time_sum[mask] / activated[mask]
    return pd.DataFrame({"node_id": nodes, "activation_prob": prob, "mean_activation_time": mean_time})


def plot_snapshot_panel(
    ax: plt.Axes,
    G: nx.Graph,
    pos: dict[int, np.ndarray],
    node_df: pd.DataFrame,
    seed_nodes: list[int],
    cutoff: float,
    title: str,
) -> None:
    nodes = node_df["node_id"].astype(int).tolist()
    coords = np.array([pos[node] for node in nodes], dtype=float)
    idx = {node: i for i, node in enumerate(nodes)}
    segments = [(coords[idx[u]], coords[idx[v]]) for u, v in G.edges()]
    degree = np.array([G.degree(node) for node in nodes], dtype=float)
    sizes = 7 + 42 * np.sqrt(degree / max(float(degree.max()), 1.0))
    mean_time = node_df["mean_activation_time"].to_numpy(dtype=float)
    prob = node_df["activation_prob"].to_numpy(dtype=float)
    visible = np.isfinite(mean_time) & (mean_time <= cutoff)
    colors = np.full((len(nodes), 4), matplotlib.colors.to_rgba("#cbd5e1", alpha=0.33))
    cmap = LinearSegmentedColormap.from_list("m8_fire", ["#fde68a", ORANGE, RED, PURPLE])
    if visible.any():
        normed = np.clip(mean_time[visible] / max(float(cutoff), 1.0), 0, 1)
        colors[visible] = cmap(normed)
        colors[visible, 3] = 0.38 + 0.57 * prob[visible]

    ax.add_collection(LineCollection(segments, colors="#94a3b8", linewidths=0.16, alpha=0.09, zorder=1))
    ax.scatter(coords[:, 0], coords[:, 1], s=sizes, c=colors, edgecolors="none", zorder=2)
    seed_xy = np.array([pos[node] for node in seed_nodes], dtype=float)
    ax.scatter(seed_xy[:, 0], seed_xy[:, 1], marker="*", s=150, c=GREEN, edgecolors="#052e16", linewidths=0.6, zorder=4)
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_snapshots(G: nx.Graph, pos: dict[int, np.ndarray], node_df: pd.DataFrame, seed_nodes: list[int], out_path: str | Path) -> None:
    out = resolve_path(out_path)
    finite_times = node_df["mean_activation_time"].dropna()
    cutoffs = [
        float(np.quantile(finite_times, 0.33)),
        float(np.quantile(finite_times, 0.66)),
        float(np.nanmax(finite_times)),
    ]
    titles = [
        f"Early spread (t <= {cutoffs[0]:.1f})",
        f"Mid spread (t <= {cutoffs[1]:.1f})",
        f"Late spread (t <= {cutoffs[2]:.1f})",
    ]
    fig = plt.figure(figsize=(17.4, 6.4), facecolor="white")
    grid = fig.add_gridspec(2, 4, height_ratios=[0.11, 0.89], width_ratios=[1, 1, 1, 0.045], hspace=0.02, wspace=0.06)
    title_ax = fig.add_subplot(grid[0, :3])
    title_ax.axis("off")
    title_ax.text(0.5, 0.55, "IC diffusion snapshots on the propagation-aware layout", ha="center", va="center", fontsize=16)
    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    cax = fig.add_subplot(grid[1, 3])
    for ax, cutoff, title in zip(axes, cutoffs, titles):
        plot_snapshot_panel(ax, G, pos, node_df, seed_nodes, cutoff, title)
    cmap = LinearSegmentedColormap.from_list("m8_fire", ["#fde68a", ORANGE, RED, PURPLE])
    norm = Normalize(vmin=0, vmax=cutoffs[-1])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Mean activation time")
    handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=GREEN, markeredgecolor="#052e16", markersize=11, label="seed nodes"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#cbd5e1", markeredgewidth=0, alpha=0.55, markersize=7, label="not yet active"),
    ]
    axes[-1].legend(handles=handles, loc="lower right", frameon=True, framealpha=0.96, fontsize=8.5)
    fig.text(0.02, 0.035, "Color: earlier to later activation; gray: rarely/unactivated by this time", fontsize=9.5, color=SLATE)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_seed_comparison(curves: pd.DataFrame, out_path: str | Path) -> pd.DataFrame:
    out = resolve_path(out_path)
    agg = curves.groupby(["method", "step"])["rho"].agg(["mean", "std"]).reset_index()
    styles = {
        "CELF Top-5": {"color": BLUE, "marker": "o"},
        "Degree Top-5": {"color": ORANGE, "marker": "s"},
        "Random 5": {"color": SLATE, "marker": "^"},
    }
    fig, ax = plt.subplots(figsize=(9.8, 5.8), facecolor="white")
    for method, group in agg.groupby("method"):
        group = group.sort_values("step")
        x = group["step"].to_numpy(dtype=float)
        y = group["mean"].to_numpy(dtype=float)
        sd = group["std"].fillna(0).to_numpy(dtype=float)
        style = styles[method]
        ax.plot(x, y, color=style["color"], lw=2.5, marker=style["marker"], markersize=4, markevery=4, label=method)
        ax.fill_between(x, np.maximum(0, y - sd), np.minimum(1, y + sd), color=style["color"], alpha=0.12, linewidth=0)
    ax.set_xlabel("IC step")
    ax.set_ylabel("Active fraction rho(t)")
    ax.set_ylim(0, 0.36)
    ax.grid(True, color=GRID, linewidth=0.75)
    ax.legend(frameon=True, framealpha=0.96, loc="lower right")
    ax.set_title("Seed quality comparison under IC diffusion", fontsize=14, pad=11)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return agg


def draw_layer_degree(summary: dict, out_path: str | Path) -> None:
    out = resolve_path(out_path)
    fig, ax = plt.subplots(figsize=(8.8, 6.2), facecolor="white")
    colors = {"social": BLUE, "retweet": ORANGE, "reply": GREEN, "mention": PURPLE}
    for layer in ["social", "retweet", "reply", "mention"]:
        prof = summary["profiles"][layer]
        degree = np.array(prof["degree_distribution"]["degree"], dtype=float)
        count = np.array(prof["degree_distribution"]["count"], dtype=float)
        prob = count / count.sum()
        ax.scatter(degree, prob, s=14, color=colors[layer], alpha=0.58, linewidths=0, label=f"{layer} (gamma={prof['powerlaw']['alpha']:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree k")
    ax.set_ylabel("P(k)")
    ax.grid(True, which="both", color=GRID, linewidth=0.65, alpha=0.75)
    ax.legend(frameon=True, framealpha=0.96, fontsize=9)
    ax.set_title("Degree distributions across Higgs network layers", fontsize=14, pad=11)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def draw_layer_threshold(summary: dict, out_path: str | Path) -> None:
    out = resolve_path(out_path)
    layers = ["social", "retweet", "mention", "reply"]
    values = [float(summary["profiles"][layer]["sis_lambda_c"]) for layer in layers]
    colors = [BLUE, ORANGE, PURPLE, GREEN]
    fig, ax = plt.subplots(figsize=(8.6, 5.8), facecolor="white")
    bars = ax.bar(layers, values, color=colors, alpha=0.88, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(min(values) * 0.72, max(values) * 1.85)
    ax.set_ylabel("SIS threshold proxy lambda_c = <k>/<k^2> (log scale)")
    ax.set_title("Diffusion threshold differs strongly by interaction layer", fontsize=14, pad=11)
    ax.grid(True, axis="y", which="both", color=GRID, linewidth=0.75)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.12, f"{value:.4g}", ha="center", va="bottom", fontsize=9, color="#0f172a")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    ensure_dirs("figures", "results")
    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    DG = make_bidirected(G)
    nodes = sorted(int(node) for node in G.nodes())
    pos = load_positions("results/m3_positions_propaware_seed42.csv")
    degrees = {int(node): int(deg) for node, deg in G.degree()}

    seeds_df = pd.read_csv(resolve_path("results/m6_seed_sets.csv"))
    celf_top5 = [int(node) for node in seeds_df[(seeds_df["method"] == "CELF") & (seeds_df["rank"] <= K)]["node_id"]]
    degree_top5 = [int(node) for node, _deg in sorted(G.degree(), key=lambda item: (item[1], item[0]), reverse=True)[:K]]
    rng = np.random.default_rng(SEED + 80_000)
    random_top5 = [int(node) for node in rng.choice(nodes, size=K, replace=False)]

    snapshot_nodes = mean_activation_times(DG, degrees, celf_top5, nodes)
    snapshot_nodes.to_csv(resolve_path("results/m8_snapshot_node_times.csv"), index=False)
    draw_snapshots(G, pos, snapshot_nodes, celf_top5, "figures/m8_diffusion_snapshots.png")

    curve_frames = []
    for label, seed_nodes, offset in [
        ("CELF Top-5", celf_top5, 0),
        ("Degree Top-5", degree_top5, 10_000),
        ("Random 5", random_top5, 20_000),
    ]:
        frame = aggregate_ic(DG, degrees, seed_nodes, runs=RUNS, steps=STEPS, seed_offset=offset)
        frame["method"] = label
        curve_frames.append(frame)
    seed_curves = pd.concat(curve_frames, ignore_index=True)
    seed_curves.to_csv(resolve_path("results/m8_seed_comparison_curves.csv"), index=False)
    seed_summary = draw_seed_comparison(seed_curves, "figures/m8_seed_comparison.png")

    with resolve_path("results/m0_summary.json").open("r", encoding="utf-8") as fh:
        m0_summary = json.load(fh)
    draw_layer_degree(m0_summary, "figures/m8_layers_degree.png")
    draw_layer_threshold(m0_summary, "figures/m8_layers_threshold.png")

    final_rho = seed_summary[seed_summary["step"] == STEPS].set_index("method")["mean"].to_dict()
    layer_thresholds = {layer: float(m0_summary["profiles"][layer]["sis_lambda_c"]) for layer in ["social", "retweet", "reply", "mention"]}
    result = {
        "module": "M8",
        "runs": RUNS,
        "steps": STEPS,
        "snapshot_runs": SNAPSHOT_RUNS,
        "celf_top5": celf_top5,
        "degree_top5": degree_top5,
        "random_top5": random_top5,
        "final_rho": final_rho,
        "layer_thresholds": layer_thresholds,
        "figures": {
            "snapshots": str(resolve_path("figures/m8_diffusion_snapshots.png")),
            "seed_comparison": str(resolve_path("figures/m8_seed_comparison.png")),
            "layers_degree": str(resolve_path("figures/m8_layers_degree.png")),
            "layers_threshold": str(resolve_path("figures/m8_layers_threshold.png")),
        },
    }
    write_json("results/m8_summary.json", result)

    report = f"""
## M8 Visual Enhancement Report

Diffusion snapshots: `figures/m8_diffusion_snapshots.png`
Observation: IC activation starts around CELF hubs and progressively fills nearby dense communities before reaching peripheral chains.

Seed comparison: `figures/m8_seed_comparison.png`
Observation: CELF Top-5 reaches final rho={final_rho['CELF Top-5']:.3f}, Degree Top-5 reaches {final_rho['Degree Top-5']:.3f}, and Random 5 reaches {final_rho['Random 5']:.3f}.

Layer degree distributions: `figures/m8_layers_degree.png`
Observation: all four layers show heavy-tailed degree patterns, with the social layer extending to the largest high-degree range.

Layer thresholds: `figures/m8_layers_threshold.png`
Observation: the social layer has the lowest lambda_c={layer_thresholds['social']:.6f}, supporting the low-threshold diffusion explanation.

Data: `results/m8_snapshot_node_times.csv`, `results/m8_seed_comparison_curves.csv`, `results/m8_summary.json`
"""
    replace_m8_report(report)
    print(report)


if __name__ == "__main__":
    main()
