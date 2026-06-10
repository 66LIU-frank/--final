from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import ndlib.models.ModelConfig as mc
import ndlib.models.epidemics as ep
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from src.layout import load_edge_csv, load_positions
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json


SEED = 42
IC_RUNS = 60
IC_STEPS = 25
SIS_RUNS = 40
SIS_STEPS = 60
SIS_RECOVERY = 0.20
SIS_BETA = 0.08


def make_bidirected(G: nx.Graph) -> nx.DiGraph:
    DG = nx.DiGraph()
    DG.add_nodes_from(G.nodes())
    for u, v in G.edges():
        DG.add_edge(u, v)
        DG.add_edge(v, u)
    return DG


def diffusion_threshold(G: nx.Graph) -> tuple[float, float, float]:
    degrees = np.array([deg for _, deg in G.degree()], dtype=float)
    mean_k = float(degrees.mean())
    mean_k2 = float(np.mean(degrees * degrees))
    return mean_k, mean_k2, mean_k / mean_k2


def full_social_lambda_c() -> float | None:
    path = resolve_path("results/m0_summary.json")
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)
    social = summary.get("profiles", {}).get("social", {})
    value = social.get("sis_lambda_c")
    return None if value is None else float(value)


def seed_nodes_from_m4(G: nx.Graph, k: int = 5) -> list[int]:
    path = resolve_path("results/m4_nodes.csv")
    if path.exists():
        df = pd.read_csv(path)
        return [int(node) for node in df.nlargest(k, "centrality")["node_id"]]
    pagerank = nx.pagerank(G, alpha=0.85)
    return [int(node) for node, _ in sorted(pagerank.items(), key=lambda item: item[1], reverse=True)[:k]]


def configure_ic_model(DG: nx.DiGraph, degrees: dict[int, int], seed_nodes: list[int], seed: int) -> ep.IndependentCascadesModel:
    model = ep.IndependentCascadesModel(DG, seed=seed)
    config = mc.Configuration()
    config.add_model_initial_configuration("Infected", seed_nodes)
    for u, v in DG.edges():
        p_uv = 1.0 / max(float(degrees[v]), 1.0)
        config.add_edge_configuration("threshold", (u, v), min(1.0, p_uv))
    model.set_initial_status(config)
    return model


def run_ic(DG: nx.DiGraph, nodes: list[int], degrees: dict[int, int], seed_nodes: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    activation_counts = np.zeros(len(nodes), dtype=float)
    curves = []
    for run in range(IC_RUNS):
        seed = SEED + run
        random.seed(seed)
        np.random.seed(seed)
        model = configure_ic_model(DG, degrees, seed_nodes, seed)
        activated: set[int] = set(seed_nodes)
        rho = []
        for step in range(IC_STEPS + 1):
            iteration = model.iteration()
            for node, status in iteration["status"].items():
                if status != 0:
                    activated.add(int(node))
            for node, status in model.status.items():
                if status != 0:
                    activated.add(int(node))
            rho.append(len(activated) / len(nodes))
        for node in activated:
            activation_counts[node_to_idx[int(node)]] += 1.0
        curves.extend({"model": "IC", "run": run, "step": step, "rho": value} for step, value in enumerate(rho))

    prob = activation_counts / IC_RUNS
    node_df = pd.DataFrame(
        {
            "node_id": nodes,
            "activation_prob": prob,
            "activation_var": prob * (1.0 - prob),
        }
    )
    return node_df, pd.DataFrame(curves)


def configure_sis_model(G: nx.Graph, seed_nodes: list[int], seed: int) -> ep.SISModel:
    model = ep.SISModel(G, seed=seed)
    config = mc.Configuration()
    config.add_model_parameter("beta", SIS_BETA)
    config.add_model_parameter("lambda", SIS_RECOVERY)
    config.add_model_parameter("tp_rate", 1)
    config.add_model_initial_configuration("Infected", seed_nodes)
    model.set_initial_status(config)
    return model


def run_sis(G: nx.Graph, nodes: list[int], seed_nodes: list[int]) -> pd.DataFrame:
    curves = []
    for run in range(SIS_RUNS):
        seed = SEED + 10_000 + run
        random.seed(seed)
        np.random.seed(seed)
        model = configure_sis_model(G, seed_nodes, seed)
        rho = []
        for step in range(SIS_STEPS + 1):
            model.iteration()
            infected = sum(1 for status in model.status.values() if status == 1)
            rho.append(infected / len(nodes))
        curves.extend({"model": "SIS", "run": run, "step": step, "rho": value} for step, value in enumerate(rho))
    return pd.DataFrame(curves)


def draw_uncertainty_map(
    G: nx.Graph,
    pos: dict[int, np.ndarray],
    node_df: pd.DataFrame,
    seed_nodes: list[int],
    out_path: str | Path,
) -> None:
    out = resolve_path(out_path)
    nodes = node_df["node_id"].astype(int).tolist()
    coords = np.array([pos[node] for node in nodes], dtype=float)
    idx = {node: i for i, node in enumerate(nodes)}
    segments = [(coords[idx[u]], coords[idx[v]]) for u, v in G.edges()]
    prob = node_df["activation_prob"].to_numpy(dtype=float)
    var = node_df["activation_var"].to_numpy(dtype=float)
    degree = np.array([G.degree(node) for node in nodes], dtype=float)
    base_size = 9 + 50 * np.sqrt(degree / max(float(degree.max()), 1.0))
    halo_size = 80 + 1250 * np.sqrt(var / max(float(var.max()), 1e-12))

    fig, ax = plt.subplots(figsize=(12, 10), facecolor="white")
    ax.add_collection(LineCollection(segments, colors="#94a3b8", linewidths=0.2, alpha=0.12, zorder=1))
    ax.scatter(coords[:, 0], coords[:, 1], s=halo_size, c="#f59e0b", alpha=0.12, linewidths=0, zorder=2)
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=base_size,
        c=prob,
        cmap="magma_r",
        vmin=0,
        vmax=1,
        alpha=0.92,
        edgecolors="#111827",
        linewidths=0.12,
        zorder=3,
    )
    seed_xy = np.array([pos[node] for node in seed_nodes], dtype=float)
    ax.scatter(seed_xy[:, 0], seed_xy[:, 1], marker="*", s=260, c="#22c55e", edgecolors="#052e16", linewidths=0.8, zorder=5, label="seed nodes")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.032, pad=0.01)
    cbar.set_label("IC activation probability")
    ax.text(
        0.014,
        0.018,
        "Orange halo = run-to-run activation variance",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#cbd5e1", "lw": 0.6, "alpha": 0.92},
    )
    ax.set_title("Diffusion uncertainty on propagation-aware layout", fontsize=16, pad=13)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=260, bbox_inches="tight")
    plt.close(fig)


def draw_curves(curves: pd.DataFrame, out_path: str | Path) -> None:
    out = resolve_path(out_path)
    agg = curves.groupby(["model", "step"])["rho"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor="white")
    styles = {
        "IC": {"color": "#2563eb", "label": "IC cumulative activation"},
        "SIS": {"color": "#dc2626", "label": "SIS infected density"},
    }
    for model, group in agg.groupby("model"):
        style = styles[model]
        x = group["step"].to_numpy(dtype=float)
        y = group["mean"].to_numpy(dtype=float)
        sd = group["std"].fillna(0).to_numpy(dtype=float)
        ax.plot(x, y, color=style["color"], lw=2.4, label=style["label"])
        ax.fill_between(x, np.maximum(0, y - sd), np.minimum(1, y + sd), color=style["color"], alpha=0.14, linewidth=0)
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Active fraction rho(t)")
    ax.set_ylim(0, 1.02)
    ax.grid(True, color="#e2e8f0", linewidth=0.7)
    ax.legend(frameon=True, framealpha=0.95, loc="best")
    ax.set_title("Diffusion dynamics on the Higgs subgraph", fontsize=14, pad=11)
    fig.tight_layout()
    fig.savefig(out, dpi=240)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    ensure_dirs("results", "figures")
    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    nodes = sorted(int(node) for node in G.nodes())
    pos = load_positions("results/m3_positions_propaware_seed42.csv")
    degrees = {int(node): int(deg) for node, deg in G.degree()}
    seed_nodes = seed_nodes_from_m4(G, k=5)
    mean_k, mean_k2, lambda_c = diffusion_threshold(G)
    full_lambda = full_social_lambda_c()

    DG = make_bidirected(G)
    ic_nodes, ic_curves = run_ic(DG, nodes, degrees, seed_nodes)
    sis_curves = run_sis(G, nodes, seed_nodes)
    curves = pd.concat([ic_curves, sis_curves], ignore_index=True)
    ic_nodes["degree"] = [degrees[int(node)] for node in ic_nodes["node_id"]]
    ic_nodes.to_csv(resolve_path("results/m5_ic_node_uncertainty.csv"), index=False)
    curves.to_csv(resolve_path("results/m5_diffusion_curves.csv"), index=False)
    draw_uncertainty_map(G, pos, ic_nodes, seed_nodes, "figures/m5_diffusion_uncertainty.png")
    draw_curves(curves, "figures/m5_diffusion_curves.png")

    curve_agg = curves.groupby(["model", "step"])["rho"].mean().reset_index()
    ic_final = float(curve_agg[curve_agg["model"] == "IC"].sort_values("step")["rho"].iloc[-1])
    sis_group = curve_agg[curve_agg["model"] == "SIS"].sort_values("step")
    sis_peak = float(sis_group["rho"].max())
    sis_final = float(sis_group["rho"].iloc[-1])
    summary = {
        "module": "M5",
        "seed_nodes": seed_nodes,
        "ic_runs": IC_RUNS,
        "ic_steps": IC_STEPS,
        "sis_runs": SIS_RUNS,
        "sis_steps": SIS_STEPS,
        "ic_probability": "p_uv = 1 / degree(v) on bidirected edges",
        "sis_beta": SIS_BETA,
        "sis_recovery_lambda": SIS_RECOVERY,
        "sis_beta_over_recovery": SIS_BETA / SIS_RECOVERY,
        "subgraph_mean_degree": mean_k,
        "subgraph_mean_degree_sq": mean_k2,
        "subgraph_lambda_c": lambda_c,
        "full_social_lambda_c": full_lambda,
        "ic_final_rho_mean": ic_final,
        "sis_peak_rho_mean": sis_peak,
        "sis_final_rho_mean": sis_final,
        "uncertainty_figure": str(resolve_path("figures/m5_diffusion_uncertainty.png")),
        "curve_figure": str(resolve_path("figures/m5_diffusion_curves.png")),
    }
    write_json("results/m5_summary.json", summary)

    report = f"""
## M5 Report

Seeds: {", ".join(str(node) for node in seed_nodes)}
IC: p_uv = 1 / k_v, {IC_RUNS} runs, final rho={ic_final:.3f}
SIS: beta={SIS_BETA:.3f}, recovery lambda={SIS_RECOVERY:.3f}, beta/lambda={SIS_BETA / SIS_RECOVERY:.3f}, peak rho={sis_peak:.3f}, final rho={sis_final:.3f}

Threshold proxy on 2,000-node subgraph: <k>={mean_k:.3f}, <k^2>={mean_k2:.3f}, lambda_c=<k>/<k^2>={lambda_c:.5f}
Full Higgs social layer lambda_c from M0: {full_lambda:.6f}

Uncertainty map: `figures/m5_diffusion_uncertainty.png`
Diffusion curves: `figures/m5_diffusion_curves.png`
Node probabilities: `results/m5_ic_node_uncertainty.csv`
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
