from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ttest_rel

from src.layout import load_edge_csv, random_positions, save_positions
from src.metrics import (
    graph_distance_matrix,
    graph_summary,
    neighborhood_preservation,
    node_order,
    normalized_stress,
    positions_array,
    propagation_path_readability,
)
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json
from src.viz import draw_layout


def load_config(path: str | Path) -> dict:
    with resolve_path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fmt_mean_std(mean: float, std: float) -> str:
    return f"{mean:.6g} +/- {std:.3g}"


def make_term(src, tgt, ell, weight, coef: float = 1.0) -> dict[str, Any]:
    weight = weight.astype(np.float32)
    weight = weight / max(float(weight.mean()), 1e-12)
    return {
        "src": torch.tensor(src, dtype=torch.long),
        "tgt": torch.tensor(tgt, dtype=torch.long),
        "ell": torch.tensor(ell.astype(np.float32), dtype=torch.float32),
        "weight": torch.tensor(weight, dtype=torch.float32),
        "coef": float(coef),
    }


def term_loss(X: torch.Tensor, term: dict[str, Any]) -> torch.Tensor:
    diff = X[term["src"]] - X[term["tgt"]]
    dist = torch.sqrt(torch.sum(diff * diff, dim=1) + 1e-9)
    return term["coef"] * torch.mean(term["weight"] * (dist - term["ell"]) ** 2)


def train_fullbatch_terms(
    init: np.ndarray,
    terms: list[dict[str, Any]],
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
) -> tuple[np.ndarray, list[float], float]:
    torch.manual_seed(seed)
    started = time.time()
    X = torch.nn.Parameter(torch.tensor(init.astype(np.float32), dtype=torch.float32))
    opt = torch.optim.Adam([X], lr=learning_rate)

    def full_loss() -> float:
        with torch.no_grad():
            loss = sum(term_loss(X, term) for term in terms)
            return float(loss.detach().cpu())

    losses = [full_loss()]
    for _ in range(epochs):
        loss = sum(term_loss(X, term) for term in terms)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([X], max_norm=10.0)
        opt.step()
        with torch.no_grad():
            X -= X.mean(dim=0, keepdim=True)
        losses.append(full_loss())
    return X.detach().cpu().numpy(), losses, time.time() - started


def normalize_array(X: np.ndarray) -> np.ndarray:
    X = X - X.mean(axis=0, keepdims=True)
    rms = np.sqrt(np.mean(np.sum(X * X, axis=1)))
    return X / rms if rms > 0 else X


def array_to_pos(nodes: list[int], X: np.ndarray) -> dict[int, np.ndarray]:
    X = normalize_array(X)
    return {node: X[i] for i, node in enumerate(nodes)}


def plot_distribution(values: np.ndarray, out_path: str | Path, title: str, xlabel: str) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=60, color="#2563eb", alpha=0.82)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_loss_curves(losses_by_config: dict[str, dict[int, list[float]]], out_path: str | Path) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, by_seed in losses_by_config.items():
        arr = np.array([vals for _, vals in sorted(by_seed.items())], dtype=float)
        x = np.arange(arr.shape[1])
        ax.plot(x, arr.mean(axis=0), label=name)
    ax.set_title("M3.6 objective convergence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Objective loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.6: repair propagation-aware objective and ablate variants.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed0 = int(cfg.get("seed", 42))
    set_seed(seed0)
    ensure_dirs(cfg["results_dir"], cfg["figures_dir"])
    mcfg = cfg["m36"]
    seeds = [int(seed) for seed in mcfg["seeds"]]
    epochs = int(mcfg["epochs"])
    lr = float(mcfg["learning_rate"])
    eps = float(mcfg["epsilon"])
    clip_q = float(mcfg["ell_clip_quantile"])
    k = int(mcfg["np_k"])

    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    nodes = node_order(G)
    n = len(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    dist_path = resolve_path("results/m1_graph_distances.npy")
    if dist_path.exists():
        graph_dist = np.load(dist_path)
    else:
        graph_dist = graph_distance_matrix(G, nodes)
        np.save(dist_path, graph_dist)

    tri_i, tri_j = np.triu_indices(n, k=1)
    topo_d = graph_dist[tri_i, tri_j].astype(np.float32)
    topo_median = float(np.median(topo_d))
    topo_ell = topo_d / topo_median
    topo_w = 1.0 / np.square(topo_d)
    topo_term = make_term(tri_i, tri_j, topo_ell, topo_w, coef=1.0)

    pi_df = pd.read_csv(resolve_path("data/processed/m2_pi_train_edges.csv"))
    prop_src = []
    prop_tgt = []
    prop_pi = []
    prop_d = []
    for row in pi_df.itertuples(index=False):
        source = int(row.source)
        target = int(row.target)
        if source not in node_to_idx or target not in node_to_idx:
            continue
        i = node_to_idx[source]
        j = node_to_idx[target]
        d = float(graph_dist[i, j])
        if not np.isfinite(d) or d <= 0:
            continue
        prop_src.append(i)
        prop_tgt.append(j)
        prop_pi.append(float(row.pi))
        prop_d.append(d)
    prop_src = np.array(prop_src, dtype=np.int64)
    prop_tgt = np.array(prop_tgt, dtype=np.int64)
    prop_pi = np.array(prop_pi, dtype=np.float32)
    prop_d = np.array(prop_d, dtype=np.float32)
    total_pairs = n * (n - 1) // 2
    constrained_ratio = len(prop_pi) / total_pairs

    ell_inverse_raw = 1.0 / (prop_pi + eps)
    ell_ratio = float(ell_inverse_raw.max() / np.median(ell_inverse_raw))
    plot_distribution(ell_inverse_raw, "figures/m36_inverse_ell_hist.png", "M3.6 inverse propagation length distribution", "1 / (pi + epsilon)")

    inv_clip = float(np.quantile(ell_inverse_raw, clip_q))
    inv_ell = np.minimum(ell_inverse_raw, inv_clip)
    inv_ell = inv_ell / np.median(inv_ell)
    exp_ell = np.exp(-prop_pi)
    exp_ell = exp_ell / np.median(exp_ell)
    prop_topo_ell = prop_d / topo_median
    prop_inv_term = make_term(prop_src, prop_tgt, inv_ell, prop_pi, coef=1.0)
    prop_exp_term = make_term(prop_src, prop_tgt, exp_ell, prop_pi, coef=1.0)

    configs: dict[str, list[dict[str, Any]]] = {"TopoFull": [topo_term]}
    for lam in mcfg["lambda_grid"]:
        configs[f"A_dense_lam{lam}"] = [topo_term, make_term(prop_src, prop_tgt, inv_ell, prop_pi, coef=float(lam))]
    configs["B_exp_sparse"] = [prop_exp_term]
    for alpha in mcfg["c_alpha_grid"]:
        configs[f"C_weight_alpha{alpha}"] = [
            topo_term,
            make_term(prop_src, prop_tgt, prop_topo_ell, prop_pi, coef=float(alpha)),
        ]

    rows = []
    losses_by_config: dict[str, dict[int, list[float]]] = {name: {} for name in configs}
    cascades_path = "data/processed/m2_cascades.csv"
    activations_path = "data/processed/m2_cascade_activations.csv"
    min_size = int(cfg["m2"]["min_ppr_cascade_size"])

    for seed in seeds:
        init_pos = random_positions(G, seed)
        init = positions_array(nodes, init_pos).astype(np.float32)
        for name, terms in configs.items():
            print(f"[m36] seed={seed} config={name}", flush=True)
            X, losses, elapsed = train_fullbatch_terms(init, terms, seed=seed, epochs=epochs, learning_rate=lr)
            losses_by_config[name][seed] = losses
            pos = array_to_pos(nodes, X)
            save_positions(f"results/m36_positions_{name}_seed{seed}.csv", pos)
            Xn = positions_array(nodes, pos)
            ppr = propagation_path_readability(pos, cascades_path, activations_path, min_size=min_size)
            rows.append(
                {
                    "config": name,
                    "seed": seed,
                    "time_s": elapsed,
                    "initial_loss": losses[0],
                    "final_loss": losses[-1],
                    "PPR": ppr["PPR"],
                    "PPR_std": ppr["PPR_std"],
                    "cascades": ppr["cascades"],
                    "stress": normalized_stress(Xn, graph_dist),
                    f"NP@{k}": neighborhood_preservation(Xn, graph_dist, k=k),
                }
            )

    per_seed = pd.DataFrame(rows)
    per_seed_path = resolve_path("results/m36_metrics_per_seed.csv")
    per_seed.to_csv(per_seed_path, index=False)
    grouped = per_seed.groupby("config")[["PPR", "stress", f"NP@{k}", "time_s"]].agg(["mean", "std"])
    grouped.columns = ["_".join(col).strip("_") for col in grouped.columns]
    grouped = grouped.reset_index()
    summary_path = resolve_path("results/m36_metrics_summary.csv")
    grouped.to_csv(summary_path, index=False)

    topo = per_seed[per_seed["config"] == "TopoFull"].sort_values("seed")
    paired_rows = []
    for name in configs:
        if name == "TopoFull":
            continue
        cur = per_seed[per_seed["config"] == name].sort_values("seed")
        paired = cur[["seed", "PPR"]].merge(topo[["seed", "PPR"]], on="seed", suffixes=("_config", "_topo"))
        paired["PPR_diff"] = paired["PPR_config"] - paired["PPR_topo"]
        test = ttest_rel(paired["PPR_config"], paired["PPR_topo"], alternative="greater")
        stress_mean = float(grouped.loc[grouped["config"] == name, "stress_mean"].iloc[0])
        topo_stress = float(grouped.loc[grouped["config"] == "TopoFull", "stress_mean"].iloc[0])
        paired_rows.append(
            {
                "config": name,
                "mean_diff": float(paired["PPR_diff"].mean()),
                "std_diff": float(paired["PPR_diff"].std(ddof=1)),
                "pvalue_greater": float(test.pvalue),
                "t_statistic": float(test.statistic),
                "stress_ratio_vs_topo": stress_mean / topo_stress,
                "healthy_stress": bool(stress_mean <= topo_stress * 1.5),
                "significant_ppr_gain": bool((paired["PPR_diff"].mean() > 0) and (float(test.pvalue) < 0.05)),
            }
        )
    paired_summary = pd.DataFrame(paired_rows)
    paired_path = resolve_path("results/m36_paired_vs_topo.csv")
    paired_summary.to_csv(paired_path, index=False)

    plot_loss_curves({name: losses_by_config[name] for name in configs if name in {"TopoFull", "A_dense_lam0.1", "A_dense_lam0.3", "A_dense_lam1.0", "C_weight_alpha1.0", "B_exp_sparse"}}, "figures/m36_loss.png")

    best_candidates = paired_summary[paired_summary["healthy_stress"] & paired_summary["significant_ppr_gain"]]
    best_name = None
    if not best_candidates.empty:
        best_name = best_candidates.sort_values(["mean_diff", "stress_ratio_vs_topo"], ascending=[False, True]).iloc[0]["config"]
    else:
        healthy = paired_summary[paired_summary["healthy_stress"]]
        if not healthy.empty:
            best_name = healthy.sort_values("mean_diff", ascending=False).iloc[0]["config"]
        else:
            best_name = paired_summary.sort_values("mean_diff", ascending=False).iloc[0]["config"]
    draw_layout(G, pd.read_csv(resolve_path(f"results/m36_positions_{best_name}_seed42.csv")).set_index("node_id")[["x", "y"]].apply(lambda r: np.array([r["x"], r["y"]]), axis=1).to_dict(), "figures/m36_best.png", f"M3.6 best candidate {best_name}")

    gate_pass = not best_candidates.empty
    gate_reasons = []
    if not gate_pass:
        gate_reasons.append("no variant has both healthy stress and significant PPR gain over TopoFull")

    diagnostics = {
        "n_nodes": n,
        "total_unordered_pairs": total_pairs,
        "pi_directed_pairs": int(len(prop_pi)),
        "pi_pair_to_total_unordered_ratio": float(constrained_ratio),
        "inverse_ell_min": float(ell_inverse_raw.min()),
        "inverse_ell_median": float(np.median(ell_inverse_raw)),
        "inverse_ell_max": float(ell_inverse_raw.max()),
        "inverse_ell_max_to_median": ell_ratio,
    }
    result = {
        "gate": "PASS" if gate_pass else "FAIL",
        "gate_reasons": gate_reasons,
        "diagnostics": diagnostics,
        "best_candidate": best_name,
        "per_seed": str(per_seed_path),
        "summary": str(summary_path),
        "paired_vs_topo": str(paired_path),
        "figures": {
            "inverse_ell": str(resolve_path("figures/m36_inverse_ell_hist.png")),
            "loss": str(resolve_path("figures/m36_loss.png")),
            "best": str(resolve_path("figures/m36_best.png")),
        },
    }
    write_json("results/m36_summary.json", result)

    table_lines = []
    for _, row in grouped.sort_values("config").iterrows():
        table_lines.append(
            "| {config} | {ppr} | {stress} | {npk} |".format(
                config=row["config"],
                ppr=fmt_mean_std(row["PPR_mean"], row["PPR_std"]),
                stress=fmt_mean_std(row["stress_mean"], row["stress_std"]),
                npk=fmt_mean_std(row[f"NP@{k}_mean"], row[f"NP@{k}_std"]),
            )
        )
    paired_lines = []
    for _, row in paired_summary.sort_values("config").iterrows():
        paired_lines.append(
            "| {config} | {mean_diff:.6g} | {pvalue:.6g} | {ratio:.3g} | {healthy} |".format(
                config=row["config"],
                mean_diff=row["mean_diff"],
                pvalue=row["pvalue_greater"],
                ratio=row["stress_ratio_vs_topo"],
                healthy=row["healthy_stress"],
            )
        )
    conclusion = "No variant clears both requirements; likely need to return to M2 and re-estimate pi_ij." if not gate_pass else f"{best_name} clears the healthy-stress and significant-PPR gate."
    report = f"""
## M3.6 Report

M3.6 GATE: {'PASS' if gate_pass else 'FAIL'}
Reason: {'all M3.6 pass checks satisfied' if gate_pass else '; '.join(gate_reasons)}

Diagnostics:
- constrained pi pairs = {len(prop_pi):,} / total unordered node pairs = {total_pairs:,} ({constrained_ratio:.4%})
- inverse length ell=1/(pi+eps): min={ell_inverse_raw.min():.6g}, median={np.median(ell_inverse_raw):.6g}, max={ell_inverse_raw.max():.6g}, max/median={ell_ratio:.3g}
- ell distribution: `figures/m36_inverse_ell_hist.png`

Paired vs TopoFull:
| Variant | mean PPR diff | paired p(one-sided) | stress ratio | healthy stress |
|---|---:|---:|---:|---:|
{chr(10).join(paired_lines)}

Main metrics:
| Config | PPR | stress | NP@{k} |
|---|---:|---:|---:|
{chr(10).join(table_lines)}

Loss: `figures/m36_loss.png`
Best/closest candidate figure: `figures/m36_best.png`

Conclusion: {conclusion}
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
