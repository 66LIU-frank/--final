from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import ttest_rel

from src.layout import (
    fa2_layout,
    fr_layout,
    load_edge_csv,
    load_positions,
    pair_sgd_layout,
    random_positions,
    save_positions,
)
from src.metrics import (
    graph_distance_matrix,
    graph_summary,
    layout_metrics,
    neighborhood_preservation_diagnostics,
    node_order,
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


def build_matched_pair_frames(
    pi_path: str | Path,
    graph_dist: np.ndarray,
    nodes: list[int],
    *,
    epsilon: float,
    ell_clip_quantile: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pi_df = pd.read_csv(resolve_path(pi_path))
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    rows_prop = []
    rows_topo = []
    ell_raw_values = []
    topo_raw_values = []
    tmp = []
    for row in pi_df.itertuples(index=False):
        source = int(row.source)
        target = int(row.target)
        if source not in node_to_idx or target not in node_to_idx:
            continue
        d = float(graph_dist[node_to_idx[source], node_to_idx[target]])
        if not np.isfinite(d) or d <= 0:
            continue
        pi = float(row.pi)
        ell_raw = 1.0 / (pi + epsilon)
        tmp.append((source, target, pi, d, ell_raw))
        ell_raw_values.append(ell_raw)
        topo_raw_values.append(d)
    if not tmp:
        raise ValueError("No matched train pairs available")
    ell_clip = float(np.quantile(np.array(ell_raw_values), ell_clip_quantile))
    prop_median = float(np.median(np.minimum(np.array(ell_raw_values), ell_clip)))
    topo_median = float(np.median(np.array(topo_raw_values)))
    for source, target, pi, d, ell_raw in tmp:
        rows_prop.append(
            {
                "source": source,
                "target": target,
                "ell": min(ell_raw, ell_clip) / prop_median,
                "weight": pi,
            }
        )
        rows_topo.append(
            {
                "source": source,
                "target": target,
                "ell": d / topo_median,
                "weight": 1.0 / (d * d),
            }
        )
    return pd.DataFrame(rows_prop), pd.DataFrame(rows_topo)


def plot_losses(losses: dict[str, dict[int, list[float]]], out_path: str | Path) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"PropAware": "#2563eb", "TopoSGD": "#dc2626"}
    for layout, by_seed in losses.items():
        arr = np.array([vals for _, vals in sorted(by_seed.items())], dtype=float)
        x = np.arange(arr.shape[1])
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        ax.plot(x, mean, label=layout, color=colors.get(layout))
        ax.fill_between(x, mean - std, mean + std, color=colors.get(layout), alpha=0.14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SGD objective loss")
    ax.set_title("M3.5 fair-SGD convergence")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def ensure_baseline_position(layout_name: str, G, seed: int) -> tuple[dict[int, np.ndarray], float]:
    path = resolve_path(f"results/m35_positions_{layout_name.lower()}_seed{seed}.csv")
    if path.exists():
        return load_positions(path), float("nan")
    if layout_name == "FR":
        existing = resolve_path(f"results/m1_positions_fr_seed{seed}.csv")
        if existing.exists():
            pos = load_positions(existing)
            save_positions(path, pos)
            return pos, float("nan")
        pos, elapsed = fr_layout(G, seed=seed, iterations=250)
    elif layout_name == "FA2":
        existing = resolve_path(f"results/m1_positions_fa2_seed{seed}.csv")
        if existing.exists():
            pos = load_positions(existing)
            save_positions(path, pos)
            return pos, float("nan")
        pos, elapsed = fa2_layout(G, seed=seed, iterations=300)
    else:
        raise ValueError(layout_name)
    save_positions(path, pos)
    return pos, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.5: fair TopoSGD vs PropAware core gate.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed0 = int(cfg.get("seed", 42))
    set_seed(seed0)
    ensure_dirs(cfg["results_dir"], cfg["figures_dir"])
    mcfg = cfg["m35"]
    seeds = [int(seed) for seed in mcfg["seeds"]]

    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    summary = graph_summary(G)
    nodes = node_order(G)
    dist_path = resolve_path("results/m1_graph_distances.npy")
    if dist_path.exists():
        graph_dist = np.load(dist_path)
    else:
        graph_dist = graph_distance_matrix(G, nodes)
        np.save(dist_path, graph_dist)

    prop_pairs, topo_pairs = build_matched_pair_frames(
        "data/processed/m2_pi_train_edges.csv",
        graph_dist,
        nodes,
        epsilon=float(mcfg["epsilon"]),
        ell_clip_quantile=float(mcfg["ell_clip_quantile"]),
    )
    prop_pairs.to_csv(resolve_path("results/m35_propaware_pairs.csv"), index=False)
    topo_pairs.to_csv(resolve_path("results/m35_toposgd_pairs.csv"), index=False)

    cascades_path = "data/processed/m2_cascades.csv"
    activations_path = "data/processed/m2_cascade_activations.csv"
    min_size = int(cfg["m2"]["min_ppr_cascade_size"])

    rows = []
    losses: dict[str, dict[int, list[float]]] = {"PropAware": {}, "TopoSGD": {}}
    np_diag_rows = []
    for seed in seeds:
        print(f"[m35] seed={seed}", flush=True)
        init_pos = random_positions(G, seed)
        for layout_name, pairs in [("PropAware", prop_pairs), ("TopoSGD", topo_pairs)]:
            pos, loss, elapsed = pair_sgd_layout(
                G,
                pairs,
                seed=seed,
                init_pos=init_pos,
                epochs=int(mcfg["epochs"]),
                learning_rate=float(mcfg["learning_rate"]),
                batch_size=int(mcfg["batch_size"]),
            )
            losses[layout_name][seed] = loss
            save_positions(f"results/m35_positions_{layout_name.lower()}_seed{seed}.csv", pos)
            quality = layout_metrics(G, pos, graph_dist, k=int(mcfg["np_k"]), seed=seed)
            ppr = propagation_path_readability(pos, cascades_path, activations_path, min_size=min_size)
            rows.append(
                {
                    "layout": layout_name,
                    "seed": seed,
                    "time_s": elapsed,
                    "initial_loss": loss[0],
                    "final_loss": loss[-1],
                    **quality,
                    **ppr,
                }
            )
            diag = neighborhood_preservation_diagnostics(
                positions_array(nodes, pos),
                graph_dist,
                k=int(mcfg["np_k"]),
            )
            np_diag_rows.append({"layout": layout_name, "seed": seed, **diag})

        for layout_name in ["FR", "FA2"]:
            pos, elapsed = ensure_baseline_position(layout_name, G, seed)
            quality = layout_metrics(G, pos, graph_dist, k=int(mcfg["np_k"]), seed=seed)
            ppr = propagation_path_readability(pos, cascades_path, activations_path, min_size=min_size)
            rows.append({"layout": layout_name, "seed": seed, "time_s": elapsed, **quality, **ppr})
            diag = neighborhood_preservation_diagnostics(
                positions_array(nodes, pos),
                graph_dist,
                k=int(mcfg["np_k"]),
            )
            np_diag_rows.append({"layout": layout_name, "seed": seed, **diag})

    per_seed = pd.DataFrame(rows)
    per_seed_path = resolve_path("results/m35_metrics_per_seed.csv")
    per_seed.to_csv(per_seed_path, index=False)
    np_diag = pd.DataFrame(np_diag_rows)
    np_diag_path = resolve_path("results/m35_np_diagnostics.csv")
    np_diag.to_csv(np_diag_path, index=False)

    metric_cols = ["PPR", "stress", f"NP@{int(mcfg['np_k'])}", "time_s"]
    grouped = per_seed.groupby("layout")[metric_cols].agg(["mean", "std"])
    grouped.columns = ["_".join(col).strip("_") for col in grouped.columns]
    grouped = grouped.reset_index()
    summary_path = resolve_path("results/m35_metrics_summary.csv")
    grouped.to_csv(summary_path, index=False)

    prop = per_seed[per_seed["layout"] == "PropAware"].sort_values("seed")
    topo = per_seed[per_seed["layout"] == "TopoSGD"].sort_values("seed")
    paired = prop[["seed", "PPR"]].merge(topo[["seed", "PPR"]], on="seed", suffixes=("_propaware", "_toposgd"))
    paired["PPR_diff"] = paired["PPR_propaware"] - paired["PPR_toposgd"]
    paired_path = resolve_path("results/m35_paired_ppr.csv")
    paired.to_csv(paired_path, index=False)
    ttest = ttest_rel(paired["PPR_propaware"], paired["PPR_toposgd"], alternative="greater")

    plot_losses(losses, "figures/m35_loss.png")
    draw_layout(G, load_positions("results/m35_positions_propaware_seed42.csv"), "figures/m35_propaware.png", "M3.5 PropAware fair-SGD")
    draw_layout(G, load_positions("results/m35_positions_toposgd_seed42.csv"), "figures/m35_toposgd.png", "M3.5 TopoSGD fair-SGD")

    prop_mean = float(grouped.loc[grouped["layout"] == "PropAware", "PPR_mean"].iloc[0])
    topo_mean = float(grouped.loc[grouped["layout"] == "TopoSGD", "PPR_mean"].iloc[0])
    loss_ok = all(vals[-1] < vals[0] for by_seed in losses.values() for vals in by_seed.values())
    gate_reasons = []
    if not loss_ok:
        gate_reasons.append("one or more SGD losses did not decrease")
    if not prop_mean > topo_mean:
        gate_reasons.append("PropAware mean PPR is not higher than TopoSGD")
    if not float(ttest.pvalue) < 0.05:
        gate_reasons.append("paired one-sided t-test p-value is not < 0.05")
    gate_pass = not gate_reasons

    result = {
        "gate": "PASS" if gate_pass else "FAIL",
        "gate_reasons": gate_reasons,
        "graph": summary,
        "seeds": seeds,
        "protocol": {
            "pair_set": "matched nonzero train pi_ij directed pairs",
            "init": mcfg["init"],
            "epochs": int(mcfg["epochs"]),
            "learning_rate": float(mcfg["learning_rate"]),
            "toposgd": "ell=d_ij/median(d), weight=(1/d_ij^2)/mean",
            "propaware": "ell=clipped(1/(pi+epsilon))/median, weight=pi/mean",
        },
        "paired_ppr_diff_mean": float(paired["PPR_diff"].mean()),
        "paired_ppr_diff_std": float(paired["PPR_diff"].std(ddof=1)),
        "paired_t_statistic": float(ttest.statistic),
        "paired_ttest_pvalue_greater": float(ttest.pvalue),
        "files": {
            "per_seed": str(per_seed_path),
            "summary": str(summary_path),
            "paired": str(paired_path),
            "np_diagnostics": str(np_diag_path),
            "loss": str(resolve_path("figures/m35_loss.png")),
            "propaware": str(resolve_path("figures/m35_propaware.png")),
            "toposgd": str(resolve_path("figures/m35_toposgd.png")),
        },
    }
    write_json("results/m35_summary.json", result)

    table_lines = []
    for _, row in grouped.sort_values("layout").iterrows():
        table_lines.append(
            "| {layout} | {ppr} | {stress} | {npk} |".format(
                layout=row["layout"],
                ppr=fmt_mean_std(row["PPR_mean"], row["PPR_std"]),
                stress=fmt_mean_std(row["stress_mean"], row["stress_std"]),
                npk=fmt_mean_std(row[f"NP@{int(mcfg['np_k'])}_mean"], row[f"NP@{int(mcfg['np_k'])}_std"]),
            )
        )
    diff_lines = []
    for row in paired.itertuples(index=False):
        diff_lines.append(f"- seed {row.seed}: {row.PPR_diff:.6g}")
    diag_summary = np_diag.groupby("layout").mean(numeric_only=True).reset_index()
    diag_lines = []
    for _, row in diag_summary.sort_values("layout").iterrows():
        diag_lines.append(
            "| {layout} | {strict:.6g} | {tol:.6g} | {d2:.6g} | {tie:.3g} |".format(
                layout=row["layout"],
                strict=row[f"NP@{int(mcfg['np_k'])}_strict"],
                tol=row[f"NP@{int(mcfg['np_k'])}_tolerant_ties"],
                d2=row["geom_knn_frac_graph_dist_le_2"],
                tie=row["graph_knn_mean_tie_count_at_kth_radius"],
            )
        )
    report = f"""
## M3.5 Report

M3.5 GATE: {'PASS' if gate_pass else 'FAIL'}
Reason: {'all M3.5 pass checks satisfied' if gate_pass else '; '.join(gate_reasons)}

Protocol: same pair-SGD implementation, same random initialization per seed, same {int(mcfg['epochs'])} epochs. Pair set is matched nonzero train pi_ij directed pairs; TopoSGD uses ell=d_ij and w=1/d_ij^2 on those pairs, PropAware uses train pi_ij. PPR uses only holdout cascades.

Paired PPR differences PropAware - TopoSGD:
{chr(10).join(diff_lines)}
Mean diff={paired['PPR_diff'].mean():.6g}, paired one-sided t-test p={float(ttest.pvalue):.6g}

| Layout | PPR | stress | NP@{int(mcfg['np_k'])} |
|---|---:|---:|---:|
{chr(10).join(table_lines)}

Loss curve: `figures/m35_loss.png`
Layouts: `figures/m35_propaware.png`, `figures/m35_toposgd.png`

NP@{int(mcfg['np_k'])} diagnostic:
| Layout | strict NP | tie-tolerant NP | geom kNN graph-dist<=2 | mean tie count |
|---|---:|---:|---:|---:|
{chr(10).join(diag_lines)}

Conclusion: {'PropAware remains significantly higher than TopoSGD under the fair same-solver protocol.' if gate_pass else 'PropAware does not yet clear the fair same-solver significance gate.'}
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
