from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.layout import (
    load_edge_csv,
    load_positions,
    propagation_aware_sgd_layout,
    save_positions,
)
from src.metrics import (
    graph_distance_matrix,
    graph_summary,
    layout_metrics,
    node_order,
    propagation_path_readability,
)
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json
from src.viz import draw_layout


def load_config(path: str | Path) -> dict:
    with resolve_path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fmt_mean_std(mean: float, std: float) -> str:
    return f"{mean:.6g} +/- {std:.3g}"


def plot_loss(losses_by_seed: dict[int, list[float]], out_path: str | Path) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for seed, losses in losses_by_seed.items():
        plt.plot(np.arange(len(losses)), losses, alpha=0.75, label=f"seed {seed}")
    plt.xlabel("Epoch")
    plt.ylabel("Propagation stress loss")
    plt.title("M3 propagation-aware SGD convergence")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="M3: propagation-aware stress-SGD and PPR comparison.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed0 = int(cfg.get("seed", 42))
    set_seed(seed0)
    ensure_dirs(cfg["results_dir"], cfg["figures_dir"])
    m3_cfg = cfg["m3"]

    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    summary = graph_summary(G)
    print(f"[m3] graph n={summary['nodes']} m={summary['edges']}", flush=True)
    nodes = node_order(G)
    dist_path = resolve_path("results/m1_graph_distances.npy")
    if dist_path.exists():
        graph_dist = np.load(dist_path)
    else:
        graph_dist = graph_distance_matrix(G, nodes)
        np.save(dist_path, graph_dist)

    seeds = [int(seed) for seed in m3_cfg["seeds"]]
    cascades_path = "data/processed/m2_cascades.csv"
    activations_path = "data/processed/m2_cascade_activations.csv"
    pi_path = "data/processed/m2_pi_train_edges.csv"
    min_size = int(cfg["m2"]["min_ppr_cascade_size"])
    init_layout = str(m3_cfg.get("init_layout", "fr")).lower()

    rows = []
    losses_by_seed: dict[int, list[float]] = {}
    representative_pos = None
    for layout_name in ["FR", "FA2"]:
        for seed in seeds:
            pos = load_positions(f"results/m1_positions_{layout_name.lower()}_seed{seed}.csv")
            quality = layout_metrics(G, pos, graph_dist, k=int(m3_cfg["np_k"]), seed=seed)
            ppr = propagation_path_readability(pos, cascades_path, activations_path, min_size=min_size)
            rows.append(
                {
                    "layout": layout_name,
                    "seed": seed,
                    "time_s": np.nan,
                    **quality,
                    **ppr,
                }
            )

    for seed in seeds:
        print(f"[m3] propagation-aware seed={seed}", flush=True)
        init_pos = load_positions(f"results/m1_positions_{init_layout}_seed{seed}.csv")
        pos, losses, elapsed = propagation_aware_sgd_layout(
            G,
            pi_path,
            seed=seed,
            init_pos=init_pos,
            epochs=int(m3_cfg["epochs"]),
            learning_rate=float(m3_cfg["learning_rate"]),
            batch_size=int(m3_cfg["batch_size"]),
            epsilon=float(m3_cfg["epsilon"]),
            ell_clip_quantile=float(m3_cfg["ell_clip_quantile"]),
        )
        save_positions(f"results/m3_positions_propaware_seed{seed}.csv", pos)
        losses_by_seed[seed] = losses
        if seed == seeds[0]:
            representative_pos = pos
        quality = layout_metrics(G, pos, graph_dist, k=int(m3_cfg["np_k"]), seed=seed)
        ppr = propagation_path_readability(pos, cascades_path, activations_path, min_size=min_size)
        rows.append(
            {
                "layout": "PropAware",
                "seed": seed,
                "time_s": elapsed,
                **quality,
                **ppr,
                "final_loss": losses[-1],
                "initial_loss": losses[0],
            }
        )

    per_seed = pd.DataFrame(rows)
    per_seed_path = resolve_path("results/m3_metrics_per_seed.csv")
    per_seed.to_csv(per_seed_path, index=False)

    metric_cols = ["PPR", "stress", f"NP@{int(m3_cfg['np_k'])}", "time_s"]
    grouped = per_seed.groupby("layout")[metric_cols].agg(["mean", "std"])
    grouped.columns = ["_".join(col).strip("_") for col in grouped.columns]
    grouped = grouped.reset_index()
    summary_path = resolve_path("results/m3_metrics_summary.csv")
    grouped.to_csv(summary_path, index=False)

    plot_loss(losses_by_seed, "figures/m3_loss.png")
    if representative_pos is not None:
        draw_layout(G, representative_pos, "figures/m3_propaware.png", "M3 propagation-aware layout")

    prop_ppr = float(grouped.loc[grouped["layout"] == "PropAware", "PPR_mean"].iloc[0])
    fr_ppr = float(grouped.loc[grouped["layout"] == "FR", "PPR_mean"].iloc[0])
    fa2_ppr = float(grouped.loc[grouped["layout"] == "FA2", "PPR_mean"].iloc[0])
    loss_ok = all(losses[-1] < losses[0] for losses in losses_by_seed.values())
    gate_reasons = []
    if not loss_ok:
        gate_reasons.append("SGD loss did not decrease for every seed")
    if not (prop_ppr > fr_ppr and prop_ppr > fa2_ppr):
        gate_reasons.append("PropAware PPR is not higher than both FR and FA2")
    gate_pass = not gate_reasons

    result = {
        "gate": "PASS" if gate_pass else "FAIL",
        "gate_reasons": gate_reasons,
        "graph": summary,
        "seeds": seeds,
        "anti_circularity": {
            "pi_source": str(resolve_path(pi_path)),
            "ppr_source": str(resolve_path(activations_path)),
            "ppr_split": "holdout",
        },
        "per_seed_metrics": str(per_seed_path),
        "summary_metrics": str(summary_path),
        "figures": {
            "loss": str(resolve_path("figures/m3_loss.png")),
            "propaware": str(resolve_path("figures/m3_propaware.png")),
        },
    }
    write_json("results/m3_summary.json", result)

    table_lines = []
    for _, row in grouped.iterrows():
        table_lines.append(
            "| {layout} | {ppr} | {stress} | {npk} |".format(
                layout=row["layout"],
                ppr=fmt_mean_std(row["PPR_mean"], row["PPR_std"]),
                stress=fmt_mean_std(row["stress_mean"], row["stress_std"]),
                npk=fmt_mean_std(row[f"NP@{int(m3_cfg['np_k'])}_mean"], row[f"NP@{int(m3_cfg['np_k'])}_std"]),
            )
        )
    report = f"""
## M3 Report

M3 GATE: {'PASS' if gate_pass else 'FAIL'}
Reason: {'all M3 pass checks satisfied' if gate_pass else '; '.join(gate_reasons)}

Initialization: {init_layout.upper()} baseline coordinates, then short train-pi propagation-aware SGD fine-tuning.

Convergence curve: `figures/m3_loss.png`

| Layout | PPR | stress | NP@{int(m3_cfg['np_k'])} |
|---|---:|---:|---:|
{chr(10).join(table_lines)}

Propagation-aware layout: `figures/m3_propaware.png`
Metrics: `results/m3_metrics_per_seed.csv`, `results/m3_metrics_summary.csv`

Anti-circularity: layout uses only train pi_ij from `data/processed/m2_pi_train_edges.csv`; PPR uses only holdout cascades from `data/processed/m2_cascade_activations.csv`.
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
