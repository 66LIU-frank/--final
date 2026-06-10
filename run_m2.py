from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data_io import higgs_paths
from src.propagation import (
    activity_overview,
    build_rt_cascades,
    cascades_to_frames,
    estimate_pi_from_train_rt,
    load_graph_from_edge_csv,
    load_node_set,
    pi_coverage,
    time_cutoff,
)
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json


def load_config(path: str | Path) -> dict:
    with resolve_path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def save_pi_hist(pi_df: pd.DataFrame, out_path: str | Path) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(pi_df["pi"], bins=50, color="#3b82f6", alpha=0.82)
    plt.xlabel("pi_ij")
    plt.ylabel("Count")
    plt.title("M2 training propagation strength distribution")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close()


def save_cascade_size_plot(cascade_df: pd.DataFrame, out_path: str | Path) -> None:
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for split, color in [("train", "#16a34a"), ("holdout", "#ef4444")]:
        sizes = cascade_df.loc[cascade_df["split"] == split, "size"]
        if sizes.empty:
            continue
        values, counts = np.unique(sizes.to_numpy(), return_counts=True)
        plt.loglog(values, counts, marker="o", linestyle="none", alpha=0.72, label=split, color=color)
    plt.xlabel("Cascade size")
    plt.ylabel("Count")
    plt.title("M2 RT window-cascade size distribution")
    plt.grid(True, which="both", ls=":", lw=0.5, alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="M2: time split, RT cascades, and train-only pi estimation.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    ensure_dirs(cfg["processed_dir"], cfg["results_dir"], cfg["figures_dir"])
    m2_cfg = cfg["m2"]

    paths = higgs_paths(cfg["raw_dir"])
    activity_path = paths["activity"]
    node_path = resolve_path("data/processed/m1_subgraph_2000_nodes.csv")
    edge_path = resolve_path("data/processed/m1_subgraph_2000_edges.csv")
    node_set = load_node_set(node_path)
    G = load_graph_from_edge_csv(edge_path)

    print("[m2] reading activity overview", flush=True)
    overview = activity_overview(activity_path)
    cutoff = time_cutoff(overview["timestamps"], float(m2_cfg["cutoff_quantile"]))
    window_seconds = int(m2_cfg["cascade_window_hours"]) * 3600
    print(f"[m2] cutoff={cutoff}, window_seconds={window_seconds}", flush=True)

    cascades, cascade_meta = build_rt_cascades(activity_path, node_set, cutoff=cutoff, window_seconds=window_seconds)
    cascade_df, activation_df = cascades_to_frames(cascades)
    pi_df = estimate_pi_from_train_rt(activity_path, node_set, cutoff)
    coverage = pi_coverage(pi_df, G)

    cascade_path = resolve_path("data/processed/m2_cascades.csv")
    activation_path = resolve_path("data/processed/m2_cascade_activations.csv")
    pi_path = resolve_path("data/processed/m2_pi_train_edges.csv")
    cascade_df.to_csv(cascade_path, index=False)
    activation_df.to_csv(activation_path, index=False)
    pi_df.to_csv(pi_path, index=False)

    save_pi_hist(pi_df, "figures/m2_pi_hist.png")
    save_cascade_size_plot(cascade_df, "figures/m2_cascade_size.png")

    min_size = int(m2_cfg["min_ppr_cascade_size"])
    train_df = cascade_df[cascade_df["split"] == "train"]
    holdout_df = cascade_df[cascade_df["split"] == "holdout"]
    train_range = cascade_meta["split_ranges"]["train"]
    holdout_range = cascade_meta["split_ranges"]["holdout"]
    time_disjoint = train_range["max_ts"] <= cutoff < holdout_range["min_ts"]
    pi_values = pi_df["pi"].to_numpy()
    pi_nontrivial = len(pi_values) > 0 and np.unique(np.round(pi_values, 12)).size > 1
    holdout_eval_count = int((holdout_df["size"] >= min_size).sum())
    gate_reasons = []
    if not time_disjoint:
        gate_reasons.append("train/holdout time ranges overlap")
    if not pi_nontrivial:
        gate_reasons.append("pi_ij distribution is empty or constant")
    if coverage["covered_undirected_edge_ratio"] <= 0.05:
        gate_reasons.append("pi_ij covers <=5% of subgraph edges")
    if holdout_eval_count < 10:
        gate_reasons.append("too few holdout cascades with size >= min_ppr_cascade_size")
    gate_pass = not gate_reasons

    pi_stats = {
        "mean": float(pi_df["pi"].mean()),
        "median": float(pi_df["pi"].median()),
        "min": float(pi_df["pi"].min()),
        "max": float(pi_df["pi"].max()),
        "std": float(pi_df["pi"].std(ddof=1)),
    }
    cascade_counts = {
        "total": int(len(cascade_df)),
        "train": int(len(train_df)),
        "holdout": int(len(holdout_df)),
        "train_size_ge_min": int((train_df["size"] >= min_size).sum()),
        "holdout_size_ge_min": holdout_eval_count,
    }
    summary = {
        "gate": "PASS" if gate_pass else "FAIL",
        "gate_reasons": gate_reasons,
        "activity": {
            "events": overview["events"],
            "actions": overview["actions"],
            "min_ts": overview["min_ts"],
            "max_ts": overview["max_ts"],
        },
        "subgraph_nodes": len(node_set),
        "subgraph_edges": G.number_of_edges(),
        "cutoff_quantile": float(m2_cfg["cutoff_quantile"]),
        "cutoff": int(cutoff),
        "window_hours": int(m2_cfg["cascade_window_hours"]),
        "time_ranges": cascade_meta["split_ranges"],
        "filtered_actions": cascade_meta["filtered_actions"],
        "cascade_counts": cascade_counts,
        "pi_stats": pi_stats,
        "pi_coverage": coverage,
        "files": {
            "cascades": str(cascade_path),
            "activations": str(activation_path),
            "pi": str(pi_path),
            "pi_hist": str(resolve_path("figures/m2_pi_hist.png")),
            "cascade_size": str(resolve_path("figures/m2_cascade_size.png")),
        },
    }
    write_json("results/m2_summary.json", summary)

    report = f"""
## M2 Report

M2 GATE: {'PASS' if gate_pass else 'FAIL'}
Reason: {'all M2 pass checks satisfied' if gate_pass else '; '.join(gate_reasons)}

Cascade definition: RT time-window cascades on the 2,000-node M1 subgraph. In an RT event, `actor retweeted target`, so information flow is `target -> actor`. Window size = {int(m2_cfg['cascade_window_hours'])}h.

Cascade counts: total={cascade_counts['total']:,}, train={cascade_counts['train']:,}, holdout={cascade_counts['holdout']:,}
Time range: train[{train_range['min_ts']}, {train_range['max_ts']}], cutoff={cutoff}, holdout[{holdout_range['min_ts']}, {holdout_range['max_ts']}]  (non-overlap={time_disjoint})

pi_ij: nonzero directed pairs={coverage['nonzero_directed_pairs']:,}, directed-edge ratio={coverage['directed_edge_ratio']:.2%}, covered undirected edges={coverage['covered_undirected_edge_ratio']:.2%}, mean/median={pi_stats['mean']:.6g}/{pi_stats['median']:.6g}
pi histogram: `figures/m2_pi_hist.png`

Holdout cascades usable for PPR (size >= {min_size}) = {holdout_eval_count:,}
Cascade size figure: `figures/m2_cascade_size.png`

Anti-circularity: pi_ij is estimated only from train RT events. Holdout cascades are saved separately for M3 PPR and are not used in pi estimation.
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
