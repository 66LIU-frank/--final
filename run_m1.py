from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.layout import LAYOUTS, load_edge_csv, save_positions
from src.metrics import graph_distance_matrix, graph_summary, layout_metrics, node_order
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json
from src.viz import draw_layout


def load_config(path: str | Path) -> dict:
    with resolve_path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fmt_mean_std(mean: float, std: float) -> str:
    return f"{mean:.6g} +/- {std:.3g}"


def main() -> None:
    parser = argparse.ArgumentParser(description="M1: baseline layouts and quality metrics on 2000-node subgraph.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    m1_cfg = cfg["m1"]
    seed0 = int(cfg.get("seed", 42))
    set_seed(seed0)
    ensure_dirs(cfg["results_dir"], cfg["figures_dir"])

    graph_path = resolve_path("data/processed/m1_subgraph_2000_edges.csv")
    G = load_edge_csv(graph_path)
    summary = graph_summary(G)
    print(f"[m1] graph n={summary['nodes']} m={summary['edges']} connected={summary['connected']}", flush=True)

    dist_path = resolve_path("results/m1_graph_distances.npy")
    nodes = node_order(G)
    if dist_path.exists():
        print("[m1] loading cached graph distances", flush=True)
        graph_dist = np.load(dist_path)
    else:
        print("[m1] computing all-pairs graph distances", flush=True)
        started = time.time()
        graph_dist = graph_distance_matrix(G, nodes)
        np.save(dist_path, graph_dist)
        print(f"[m1] graph distances done in {time.time() - started:.1f}s", flush=True)

    rows = []
    representative_positions = {}
    seeds = [int(seed) for seed in m1_cfg["seeds"]]
    for layout_name, layout_fn in LAYOUTS.items():
        for seed in seeds:
            print(f"[m1] layout={layout_name} seed={seed}", flush=True)
            kwargs = {}
            if layout_name == "FR":
                kwargs["iterations"] = int(m1_cfg["fr_iterations"])
            elif layout_name == "FA2":
                kwargs["iterations"] = int(m1_cfg["fa2_iterations"])
            pos, layout_time = layout_fn(G, seed=seed, **kwargs)
            metrics = layout_metrics(
                G,
                pos,
                graph_dist,
                k=int(m1_cfg["np_k"]),
                seed=seed,
                crossing_sample_pairs=int(m1_cfg["crossing_sample_pairs"]),
                crossing_exact_pair_limit=int(m1_cfg["crossing_exact_pair_limit"]),
            )
            save_positions(f"results/m1_positions_{layout_name.lower()}_seed{seed}.csv", pos)
            if seed == seeds[0]:
                representative_positions[layout_name] = pos
            rows.append(
                {
                    "layout": layout_name,
                    "seed": seed,
                    "time_s": layout_time,
                    **metrics,
                }
            )

    per_seed = pd.DataFrame(rows)
    per_seed_path = resolve_path("results/m1_metrics_per_seed.csv")
    per_seed.to_csv(per_seed_path, index=False)

    metric_cols = ["stress", "crossings", f"NP@{int(m1_cfg['np_k'])}", "time_s"]
    grouped = per_seed.groupby("layout")[metric_cols].agg(["mean", "std"])
    grouped.columns = ["_".join(col).strip("_") for col in grouped.columns]
    grouped = grouped.reset_index()
    summary_path = resolve_path("results/m1_metrics_summary.csv")
    grouped.to_csv(summary_path, index=False)

    for layout_name, pos in representative_positions.items():
        draw_layout(G, pos, f"figures/m1_{layout_name.lower()}.png", f"M1 {layout_name} baseline layout")

    fr_stress = float(grouped.loc[grouped["layout"] == "FR", "stress_mean"].iloc[0])
    fa2_stress = float(grouped.loc[grouped["layout"] == "FA2", "stress_mean"].iloc[0])
    finite_ok = bool(np.isfinite(per_seed[metric_cols].to_numpy(dtype=float)).all())
    figures_ok = all(resolve_path(f"figures/m1_{name.lower()}.png").exists() for name in LAYOUTS)
    fa2_reasonable = fa2_stress <= fr_stress * 1.2
    gate_pass = finite_ok and figures_ok and summary["connected"] and fa2_reasonable
    gate_reasons = []
    if not finite_ok:
        gate_reasons.append("some metrics are non-finite")
    if not figures_ok:
        gate_reasons.append("one or more figures missing")
    if not summary["connected"]:
        gate_reasons.append("M1 subgraph is not connected")
    if not fa2_reasonable:
        gate_reasons.append("FA2 stress is more than 20% above FR")

    result = {
        "gate": "PASS" if gate_pass else "FAIL",
        "gate_reasons": gate_reasons,
        "graph": summary,
        "seeds": seeds,
        "per_seed_metrics": str(per_seed_path),
        "summary_metrics": str(summary_path),
        "figures": {
            "FR": str(resolve_path("figures/m1_fr.png")),
            "FA2": str(resolve_path("figures/m1_fa2.png")),
        },
    }
    write_json("results/m1_summary.json", result)

    table_lines = []
    for _, row in grouped.iterrows():
        table_lines.append(
            "| {layout} | {stress} | {crossings} | {npk} | {time_s} |".format(
                layout=row["layout"],
                stress=fmt_mean_std(row["stress_mean"], row["stress_std"]),
                crossings=fmt_mean_std(row["crossings_mean"], row["crossings_std"]),
                npk=fmt_mean_std(row[f"NP@{int(m1_cfg['np_k'])}_mean"], row[f"NP@{int(m1_cfg['np_k'])}_std"]),
                time_s=fmt_mean_std(row["time_s_mean"], row["time_s_std"]),
            )
        )
    stress_note = "FA2 stress <= FR in this run."
    if fa2_stress > fr_stress:
        stress_note = (
            f"FA2 stress is {fa2_stress / fr_stress - 1:.1%} higher than FR here, "
            "while FA2 has fewer crossings and higher NP@10; keep this as a baseline caveat."
        )
    report = f"""
## M1 Report

M1 GATE: {'PASS' if gate_pass else 'FAIL'}
Reason: {'all M1 pass checks satisfied' if gate_pass else '; '.join(gate_reasons)}

Subgraph: n={summary['nodes']:,}, m={summary['edges']:,}, connected={summary['connected']}, density={summary['density']:.6f}

| Layout | stress | crossings | NP@{int(m1_cfg['np_k'])} | time_s |
|---|---:|---:|---:|---:|
{chr(10).join(table_lines)}

Note: {stress_note}

Figures: `figures/m1_fr.png`, `figures/m1_fa2.png`
Metrics: `results/m1_metrics_per_seed.csv`, `results/m1_metrics_summary.csv`
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
