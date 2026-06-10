from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import ttest_rel

from run_m36 import array_to_pos, make_term, train_fullbatch_terms
from src.data_io import higgs_paths
from src.layout import load_edge_csv, random_positions
from src.metrics import (
    graph_distance_matrix,
    neighborhood_preservation,
    node_order,
    normalized_stress,
    positions_array,
    propagation_path_readability,
)
from src.propagation import iter_activity_events, load_node_set
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json


def load_config(path: str | Path) -> dict:
    with resolve_path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fmt_mean_std(mean: float, std: float) -> str:
    return f"{mean:.6g} +/- {std:.3g}"


def load_train_events(activity_path: str | Path, node_set: set[int], cutoff: int, actions: set[str]) -> list[tuple[int, int, int, str]]:
    events = []
    for event in iter_activity_events(activity_path):
        if event.timestamp > cutoff:
            continue
        if event.action not in actions:
            continue
        if event.actor not in node_set or event.target not in node_set:
            continue
        events.append((event.actor, event.target, event.timestamp, event.action))
    return events


def build_cascades(events: list[tuple[int, int, int, str]], window_hours: int) -> dict[tuple[int, int], dict[int, int]]:
    window = window_hours * 3600
    cascades: dict[tuple[int, int], dict[int, int]] = {}
    for actor, target, timestamp, _action in events:
        window_id = timestamp // window
        key = (target, window_id)
        if key not in cascades:
            cascades[key] = {target: timestamp}
        if timestamp < cascades[key].get(target, timestamp):
            cascades[key][target] = timestamp
        current = cascades[key].get(actor)
        if current is None or timestamp < current:
            cascades[key][actor] = timestamp
    return cascades


def coactivation_pi(
    cascades: dict[tuple[int, int], dict[int, int]],
    *,
    time_decay: bool = False,
    tau_seconds: float = 6 * 3600 / 3,
) -> pd.DataFrame:
    scores: Counter[tuple[int, int]] = Counter()
    source_totals: Counter[int] = Counter()
    for _key, activations in cascades.items():
        ordered = sorted(activations.items(), key=lambda item: (item[1], item[0]))
        for a_idx, (source, t_source) in enumerate(ordered):
            for target, t_target in ordered[a_idx + 1 :]:
                if source == target or t_target < t_source:
                    continue
                if t_target == t_source and source != ordered[0][0]:
                    continue
                delay = max(0.0, float(t_target - t_source))
                score = math.exp(-delay / tau_seconds) if time_decay else 1.0
                scores[(source, target)] += score
                source_totals[source] += score
    rows = []
    for (source, target), score in scores.items():
        total = source_totals[source]
        if total <= 0:
            continue
        rows.append({"source": source, "target": target, "score": float(score), "pi": float(score / total)})
    return pd.DataFrame(rows)


def smooth_all_pairs_pi(
    base_pi: pd.DataFrame,
    nodes: list[int],
    degrees: dict[int, int],
) -> pd.DataFrame:
    observed: dict[tuple[int, int], float] = {}
    for row in base_pi.itertuples(index=False):
        u = int(row.source)
        v = int(row.target)
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        observed[key] = max(observed.get(key, 0.0), float(row.pi))
    max_degree = max(degrees.values())
    rows = []
    for idx, u in enumerate(nodes):
        du = degrees[u]
        for v in nodes[idx + 1 :]:
            key = (u, v)
            if key in observed:
                pi = observed[key]
                source, target = u, v
            else:
                dv = degrees[v]
                prior = 0.005 + 0.045 * math.sqrt((du + 1) * (dv + 1)) / (max_degree + 1)
                pi = min(0.05, prior)
                source, target = u, v
            rows.append({"source": source, "target": target, "score": pi, "pi": pi})
    return pd.DataFrame(rows)


def pi_to_term(pi_df: pd.DataFrame, node_to_idx: dict[int, int], graph_dist: np.ndarray, eps: float, clip_q: float) -> tuple[dict[str, Any], dict[str, float]]:
    src = []
    tgt = []
    pi_values = []
    for row in pi_df.itertuples(index=False):
        source = int(row.source)
        target = int(row.target)
        if source not in node_to_idx or target not in node_to_idx or source == target:
            continue
        i = node_to_idx[source]
        j = node_to_idx[target]
        if not np.isfinite(graph_dist[i, j]) or graph_dist[i, j] <= 0:
            continue
        src.append(i)
        tgt.append(j)
        pi_values.append(float(row.pi))
    src_arr = np.array(src, dtype=np.int64)
    tgt_arr = np.array(tgt, dtype=np.int64)
    pi_arr = np.array(pi_values, dtype=np.float32)
    unordered_pairs = {
        (min(int(i), int(j)), max(int(i), int(j)))
        for i, j in zip(src_arr.tolist(), tgt_arr.tolist())
    }
    ell_raw = 1.0 / (pi_arr + eps)
    ell_clip = float(np.quantile(ell_raw, clip_q))
    ell = np.minimum(ell_raw, ell_clip)
    ell = ell / np.median(ell)
    return make_term(src_arr, tgt_arr, ell, pi_arr, coef=1.0), {
        "directed_terms": int(len(pi_arr)),
        "unordered_pairs": int(len(unordered_pairs)),
        "pi_min": float(pi_arr.min()),
        "pi_median": float(np.median(pi_arr)),
        "pi_max": float(pi_arr.max()),
        "ell_max_to_median": float(ell_raw.max() / np.median(ell_raw)),
    }


def plot_coverage(coverage_df: pd.DataFrame, out_path: str | Path) -> None:
    out = resolve_path(out_path)
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = coverage_df["variant"].tolist()
    values = coverage_df["pair_coverage_pct"].tolist()
    ax.bar(labels, values, color="#2563eb", alpha=0.82)
    ax.axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.2, label="5% target")
    ax.set_ylabel("Pair coverage (%)")
    ax.set_title("M2 pi-upgrade coverage")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded M2 pi upgrades evaluated with fixed M3.6 A solver.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--reuse-metrics", action="store_true", help="Reuse existing per-seed metrics and only rebuild summaries/reports.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    ensure_dirs(cfg["results_dir"], cfg["figures_dir"])
    m36 = cfg["m36"]
    seeds = [int(seed) for seed in m36["seeds"]]
    lambdas = [0.1, 0.3]
    eps = float(m36["epsilon"])
    clip_q = float(m36["ell_clip_quantile"])
    epochs = int(m36["epochs"])
    lr = float(m36["learning_rate"])
    k = int(m36["np_k"])

    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    nodes = node_order(G)
    node_set = set(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    degrees = {int(node): int(deg) for node, deg in G.degree()}
    dist_path = resolve_path("results/m1_graph_distances.npy")
    if dist_path.exists():
        graph_dist = np.load(dist_path)
    else:
        graph_dist = graph_distance_matrix(G, nodes)
        np.save(dist_path, graph_dist)

    tri_i, tri_j = np.triu_indices(len(nodes), k=1)
    topo_d = graph_dist[tri_i, tri_j].astype(np.float32)
    topo_ell = topo_d / float(np.median(topo_d))
    topo_w = 1.0 / np.square(topo_d)
    topo_term = make_term(tri_i, tri_j, topo_ell, topo_w, coef=1.0)
    total_pairs = len(nodes) * (len(nodes) - 1) // 2

    with resolve_path("results/m2_summary.json").open("r", encoding="utf-8") as fh:
        m2_summary = json.load(fh)
    cutoff = int(m2_summary["cutoff"])
    activity_path = higgs_paths(cfg["raw_dir"])["activity"]
    rt_events = load_train_events(activity_path, node_set, cutoff, {"RT"})
    all_layer_events = load_train_events(activity_path, node_set, cutoff, {"RT", "RE", "MT"})

    variants: dict[str, pd.DataFrame] = {}
    coverage_extra: dict[str, dict[str, Any]] = {}

    for window in [12, 24]:
        cascades = build_cascades(rt_events, window)
        pi = coactivation_pi(cascades, time_decay=False)
        name = f"window_{window}h"
        variants[name] = pi
        coverage_extra[name] = {"cascade_count": len(cascades), "event_count": len(rt_events)}

    cascades_multi = build_cascades(all_layer_events, 6)
    variants["multilayer_6h"] = coactivation_pi(cascades_multi, time_decay=False)
    coverage_extra["multilayer_6h"] = {"cascade_count": len(cascades_multi), "event_count": len(all_layer_events)}

    cascades_6h = build_cascades(rt_events, 6)
    base_6h = coactivation_pi(cascades_6h, time_decay=False)
    variants["smoothed_prior_allpairs"] = smooth_all_pairs_pi(base_6h, nodes, degrees)
    coverage_extra["smoothed_prior_allpairs"] = {"cascade_count": len(cascades_6h), "event_count": len(rt_events)}

    variants["time_decay_6h"] = coactivation_pi(cascades_6h, time_decay=True, tau_seconds=6 * 3600 / 3)
    coverage_extra["time_decay_6h"] = {"cascade_count": len(cascades_6h), "event_count": len(rt_events)}

    term_by_variant = {}
    coverage_rows = []
    for name, pi_df in variants.items():
        pi_path = resolve_path(f"results/m2upgrade_pi_{name}.csv")
        if len(pi_df) <= 200_000:
            pi_df.to_csv(pi_path, index=False)
        term, stats = pi_to_term(pi_df, node_to_idx, graph_dist, eps, clip_q)
        term_by_variant[name] = term
        unique_pairs = stats["unordered_pairs"]
        coverage_rows.append(
            {
                "variant": name,
                "pairs": unique_pairs,
                "pair_coverage_pct": 100 * unique_pairs / total_pairs,
                "directed_terms": stats["directed_terms"],
                "directed_term_ratio_pct": 100 * stats["directed_terms"] / total_pairs,
                **coverage_extra[name],
                **stats,
            }
        )
    coverage_df = pd.DataFrame(coverage_rows)
    coverage_path = resolve_path("results/m2upgrade_coverage.csv")
    coverage_df.to_csv(coverage_path, index=False)
    plot_coverage(coverage_df, "figures/m2upgrade_coverage.png")

    topo_metrics = pd.read_csv(resolve_path("results/m36_metrics_per_seed.csv"))
    topo_seed = topo_metrics[topo_metrics["config"] == "TopoFull"][["seed", "PPR", "stress", f"NP@{k}"]].copy()

    per_seed_path = resolve_path("results/m2upgrade_metrics_per_seed.csv")
    rows = []
    cascades_path = "data/processed/m2_cascades.csv"
    activations_path = "data/processed/m2_cascade_activations.csv"
    min_size = int(cfg["m2"]["min_ppr_cascade_size"])
    if args.reuse_metrics:
        per_seed = pd.read_csv(per_seed_path)
    else:
        for name, term in term_by_variant.items():
            for lam in lambdas:
                config_name = f"{name}_lam{lam}"
                for seed in seeds:
                    print(f"[m2-upgrade] variant={name} lambda={lam} seed={seed}", flush=True)
                    init_pos = random_positions(G, seed)
                    init = positions_array(nodes, init_pos).astype(np.float32)
                    X, losses, elapsed = train_fullbatch_terms(init, [topo_term, {**term, "coef": float(lam)}], seed=seed, epochs=epochs, learning_rate=lr)
                    # array_to_pos normalizes coordinates for metric comparability.
                    pos = array_to_pos(nodes, X)
                    Xn = positions_array(nodes, pos)
                    ppr = propagation_path_readability(pos, cascades_path, activations_path, min_size=min_size)
                    rows.append(
                        {
                            "variant": name,
                            "lambda": lam,
                            "config": config_name,
                            "seed": seed,
                            "time_s": elapsed,
                            "initial_loss": losses[0],
                            "final_loss": losses[-1],
                            "PPR": ppr["PPR"],
                            "stress": normalized_stress(Xn, graph_dist),
                            f"NP@{k}": neighborhood_preservation(Xn, graph_dist, k=k),
                        }
                    )

        per_seed = pd.DataFrame(rows)
        per_seed.to_csv(per_seed_path, index=False)

    summary = per_seed.groupby(["variant", "lambda", "config"])[["PPR", "stress", f"NP@{k}"]].agg(["mean", "std"])
    summary.columns = ["_".join(col).strip("_") for col in summary.columns]
    summary = summary.reset_index()
    summary_path = resolve_path("results/m2upgrade_metrics_summary.csv")
    summary.to_csv(summary_path, index=False)

    paired_rows = []
    topo_stress = float(topo_seed["stress"].mean())
    for config_name, group in per_seed.groupby("config"):
        paired = group[["seed", "PPR"]].merge(topo_seed[["seed", "PPR"]], on="seed", suffixes=("_config", "_topo"))
        paired["diff"] = paired["PPR_config"] - paired["PPR_topo"]
        test = ttest_rel(paired["PPR_config"], paired["PPR_topo"], alternative="greater")
        stress_mean = float(group["stress"].mean())
        variant = str(group["variant"].iloc[0])
        lam = float(group["lambda"].iloc[0])
        paired_rows.append(
            {
                "variant": variant,
                "lambda": lam,
                "config": config_name,
                "coverage_pct": float(coverage_df.loc[coverage_df["variant"] == variant, "pair_coverage_pct"].iloc[0]),
                "mean_diff": float(paired["diff"].mean()),
                "pvalue_greater": float(test.pvalue),
                "stress_mean": stress_mean,
                "stress_ratio_vs_topo": stress_mean / topo_stress,
                "healthy_stress": bool(stress_mean <= topo_stress * 1.5),
                "significant_ppr_gain": bool((paired["diff"].mean() > 0) and (float(test.pvalue) < 0.05)),
            }
        )
    paired_df = pd.DataFrame(paired_rows)
    paired_path = resolve_path("results/m2upgrade_paired_vs_topo.csv")
    paired_df.to_csv(paired_path, index=False)

    winners = paired_df[paired_df["healthy_stress"] & paired_df["significant_ppr_gain"]]
    gate_pass = not winners.empty
    best_row = paired_df.sort_values(["coverage_pct", "mean_diff"], ascending=[False, False]).iloc[0].to_dict()
    result = {
        "gate": "PASS" if gate_pass else "FAIL",
        "gate_reasons": [] if gate_pass else ["no pi upgrade produced both healthy stress and significant PPR gain over TopoFull"],
        "coverage": str(coverage_path),
        "metrics": str(summary_path),
        "paired": str(paired_path),
        "best_by_coverage": best_row,
        "coverage_target_pct": 5.0,
        "figure_coverage": str(resolve_path("figures/m2upgrade_coverage.png")),
    }
    write_json("results/m2upgrade_summary.json", result)

    table_lines = []
    for _, row in paired_df.sort_values(["variant", "lambda"]).iterrows():
        table_lines.append(
            "| {variant} | {lam:g} | {cov:.3f}% | {diff:.6g} | {p:.6g} | {stress:.6g} | {healthy} |".format(
                variant=row["variant"],
                lam=row["lambda"],
                cov=row["coverage_pct"],
                diff=row["mean_diff"],
                p=row["pvalue_greater"],
                stress=row["stress_mean"],
                healthy=row["healthy_stress"],
            )
        )
    coverage_lines = []
    for _, row in coverage_df.sort_values("variant").iterrows():
        coverage_lines.append(
            f"- {row['variant']}: unordered_pairs={int(row['pairs']):,}, coverage={row['pair_coverage_pct']:.3f}%, directed_terms={int(row['directed_terms']):,}, cascades={int(row['cascade_count']):,}, events={int(row['event_count']):,}"
        )
    conclusion = (
        "At least one upgraded pi variant clears the fixed A-solver gate."
        if gate_pass
        else "Coverage can be raised, but PPR still does not beat TopoFull significantly; accept this as a negative result unless M2 pi is redefined more substantially."
    )
    report = f"""
## M2 Pi Upgrade Report

M2-UPGRADE GATE: {'PASS' if gate_pass else 'FAIL'}
Reason: {'all pi-upgrade pass checks satisfied' if gate_pass else '; '.join(result['gate_reasons'])}

Coverage:
{chr(10).join(coverage_lines)}
Coverage figure: `figures/m2upgrade_coverage.png`

Fixed solver: M3.6 A objective = TopoFull + lambda * propagation term, lambda in {{0.1, 0.3}}. TopoFull baseline and PPR holdout are unchanged; pi uses train side only.

| Variant | lambda | unordered coverage | mean PPR diff vs TopoFull | paired p | stress | stress healthy |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(table_lines)}

Conclusion: {conclusion}
"""
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
