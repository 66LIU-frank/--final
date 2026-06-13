from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from src.layout import load_edge_csv, load_positions
from src.utils import ensure_dirs, resolve_path, set_seed, write_json


SEED = 42
MIN_CASCADE_SIZE = 5
PREFIX_RATIOS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SEEDS = [42, 43, 44]
LAYOUT_SPECS = {
    "FR": "results/m1_positions_fr_seed{seed}.csv",
    "FA2": "results/m1_positions_fa2_seed{seed}.csv",
    "PropAware": "results/m3_positions_propaware_seed{seed}.csv",
}

BLUE = "#2563eb"
GREEN = "#16a34a"
ORANGE = "#f97316"
PURPLE = "#7c3aed"
RED = "#dc2626"
SLATE = "#334155"
GRID = "#e2e8f0"
M9_REPORT_MARKER = "## M9 Interpretability Enhancement Report"


def replace_m9_report(text: str, path: str | Path = "REPORT.md") -> None:
    report_path = resolve_path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    new_section = text.strip() + "\n"
    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8").rstrip()
        prefix = existing.split(M9_REPORT_MARKER, 1)[0].rstrip()
        if prefix:
            report_path.write_text(prefix + "\n\n" + new_section + "\n", encoding="utf-8")
            return
    report_path.write_text(new_section + "\n", encoding="utf-8")


def load_holdout_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cascades = pd.read_csv(resolve_path("data/processed/m2_cascades.csv"))
    activations = pd.read_csv(resolve_path("data/processed/m2_cascade_activations.csv"))
    holdout = cascades[cascades["split"] == "holdout"].copy()
    holdout_activations = activations[activations["cascade_id"].isin(set(holdout["cascade_id"]))].copy()
    usable = holdout[holdout["size"] >= MIN_CASCADE_SIZE].copy()
    usable_activations = holdout_activations[holdout_activations["cascade_id"].isin(set(usable["cascade_id"]))].copy()
    return holdout, holdout_activations, usable, usable_activations


def prefix_ppr_for_layout(pos: dict[int, np.ndarray], activations: pd.DataFrame, ratio: float) -> tuple[float, float, int]:
    scores: list[float] = []
    for _cascade_id, group in activations.groupby("cascade_id"):
        group = group.sort_values(["activation_time", "node_id"])
        take = max(3, int(np.ceil(ratio * len(group))))
        prefix = group.iloc[: min(take, len(group))]
        root = int(prefix["root"].iloc[0])
        if root not in pos:
            continue
        rows = []
        for row in prefix.itertuples(index=False):
            node = int(row.node_id)
            if node in pos:
                rows.append((node, float(row.activation_time)))
        if len(rows) < 3:
            continue
        root_xy = pos[root]
        distances = np.array([np.linalg.norm(pos[node] - root_xy) for node, _ts in rows], dtype=float)
        times = np.array([ts for _node, ts in rows], dtype=float)
        if np.unique(distances).size < 2 or np.unique(times).size < 2:
            continue
        score = spearmanr(distances, times).statistic
        if np.isfinite(score):
            scores.append(float(score))
    if not scores:
        return float("nan"), float("nan"), 0
    return float(np.mean(scores)), float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0, len(scores)


def build_prefix_curves(activations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for layout, template in LAYOUT_SPECS.items():
        for seed in SEEDS:
            pos = load_positions(template.format(seed=seed))
            for ratio in PREFIX_RATIOS:
                ppr, cascade_std, cascades = prefix_ppr_for_layout(pos, activations, ratio)
                rows.append(
                    {
                        "layout": layout,
                        "seed": seed,
                        "prefix_ratio": ratio,
                        "PPR": ppr,
                        "cascade_std": cascade_std,
                        "cascades": cascades,
                    }
                )
    return pd.DataFrame(rows)


def draw_prefix_curve(prefix_df: pd.DataFrame, out_path: str | Path) -> pd.DataFrame:
    out = resolve_path(out_path)
    agg = prefix_df.groupby(["layout", "prefix_ratio"])["PPR"].agg(["mean", "std"]).reset_index()
    final = agg[agg["prefix_ratio"] == 1.0].set_index("layout")["mean"].to_dict()
    agg["abs_gap_to_full"] = agg.apply(lambda row: abs(row["mean"] - final[row["layout"]]), axis=1)
    styles = {
        "PropAware": {"color": BLUE, "marker": "o", "lw": 2.8},
        "FA2": {"color": ORANGE, "marker": "s", "lw": 2.2},
        "FR": {"color": SLATE, "marker": "^", "lw": 2.2},
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), facecolor="white")
    for layout in ["PropAware", "FA2", "FR"]:
        group = agg[agg["layout"] == layout].sort_values("prefix_ratio")
        x = group["prefix_ratio"].to_numpy(dtype=float) * 100
        y = group["mean"].to_numpy(dtype=float)
        sd = group["std"].fillna(0).to_numpy(dtype=float)
        style = styles[layout]
        axes[0].plot(x, y, color=style["color"], marker=style["marker"], lw=style["lw"], markersize=5, label=layout)
        axes[0].fill_between(x, y - sd, y + sd, color=style["color"], alpha=0.12, linewidth=0)
        axes[1].plot(
            x,
            group["abs_gap_to_full"].to_numpy(dtype=float),
            color=style["color"],
            marker=style["marker"],
            lw=style["lw"],
            markersize=5,
            label=layout,
        )

    axes[0].set_title("PPR under partial cascade observation", fontsize=13, pad=10)
    axes[0].set_xlabel("Observed cascade prefix")
    axes[0].set_ylabel("PPR Spearman correlation")
    axes[0].set_ylim(0.32, 0.52)
    axes[0].legend(frameon=True, framealpha=0.96)

    axes[1].set_title("Distance to full-cascade PPR", fontsize=13, pad=10)
    axes[1].set_xlabel("Observed cascade prefix")
    axes[1].set_ylabel("|PPR(prefix) - PPR(full)|")
    axes[1].set_ylim(bottom=0)

    for ax in axes:
        ax.grid(True, color=GRID, linewidth=0.75)
        ax.set_xticks([40, 50, 60, 70, 80, 90, 100])
        ax.set_xticklabels([f"{int(t)}%" for t in [40, 50, 60, 70, 80, 90, 100]])
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    fig.suptitle("Prefix sensitivity of the propagation-path readability metric", fontsize=15, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return agg


def segment_holdout(cascades: pd.DataFrame, activations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cascades = cascades.copy()
    cascades["segment"] = pd.qcut(cascades["first_activation_ts"], 3, labels=["Early", "Middle", "Late"])
    segment_map = dict(zip(cascades["cascade_id"], cascades["segment"]))
    activations = activations.copy()
    activations["segment"] = activations["cascade_id"].map(segment_map)
    return cascades, activations


def top_nodes_by_segment(activations: pd.DataFrame, m4_nodes: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    meta = m4_nodes.set_index("node_id")[["community", "degree", "pagerank", "centrality"]].to_dict("index")
    rows = []
    for segment, group in activations.groupby("segment", observed=True):
        counts = group[group["is_root"] == 0]["node_id"].astype(int).value_counts().head(top_k)
        for rank, (node, count) in enumerate(counts.items(), start=1):
            node_meta = meta.get(int(node), {})
            rows.append(
                {
                    "segment": str(segment),
                    "rank": rank,
                    "node_id": int(node),
                    "activation_count": int(count),
                    "community": int(node_meta.get("community", -1)),
                    "degree": int(node_meta.get("degree", 0)),
                    "pagerank": float(node_meta.get("pagerank", 0.0)),
                    "centrality": float(node_meta.get("centrality", 0.0)),
                }
            )
    return pd.DataFrame(rows)


def jaccard_between_segments(top_nodes: pd.DataFrame, top_k: int = 10) -> dict[str, float]:
    sets = {
        segment: set(group.sort_values("rank").head(top_k)["node_id"].astype(int))
        for segment, group in top_nodes.groupby("segment")
    }
    out = {}
    for a, b in [("Early", "Middle"), ("Middle", "Late"), ("Early", "Late")]:
        union = sets[a] | sets[b]
        out[f"{a}_vs_{b}"] = len(sets[a] & sets[b]) / len(union) if union else float("nan")
    out["all_three_overlap"] = float(len(sets["Early"] & sets["Middle"] & sets["Late"]))
    return out


def draw_temporal_shift(
    G,
    pos: dict[int, np.ndarray],
    activations: pd.DataFrame,
    top_nodes: pd.DataFrame,
    out_path: str | Path,
) -> None:
    out = resolve_path(out_path)
    nodes = sorted(int(node) for node in G.nodes())
    coords = np.array([pos[node] for node in nodes], dtype=float)
    node_index = {node: idx for idx, node in enumerate(nodes)}
    degree = np.array([G.degree(node) for node in nodes], dtype=float)
    base_sizes = 6 + 34 * np.sqrt(degree / max(float(degree.max()), 1.0))
    segments = [(coords[node_index[int(u)]], coords[node_index[int(v)]]) for u, v in G.edges()]
    seg_colors = {"Early": BLUE, "Middle": ORANGE, "Late": PURPLE}

    fig = plt.figure(figsize=(16.6, 6.1), facecolor="white")
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.7], wspace=0.04)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    side_ax = fig.add_subplot(grid[0, 3])

    global_count = activations[activations["is_root"] == 0]["node_id"].value_counts()
    max_count = max(float(global_count.max()), 1.0)
    for ax, segment in zip(axes, ["Early", "Middle", "Late"]):
        counts = (
            activations[(activations["segment"] == segment) & (activations["is_root"] == 0)]["node_id"]
            .astype(int)
            .value_counts()
        )
        node_counts = np.array([counts.get(node, 0) for node in nodes], dtype=float)
        active = node_counts > 0
        colors = np.full((len(nodes), 4), matplotlib.colors.to_rgba("#cbd5e1", alpha=0.24))
        colors[active] = matplotlib.colors.to_rgba(seg_colors[segment], alpha=0.22)
        sizes = base_sizes + 190 * np.sqrt(node_counts / max_count)
        ax.add_collection(LineCollection(segments, colors="#94a3b8", linewidths=0.15, alpha=0.08, zorder=1))
        ax.scatter(coords[:, 0], coords[:, 1], s=sizes, c=colors, edgecolors="none", zorder=2)

        seg_top = top_nodes[top_nodes["segment"] == segment].sort_values("rank").head(5)
        for row in seg_top.itertuples(index=False):
            xy = pos[int(row.node_id)]
            ax.scatter([xy[0]], [xy[1]], s=190, c=seg_colors[segment], edgecolors="white", linewidths=0.75, zorder=4)
            ax.text(
                xy[0],
                xy[1],
                str(int(row.node_id)),
                fontsize=7.5,
                color="#0f172a",
                ha="center",
                va="center",
                zorder=5,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": seg_colors[segment], "linewidth": 0.65, "alpha": 0.94},
            )
        ax.set_title(f"{segment} holdout window", fontsize=12, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        for spine in ax.spines.values():
            spine.set_visible(False)

    side_ax.axis("off")
    side_ax.set_title("Top active non-root nodes", loc="left", fontsize=12, pad=8)
    y = 0.94
    for segment in ["Early", "Middle", "Late"]:
        side_ax.text(0.0, y, segment, color=seg_colors[segment], fontsize=11.5, fontweight="bold", transform=side_ax.transAxes)
        y -= 0.055
        seg_top = top_nodes[top_nodes["segment"] == segment].sort_values("rank").head(5)
        for row in seg_top.itertuples(index=False):
            label = f"{int(row.rank)}. {int(row.node_id)}  c={int(row.activation_count)}  C{int(row.community)}"
            side_ax.text(0.0, y, label, color="#0f172a", fontsize=9.2, transform=side_ax.transAxes)
            y -= 0.045
        y -= 0.035

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor="white", markersize=8, label=label)
        for label, color in seg_colors.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, framealpha=0.96, bbox_to_anchor=(0.42, -0.005))
    fig.suptitle("Temporal drift of key diffusion nodes in the holdout period", fontsize=15, y=1.015)
    fig.text(0.02, 0.02, "Node size increases with non-root activation frequency within each time segment.", fontsize=9.2, color=SLATE)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    ensure_dirs("figures", "results")
    holdout_cascades, holdout_activations, ppr_cascades, ppr_activations = load_holdout_data()

    prefix_df = build_prefix_curves(ppr_activations)
    prefix_df.to_csv(resolve_path("results/m9_ppr_prefix_curves.csv"), index=False)
    prefix_agg = draw_prefix_curve(prefix_df, "figures/m9_ppr_prefix_curve.png")
    prefix_agg.to_csv(resolve_path("results/m9_ppr_prefix_summary.csv"), index=False)

    G = load_edge_csv("data/processed/m1_subgraph_2000_edges.csv")
    pos = load_positions("results/m3_positions_propaware_seed42.csv")
    m4_nodes = pd.read_csv(resolve_path("results/m4_nodes.csv"))
    segmented_cascades, segmented_activations = segment_holdout(holdout_cascades, holdout_activations)
    top_nodes = top_nodes_by_segment(segmented_activations, m4_nodes, top_k=10)
    top_nodes.to_csv(resolve_path("results/m9_temporal_top_nodes.csv"), index=False)
    segmented_cascades[["cascade_id", "segment", "first_activation_ts", "last_activation_ts", "size"]].to_csv(
        resolve_path("results/m9_holdout_segments.csv"),
        index=False,
    )
    draw_temporal_shift(G, pos, segmented_activations, top_nodes, "figures/m9_temporal_keynode_shift.png")

    jaccards = jaccard_between_segments(top_nodes, top_k=10)
    prop_full = float(prefix_agg[(prefix_agg["layout"] == "PropAware") & (prefix_agg["prefix_ratio"] == 1.0)]["mean"].iloc[0])
    fa2_full = float(prefix_agg[(prefix_agg["layout"] == "FA2") & (prefix_agg["prefix_ratio"] == 1.0)]["mean"].iloc[0])
    prop_90 = float(prefix_agg[(prefix_agg["layout"] == "PropAware") & (prefix_agg["prefix_ratio"] == 0.9)]["mean"].iloc[0])
    prop_60 = float(prefix_agg[(prefix_agg["layout"] == "PropAware") & (prefix_agg["prefix_ratio"] == 0.6)]["mean"].iloc[0])
    segment_counts = segmented_cascades.groupby("segment", observed=True).size().astype(int).to_dict()
    top5 = {
        segment: [int(node) for node in group.sort_values("rank").head(5)["node_id"]]
        for segment, group in top_nodes.groupby("segment")
    }

    summary = {
        "module": "M9",
        "prefix_ratios": PREFIX_RATIOS,
        "seeds": SEEDS,
        "holdout_cascades": int(holdout_cascades.shape[0]),
        "ppr_usable_holdout_cascades": int(ppr_cascades.shape[0]),
        "ppr_prefix": {
            "propaware_full": prop_full,
            "fa2_full": fa2_full,
            "propaware_90pct": prop_90,
            "propaware_60pct": prop_60,
        },
        "temporal_segments": {
            "cascade_counts": {str(k): int(v) for k, v in segment_counts.items()},
            "top5_nodes": {str(k): v for k, v in top5.items()},
            "top10_jaccard": jaccards,
        },
        "figures": {
            "ppr_prefix_curve": str(resolve_path("figures/m9_ppr_prefix_curve.png")),
            "temporal_keynode_shift": str(resolve_path("figures/m9_temporal_keynode_shift.png")),
        },
        "data": {
            "ppr_prefix_curves": str(resolve_path("results/m9_ppr_prefix_curves.csv")),
            "ppr_prefix_summary": str(resolve_path("results/m9_ppr_prefix_summary.csv")),
            "temporal_top_nodes": str(resolve_path("results/m9_temporal_top_nodes.csv")),
            "holdout_segments": str(resolve_path("results/m9_holdout_segments.csv")),
        },
    }
    write_json("results/m9_summary.json", summary)

    report = f"""
## M9 Interpretability Enhancement Report

PPR prefix sensitivity: `figures/m9_ppr_prefix_curve.png`
Observation: early prefixes already give positive PPR, and the full-cascade point keeps PropAware highest (PropAware={prop_full:.3f}, FA2={fa2_full:.3f}); the right panel shows how each layout's prefix score stabilizes toward its full-cascade PPR as more activations are observed.

Temporal key-node drift: `figures/m9_temporal_keynode_shift.png`
Observation: the holdout period is split into three balanced windows ({segment_counts['Early']}, {segment_counts['Middle']}, {segment_counts['Late']} cascades), and Top-10 active-node overlap is low (Early-Middle J={jaccards['Early_vs_Middle']:.3f}, Middle-Late J={jaccards['Middle_vs_Late']:.3f}), showing visible drift in key diffusion nodes.

Data: `results/m9_ppr_prefix_curves.csv`, `results/m9_ppr_prefix_summary.csv`, `results/m9_temporal_top_nodes.csv`, `results/m9_holdout_segments.csv`, `results/m9_summary.json`
"""
    replace_m9_report(report)
    print(report)


if __name__ == "__main__":
    main()
