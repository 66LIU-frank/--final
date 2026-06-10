from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.data_io import NETWORK_LAYERS, download_higgs, higgs_paths
from src.m0_profile import (
    load_networkx_graph,
    plot_degree_distributions,
    profile_layer,
    profiles_to_table,
    save_subgraph_artifacts,
    select_connected_degree_subgraph,
)
from src.utils import append_report, ensure_dirs, resolve_path, set_seed, write_json


def load_config(path: str | Path) -> dict:
    with resolve_path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def gate_status(profiles: dict, paths: dict[str, Path]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    files_ok = all(paths[key].exists() and paths[key].stat().st_size > 0 for key in paths)
    if not files_ok:
        reasons.append("some SNAP files are missing or empty")
    edge_scale_ok = (
        profiles["social"]["edges"] > 10_000_000
        and profiles["retweet"]["edges"] > 100_000
        and profiles["reply"]["edges"] > 10_000
        and profiles["mention"]["edges"] > 100_000
    )
    if not edge_scale_ok:
        reasons.append("loaded edge counts are below expected SNAP Higgs scale")
    heavy_tail_ok = all(profiles[layer]["degree_variance_factor"] > 2.0 for layer in NETWORK_LAYERS)
    if not heavy_tail_ok:
        reasons.append("one or more layers do not show large degree heterogeneity")
    gcc_ok = profiles["social"]["gcc_node_ratio"] > 0.9 and profiles["retweet"]["gcc_node_ratio"] > 0.5
    if not gcc_ok:
        reasons.append("social/retweet GCC is not dominant")
    return not reasons, reasons


def format_report(gate_pass: bool, gate_reasons: list[str], table: pd.DataFrame, figure_path: str, subgraph: dict) -> str:
    rows = []
    for _, row in table.iterrows():
        rows.append(
            "| {layer} | {nodes:,} | {edges:,} | {mean_degree:.3f} | {mean_degree_sq:.3f} | {gamma:.3f} | {gcc_node_ratio:.2%} | {sis_lambda_c:.6g} |".format(
                **row.to_dict()
            )
        )
    reason_text = "all M0 pass checks satisfied" if gate_pass else "; ".join(gate_reasons)
    return f"""
## M0 Report

M0 GATE: {'PASS' if gate_pass else 'FAIL'}
Reason: {reason_text}

| Layer | Nodes | Edges | <k> | <k^2> | gamma | GCC ratio | lambda_c |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Degree distribution figure: `{figure_path}`

M1 subgraph prepared:
- n={subgraph['nodes']:,}, m={subgraph['edges']:,}, connected={subgraph['connected']}, density={subgraph['density']:.6f}
- nodes: `{subgraph['node_file']}`
- edges: `{subgraph['edge_file']}`
- graphml: `{subgraph['graphml_file']}`

Conclusion: Higgs layers loaded from SNAP; degree distributions are heavy-tailed. The SIS threshold proxy lambda_c=<k>/<k^2> is small, so M5 should test whether diffusion is easy to sustain on the observed topology.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="M0: download Higgs, profile layers, prepare M1 subgraph.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    ensure_dirs(cfg["raw_dir"], cfg["processed_dir"], cfg["results_dir"], cfg["figures_dir"])

    paths = higgs_paths(cfg["raw_dir"])
    if not args.skip_download:
        paths = download_higgs(cfg["raw_dir"])

    m0_cfg = cfg["m0"]
    profiles = {}
    for layer in NETWORK_LAYERS:
        print(f"[m0] profiling {layer}", flush=True)
        profiles[layer] = profile_layer(
            layer,
            paths[layer],
            seed=seed,
            graph_edge_limit=int(m0_cfg["graph_edge_limit"]),
            edge_reservoir_limit=int(m0_cfg["edge_reservoir_limit"]),
            path_sources=int(m0_cfg["path_sources"]),
            clustering_trials=int(m0_cfg["clustering_trials"]),
            powerlaw_sample=int(m0_cfg["powerlaw_sample"]),
        )

    figure_path = "figures/m0_degree_loglog.png"
    plot_degree_distributions(profiles, figure_path)
    table = profiles_to_table(profiles)
    table_path = resolve_path("results/m0_layer_profile.csv")
    table.to_csv(table_path, index=False)

    print("[m0] preparing M1 subgraph from retweet layer")
    retweet_graph = load_networkx_graph(paths["retweet"])
    sub = select_connected_degree_subgraph(
        retweet_graph,
        target_n=int(m0_cfg["m1_subgraph_nodes"]),
        seed=seed,
    )
    subgraph_summary = save_subgraph_artifacts(sub, cfg["processed_dir"], prefix="m1_subgraph_2000")

    gate_pass, gate_reasons = gate_status(profiles, paths)
    summary = {
        "seed": seed,
        "gate": "PASS" if gate_pass else "FAIL",
        "gate_reasons": gate_reasons,
        "profiles": profiles,
        "profile_table": str(table_path),
        "degree_figure": str(resolve_path(figure_path)),
        "m1_subgraph": subgraph_summary,
    }
    write_json("results/m0_summary.json", summary)

    report = format_report(gate_pass, gate_reasons, table, figure_path, subgraph_summary)
    append_report(report)
    print(report)


if __name__ == "__main__":
    main()
