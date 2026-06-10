from __future__ import annotations

import gzip
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import networkx as nx
import numpy as np
import pandas as pd

from .utils import resolve_path


@dataclass(frozen=True)
class ActivityEvent:
    actor: int
    target: int
    timestamp: int
    action: str


@dataclass
class Cascade:
    cascade_id: str
    split: str
    root: int
    window_id: int
    start_ts: int
    end_ts: int
    activations: dict[int, int] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.activations)


def iter_activity_events(path: str | Path) -> Iterator[ActivityEvent]:
    path = resolve_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 4:
                continue
            actor, target, timestamp, action = parts
            yield ActivityEvent(int(actor), int(target), int(timestamp), action)


def load_node_set(path: str | Path) -> set[int]:
    df = pd.read_csv(resolve_path(path))
    return set(df["node_id"].astype(int))


def load_graph_from_edge_csv(path: str | Path) -> nx.Graph:
    df = pd.read_csv(resolve_path(path))
    G = nx.Graph()
    G.add_edges_from((int(row.source), int(row.target)) for row in df.itertuples(index=False))
    return G


def activity_overview(path: str | Path) -> dict:
    timestamps: list[int] = []
    actions: Counter[str] = Counter()
    count = 0
    for event in iter_activity_events(path):
        count += 1
        timestamps.append(event.timestamp)
        actions[event.action] += 1
    timestamps_arr = np.array(timestamps, dtype=np.int64)
    return {
        "events": count,
        "actions": dict(actions),
        "min_ts": int(timestamps_arr.min()),
        "max_ts": int(timestamps_arr.max()),
        "timestamps": timestamps_arr,
    }


def time_cutoff(timestamps: np.ndarray, quantile: float) -> int:
    return int(np.quantile(timestamps, quantile, method="nearest"))


def build_rt_cascades(
    activity_path: str | Path,
    node_set: set[int],
    *,
    cutoff: int,
    window_seconds: int,
) -> tuple[dict[str, Cascade], dict]:
    cascades: dict[tuple[str, int, int], Cascade] = {}
    split_ranges = {
        "train": {"min_ts": None, "max_ts": None, "events": 0},
        "holdout": {"min_ts": None, "max_ts": None, "events": 0},
    }
    filtered_actions: Counter[str] = Counter()

    for event in iter_activity_events(activity_path):
        if event.actor not in node_set or event.target not in node_set:
            continue
        filtered_actions[event.action] += 1
        if event.action != "RT":
            continue
        split = "train" if event.timestamp <= cutoff else "holdout"
        split_ranges[split]["events"] += 1
        for key in ("min_ts", "max_ts"):
            if split_ranges[split][key] is None:
                split_ranges[split][key] = event.timestamp
        split_ranges[split]["min_ts"] = min(split_ranges[split]["min_ts"], event.timestamp)
        split_ranges[split]["max_ts"] = max(split_ranges[split]["max_ts"], event.timestamp)

        # RT format is actor retweeted target, so information flow is target -> actor.
        root = event.target
        activated = event.actor
        window_id = event.timestamp // window_seconds
        key = (split, root, window_id)
        if key not in cascades:
            start_ts = window_id * window_seconds
            cascade_id = f"{split}_{root}_{window_id}"
            cascades[key] = Cascade(
                cascade_id=cascade_id,
                split=split,
                root=root,
                window_id=window_id,
                start_ts=start_ts,
                end_ts=start_ts + window_seconds - 1,
                activations={root: event.timestamp},
            )
        root_time = cascades[key].activations.get(root)
        if root_time is None or event.timestamp < root_time:
            cascades[key].activations[root] = event.timestamp
        current = cascades[key].activations.get(activated)
        if current is None or event.timestamp < current:
            cascades[key].activations[activated] = event.timestamp

    return {cascade.cascade_id: cascade for cascade in cascades.values()}, {
        "filtered_actions": dict(filtered_actions),
        "split_ranges": split_ranges,
    }


def cascades_to_frames(cascades: dict[str, Cascade]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cascade_rows = []
    activation_rows = []
    for cascade in sorted(cascades.values(), key=lambda c: (c.split, c.start_ts, c.root, c.cascade_id)):
        times = list(cascade.activations.values())
        cascade_rows.append(
            {
                "cascade_id": cascade.cascade_id,
                "split": cascade.split,
                "root": cascade.root,
                "window_id": cascade.window_id,
                "start_ts": cascade.start_ts,
                "end_ts": cascade.end_ts,
                "first_activation_ts": int(min(times)),
                "last_activation_ts": int(max(times)),
                "size": cascade.size,
            }
        )
        for node, ts in cascade.activations.items():
            activation_rows.append(
                {
                    "cascade_id": cascade.cascade_id,
                    "split": cascade.split,
                    "root": cascade.root,
                    "node_id": node,
                    "activation_time": ts,
                    "is_root": int(node == cascade.root),
                }
            )
    return pd.DataFrame(cascade_rows), pd.DataFrame(activation_rows)


def estimate_pi_from_train_rt(activity_path: str | Path, node_set: set[int], cutoff: int) -> pd.DataFrame:
    counts: Counter[tuple[int, int]] = Counter()
    source_totals: Counter[int] = Counter()
    for event in iter_activity_events(activity_path):
        if event.timestamp > cutoff:
            continue
        if event.action != "RT":
            continue
        if event.actor not in node_set or event.target not in node_set:
            continue
        source = event.target
        target = event.actor
        if source == target:
            continue
        counts[(source, target)] += 1
        source_totals[source] += 1
    rows = []
    for (source, target), count in counts.items():
        rows.append(
            {
                "source": source,
                "target": target,
                "count": count,
                "pi": count / source_totals[source],
            }
        )
    return pd.DataFrame(rows).sort_values(["source", "target"]).reset_index(drop=True)


def pi_coverage(pi_df: pd.DataFrame, G: nx.Graph) -> dict:
    directed_pairs = set(zip(pi_df["source"].astype(int), pi_df["target"].astype(int)))
    covered_edges = 0
    for u, v in G.edges():
        if (u, v) in directed_pairs or (v, u) in directed_pairs:
            covered_edges += 1
    possible_directed_edges = max(1, 2 * G.number_of_edges())
    return {
        "nonzero_directed_pairs": int(len(directed_pairs)),
        "directed_edge_ratio": float(len(directed_pairs) / possible_directed_edges),
        "covered_undirected_edges": int(covered_edges),
        "covered_undirected_edge_ratio": float(covered_edges / G.number_of_edges()),
    }
