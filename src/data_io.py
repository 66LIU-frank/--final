from __future__ import annotations

import gzip
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterator

from .utils import resolve_path


HIGGS_FILES: dict[str, tuple[str, str]] = {
    "social": (
        "higgs-social_network.edgelist.gz",
        "https://snap.stanford.edu/data/higgs-social_network.edgelist.gz",
    ),
    "retweet": (
        "higgs-retweet_network.edgelist.gz",
        "https://snap.stanford.edu/data/higgs-retweet_network.edgelist.gz",
    ),
    "reply": (
        "higgs-reply_network.edgelist.gz",
        "https://snap.stanford.edu/data/higgs-reply_network.edgelist.gz",
    ),
    "mention": (
        "higgs-mention_network.edgelist.gz",
        "https://snap.stanford.edu/data/higgs-mention_network.edgelist.gz",
    ),
    "activity": (
        "higgs-activity_time.txt.gz",
        "https://snap.stanford.edu/data/higgs-activity_time.txt.gz",
    ),
}


NETWORK_LAYERS = ("social", "retweet", "reply", "mention")


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[download] exists: {dest} ({dest.stat().st_size / 1024**2:.1f} MB)")
        return

    print(f"[download] {url}")
    started = time.time()
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as fh:
        total = int(response.headers.get("Content-Length") or 0)
        copied = 0
        last_report = 0
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
            copied += len(chunk)
            if copied - last_report >= 25 * 1024 * 1024:
                last_report = copied
                if total:
                    pct = 100 * copied / total
                    print(f"  {copied / 1024**2:.1f}/{total / 1024**2:.1f} MB ({pct:.1f}%)")
                else:
                    print(f"  {copied / 1024**2:.1f} MB")
                sys.stdout.flush()
    shutil.move(str(part), str(dest))
    elapsed = time.time() - started
    print(f"[download] done: {dest.name} in {elapsed:.1f}s")


def download_higgs(raw_dir: str | Path = "data/raw") -> dict[str, Path]:
    raw = resolve_path(raw_dir)
    paths: dict[str, Path] = {}
    for key, (filename, url) in HIGGS_FILES.items():
        dest = raw / filename
        download_file(url, dest)
        paths[key] = dest
    return paths


def higgs_paths(raw_dir: str | Path = "data/raw") -> dict[str, Path]:
    raw = resolve_path(raw_dir)
    return {key: raw / filename for key, (filename, _) in HIGGS_FILES.items()}


def iter_edge_rows(path: str | Path) -> Iterator[tuple[int, int]]:
    path = resolve_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                yield int(parts[0]), int(parts[1])
            except ValueError:
                continue
