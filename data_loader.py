"""Read-only HDF5 loader and train-set normalization utilities for 2D cylinder_flow."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

DEFAULT_H5_PATH = Path("converted/cylinder_flow.h5")
DEFAULT_STATS_PATH = Path("norm_stats.json")
NUM_TRAIN_TRAJECTORIES = 50
EPS = 1e-8

# Observed node_type codes in cylinder_flow (MeshGraphNets NodeType convention).
NODE_TYPE_NORMAL = 0
NODE_TYPE_INFLOW = 4
NODE_TYPE_OUTFLOW = 5
NODE_TYPE_WALL = 6

TRAJECTORY_FIELDS = ("mesh_pos", "cells", "node_type", "velocity")


class _RunningStats:
    """Single-pass numerically stable mean/std accumulator (Chan's algorithm)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def update(self, arr: np.ndarray) -> None:
        x = np.asarray(arr, dtype=np.float64).reshape(-1, self.dim)
        b_n = x.shape[0]
        if b_n == 0:
            return
        b_mean = x.mean(axis=0)
        b_m2 = ((x - b_mean) ** 2).sum(axis=0)
        if self.n == 0:
            self.n = b_n
            self.mean = b_mean
            self.m2 = b_m2
            return
        total = self.n + b_n
        delta = b_mean - self.mean
        self.mean = self.mean + delta * (b_n / total)
        self.m2 = self.m2 + b_m2 + (delta ** 2) * (self.n * b_n / total)
        self.n = total

    def finalize(self) -> dict:
        if self.n == 0:
            raise ValueError("Cannot finalize stats with zero samples.")
        var = np.maximum(self.m2 / self.n, 0.0)
        return {
            "mean": self.mean.tolist(),
            "std": np.sqrt(var).tolist(),
            "count": int(self.n),
        }


def list_trajectory_keys(
    h5_path: str | Path = DEFAULT_H5_PATH,
    split: str = "train",
    limit: int | None = None,
) -> list[str]:
    """Return sorted trajectory keys from an HDF5 split opened read-only."""
    with h5py.File(h5_path, "r") as f:
        keys = sorted(f[split].keys())
    if limit is not None:
        keys = keys[:limit]
    return keys


def load_trajectory(
    h5_path: str | Path = DEFAULT_H5_PATH,
    split: str = "train",
    key: str = "00000",
) -> dict[str, np.ndarray]:
    """Load one fixed-topology trajectory (mesh_pos only, no pressure/tree) read-only."""
    with h5py.File(h5_path, "r") as f:
        group = f[split][key]
        return {name: np.array(group[name][:], copy=True) for name in TRAJECTORY_FIELDS}


def compute_train_stats(
    h5_path: str | Path = DEFAULT_H5_PATH,
    split: str = "train",
    keys: list[str] | None = None,
    num_trajectories: int = NUM_TRAIN_TRAJECTORIES,
) -> dict:
    """Compute velocity and velocity-delta normalization stats from train trajectories."""
    vel_stats = _RunningStats(dim=2)
    delta_stats = _RunningStats(dim=2)
    unique_node_types: set[int] = set()

    with h5py.File(h5_path, "r") as f:
        group = f[split]
        if keys is None:
            selected_keys = sorted(group.keys())[:num_trajectories]
        else:
            selected_keys = list(keys)
        if not selected_keys:
            raise ValueError("No trajectories selected for stats computation.")

        for key in selected_keys:
            sample = group[key]
            velocity = sample["velocity"][:]
            node_type = sample["node_type"][:]
            vel_stats.update(velocity)
            delta_stats.update(velocity[1:] - velocity[:-1])
            unique_node_types.update(int(v) for v in np.unique(node_type))

    return {
        "h5_path": str(h5_path).replace("\\", "/"),
        "split": split,
        "num_trajectories": len(selected_keys),
        "train_keys": selected_keys,
        "node_type_values": sorted(unique_node_types),
        "eps": EPS,
        "velocity": vel_stats.finalize(),
        "velocity_delta": delta_stats.finalize(),
    }


def save_stats(stats: dict, path: str | Path = DEFAULT_STATS_PATH) -> Path:
    """Save normalization stats to a sidecar JSON file (never inside converted/)."""
    out_path = Path(path)
    if "converted" in out_path.parts:
        raise ValueError(f"Refusing to write stats inside converted/: {out_path}")
    out_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_stats(path: str | Path = DEFAULT_STATS_PATH) -> dict:
    """Load normalization stats from a sidecar JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize(arr: np.ndarray, stats: dict, key: str) -> np.ndarray:
    """Normalize an array using mean/std stored under stats[key]."""
    eps = float(stats.get("eps", EPS))
    mean = np.asarray(stats[key]["mean"], dtype=np.float64)
    std = np.maximum(np.asarray(stats[key]["std"], dtype=np.float64), eps)
    return ((np.asarray(arr, dtype=np.float64) - mean) / std).astype(np.float32)


def denormalize(arr: np.ndarray, stats: dict, key: str) -> np.ndarray:
    """Invert normalize() using mean/std stored under stats[key]."""
    eps = float(stats.get("eps", EPS))
    mean = np.asarray(stats[key]["mean"], dtype=np.float64)
    std = np.maximum(np.asarray(stats[key]["std"], dtype=np.float64), eps)
    return (np.asarray(arr, dtype=np.float64) * std + mean).astype(np.float32)


def main() -> None:
    traj = load_trajectory(DEFAULT_H5_PATH, split="train", key="00000")
    print("Sample train/00000:")
    for name in ("velocity", "cells", "node_type"):
        arr = traj[name]
        print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")
    unique_vals, counts = np.unique(traj["node_type"], return_counts=True)
    print(f"  unique node_type values: {unique_vals.tolist()} (counts={counts.tolist()})")

    stats = compute_train_stats(
        DEFAULT_H5_PATH, split="train", num_trajectories=NUM_TRAIN_TRAJECTORIES
    )
    out_path = save_stats(stats, DEFAULT_STATS_PATH)
    print(
        f"\nSaved stats from {stats['num_trajectories']} train trajectories "
        f"({stats['train_keys'][0]}..{stats['train_keys'][-1]}) to {out_path}"
    )
    print(f"  unique node_type across {stats['num_trajectories']} train trajectories: {stats['node_type_values']}")
    print(f"  velocity:       mean={stats['velocity']['mean']}, std={stats['velocity']['std']}, count={stats['velocity']['count']}")
    print(f"  velocity_delta: mean={stats['velocity_delta']['mean']}, std={stats['velocity_delta']['std']}, count={stats['velocity_delta']['count']}")


if __name__ == "__main__":
    main()
