"""Unit tests for step 1: read-only HDF5 loader and train normalization stats."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from data_loader import (
    DEFAULT_H5_PATH,
    DEFAULT_STATS_PATH,
    NUM_TRAIN_TRAJECTORIES,
    compute_train_stats,
    denormalize,
    list_trajectory_keys,
    load_stats,
    load_trajectory,
    normalize,
    save_stats,
)


class TestDataLoader(unittest.TestCase):
    def test_load_one_trajectory_shapes_and_dtypes(self) -> None:
        keys = list_trajectory_keys(DEFAULT_H5_PATH, split="train", limit=1)
        self.assertEqual(keys, ["00000"])

        traj = load_trajectory(DEFAULT_H5_PATH, split="train", key=keys[0])
        self.assertEqual(set(traj.keys()), {"mesh_pos", "cells", "node_type", "velocity"})

        velocity = traj["velocity"]
        cells = traj["cells"]
        node_type = traj["node_type"]
        mesh_pos = traj["mesh_pos"]

        n_nodes = mesh_pos.shape[0]
        self.assertEqual(mesh_pos.ndim, 2)
        self.assertEqual(mesh_pos.shape, (n_nodes, 2))
        self.assertEqual(mesh_pos.dtype, np.float32)

        self.assertEqual(velocity.ndim, 3)
        self.assertEqual(velocity.shape, (600, n_nodes, 2))
        self.assertEqual(velocity.dtype, np.float32)

        self.assertEqual(cells.ndim, 2)
        self.assertEqual(cells.shape[1], 3)
        self.assertEqual(cells.dtype, np.int32)
        self.assertGreaterEqual(int(cells.min()), 0)
        self.assertLess(int(cells.max()), n_nodes)

        self.assertEqual(node_type.ndim, 2)
        self.assertEqual(node_type.shape, (n_nodes, 1))
        self.assertEqual(node_type.dtype, np.int32)
        self.assertEqual(np.unique(node_type).tolist(), [0, 4, 5, 6])

        self.assertTrue(np.isfinite(velocity).all())
        self.assertTrue(np.isfinite(mesh_pos).all())

    def test_compute_stats_matches_direct_numpy(self) -> None:
        keys = list_trajectory_keys(DEFAULT_H5_PATH, split="train", limit=3)
        stats = compute_train_stats(DEFAULT_H5_PATH, split="train", keys=keys)

        vels = []
        deltas = []
        node_types = set()
        for k in keys:
            t = load_trajectory(DEFAULT_H5_PATH, split="train", key=k)
            v = t["velocity"]
            vels.append(v.reshape(-1, 2).astype(np.float64))
            deltas.append((v[1:] - v[:-1]).reshape(-1, 2).astype(np.float64))
            node_types.update(np.unique(t["node_type"]).tolist())

        all_vel = np.concatenate(vels, axis=0)
        all_delta = np.concatenate(deltas, axis=0)

        self.assertEqual(stats["num_trajectories"], 3)
        self.assertEqual(stats["train_keys"], keys)
        self.assertEqual(stats["node_type_values"], sorted(node_types))
        np.testing.assert_allclose(stats["velocity"]["mean"], all_vel.mean(axis=0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(stats["velocity"]["std"], all_vel.std(axis=0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(stats["velocity_delta"]["mean"], all_delta.mean(axis=0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(stats["velocity_delta"]["std"], all_delta.std(axis=0), rtol=0, atol=1e-12)

    def test_save_stats_refuses_converted_dir_and_roundtrips(self) -> None:
        sample_stats = {
            "eps": 1e-8,
            "velocity": {"mean": [0.1, -0.2], "std": [0.5, 0.25], "count": 4},
            "velocity_delta": {"mean": [0.0, 0.0], "std": [0.01, 0.02], "count": 2},
        }
        with self.assertRaises(ValueError):
            save_stats(sample_stats, Path("converted/norm_stats.json"))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stats.json"
            save_stats(sample_stats, p)
            loaded = load_stats(p)
            self.assertEqual(loaded, sample_stats)

        x = np.array([[0.1, -0.2], [0.6, 0.05]], dtype=np.float32)
        x_norm = normalize(x, sample_stats, "velocity")
        self.assertEqual(x_norm.dtype, np.float32)
        x_back = denormalize(x_norm, sample_stats, "velocity")
        self.assertEqual(x_back.dtype, np.float32)
        np.testing.assert_allclose(x_back, x, rtol=0, atol=1e-6)

    def test_saved_norm_stats_json_covers_50_train_trajectories(self) -> None:
        self.assertTrue(
            DEFAULT_STATS_PATH.exists(),
            f"{DEFAULT_STATS_PATH} missing; run `python data_loader.py` first.",
        )
        stats = load_stats(DEFAULT_STATS_PATH)
        expected_keys = list_trajectory_keys(
            DEFAULT_H5_PATH, split="train", limit=NUM_TRAIN_TRAJECTORIES
        )
        self.assertEqual(stats["split"], "train")
        self.assertEqual(stats["num_trajectories"], NUM_TRAIN_TRAJECTORIES)
        self.assertEqual(stats["train_keys"], expected_keys)
        self.assertEqual(stats["node_type_values"], [0, 4, 5, 6])

        for field in ("velocity", "velocity_delta"):
            self.assertEqual(len(stats[field]["mean"]), 2)
            self.assertEqual(len(stats[field]["std"]), 2)
            self.assertTrue(all(np.isfinite(stats[field]["mean"])))
            self.assertTrue(all(np.isfinite(s) and s > 0 for s in stats[field]["std"]))
            self.assertGreater(stats[field]["count"], 0)

        # Confirm normalization on a valid trajectory uses finite float32 output.
        valid_key = list_trajectory_keys(DEFAULT_H5_PATH, split="valid", limit=1)[0]
        valid_traj = load_trajectory(DEFAULT_H5_PATH, split="valid", key=valid_key)
        v_norm = normalize(valid_traj["velocity"][0], stats, "velocity")
        self.assertEqual(v_norm.dtype, np.float32)
        self.assertEqual(v_norm.shape, valid_traj["velocity"][0].shape)
        self.assertTrue(np.isfinite(v_norm).all())
        np.testing.assert_allclose(
            denormalize(v_norm, stats, "velocity"),
            valid_traj["velocity"][0],
            rtol=0,
            atol=1e-6,
        )

    def test_h5_opened_read_only(self) -> None:
        with h5py.File(DEFAULT_H5_PATH, "r") as f:
            with self.assertRaises((OSError, ValueError)):
                f.create_dataset("_should_fail", data=np.zeros(1))

    def test_stats_json_is_valid_utf8_json(self) -> None:
        parsed = json.loads(DEFAULT_STATS_PATH.read_text(encoding="utf-8"))
        self.assertIn("velocity", parsed)
        self.assertIn("velocity_delta", parsed)


if __name__ == "__main__":
    unittest.main()
