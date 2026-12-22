"""Unit tests for step 2: flat mesh edges, edge features, CSR, and mask-free batching."""

from __future__ import annotations

import unittest

import numpy as np

from data_loader import DEFAULT_H5_PATH, load_trajectory
from graph import (
    batch_graphs,
    build_csr_from_edges,
    build_edges_from_cells,
    build_trajectory_graph,
)


def _edge_set(edge_index: np.ndarray) -> set[tuple[int, int]]:
    return set(zip(edge_index[0].tolist(), edge_index[1].tolist()))


class TestGraph(unittest.TestCase):
    def test_synthetic_edges_symmetric_dedup_no_self_loops(self) -> None:
        # Two triangles sharing edge (1, 2), plus one degenerate cell with a self-loop.
        cells = np.array([[0, 1, 2], [2, 1, 3], [0, 0, 1]], dtype=np.int32)
        edge_index = build_edges_from_cells(cells, num_nodes=4)

        self.assertEqual(edge_index.dtype, np.int64)
        self.assertEqual(edge_index.shape[0], 2)
        # 5 unique undirected edges -> 10 directed edges.
        self.assertEqual(edge_index.shape[1], 10)
        # No self-loops.
        self.assertTrue(np.all(edge_index[0] != edge_index[1]))
        # All indices in [0, N).
        self.assertGreaterEqual(int(edge_index.min()), 0)
        self.assertLess(int(edge_index.max()), 4)
        # No duplicates.
        edges = _edge_set(edge_index)
        self.assertEqual(len(edges), edge_index.shape[1])
        # Symmetric (both directions present).
        self.assertEqual(edges, {(v, u) for u, v in edges})

    def test_real_trajectory_edges_features_and_csr(self) -> None:
        traj = load_trajectory(DEFAULT_H5_PATH, split="train", key="00000")
        n = traj["mesh_pos"].shape[0]
        graph = build_trajectory_graph(traj)

        ei = graph["edge_index"]
        ea = graph["edge_attr"]
        indptr = graph["csr_indptr"]
        indices = graph["csr_indices"]

        self.assertEqual(graph["num_nodes"], n)
        self.assertEqual(ei.shape[0], 2)
        self.assertEqual(ei.dtype, np.int64)
        e = ei.shape[1]
        self.assertEqual(e % 2, 0)

        # Indices strictly within [0, N) and no self-loops.
        self.assertGreaterEqual(int(ei.min()), 0)
        self.assertLess(int(ei.max()), n)
        self.assertTrue(np.all(ei[0] != ei[1]))

        # No duplicates and exact symmetry.
        edges = _edge_set(ei)
        self.assertEqual(len(edges), e)
        self.assertEqual(edges, {(v, u) for u, v in edges})

        # Edge features: [pos[dst] - pos[src], dist].
        self.assertEqual(ea.shape, (e, 3))
        self.assertEqual(ea.dtype, np.float32)
        self.assertTrue(np.isfinite(ea).all())
        pos = traj["mesh_pos"]
        expected_rel = pos[ei[1]] - pos[ei[0]]
        expected_dist = np.linalg.norm(expected_rel, axis=1)
        np.testing.assert_allclose(ea[:, :2], expected_rel, rtol=0, atol=1e-6)
        np.testing.assert_allclose(ea[:, 2], expected_dist, rtol=0, atol=1e-6)

        # Opposite directions have negated rel_pos and equal distance.
        edge_pos = {(int(ei[0, i]), int(ei[1, i])): i for i in range(e)}
        for i in range(0, e, 100):
            j = edge_pos[(int(ei[1, i]), int(ei[0, i]))]
            np.testing.assert_allclose(ea[j, :2], -ea[i, :2], rtol=0, atol=1e-6)
            np.testing.assert_allclose(ea[j, 2], ea[i, 2], rtol=0, atol=1e-6)

        # CSR matches edge_index exactly for every node.
        self.assertEqual(indptr.shape, (n + 1,))
        self.assertEqual(indices.shape, (e,))
        self.assertEqual(int(indptr[0]), 0)
        self.assertEqual(int(indptr[-1]), e)
        self.assertTrue(np.all(indptr[:-1] <= indptr[1:]))
        for u in range(n):
            nbrs = indices[indptr[u] : indptr[u + 1]]
            self.assertEqual(nbrs.tolist(), ei[1, indptr[u] : indptr[u + 1]].tolist())
            self.assertTrue(np.all(ei[0, indptr[u] : indptr[u + 1]] == u))
            self.assertNotIn(u, nbrs.tolist())

    def test_batch_graphs_offsets_no_padding(self) -> None:
        # Pair the smallest train trajectory (train/00177) with train/00000 (different N).
        g0 = build_trajectory_graph(load_trajectory(DEFAULT_H5_PATH, split="train", key="00000"))
        g1 = build_trajectory_graph(load_trajectory(DEFAULT_H5_PATH, split="train", key="00177"))
        self.assertNotEqual(g0["num_nodes"], g1["num_nodes"])

        batched = batch_graphs([g0, g1])
        n0, n1 = g0["num_nodes"], g1["num_nodes"]
        e0, e1 = g0["edge_index"].shape[1], g1["edge_index"].shape[1]

        self.assertEqual(batched["num_nodes"], n0 + n1)
        self.assertEqual(batched["num_graphs"], 2)
        self.assertEqual(batched["edge_index"].shape, (2, e0 + e1))
        self.assertEqual(batched["edge_attr"].shape, (e0 + e1, 3))
        self.assertEqual(batched["node_offsets"].tolist(), [0, n0, n0 + n1])
        self.assertEqual(batched["edge_offsets"].tolist(), [0, e0, e0 + e1])

        # Mask-free batch vector has exact node counts per graph.
        self.assertEqual(batched["batch"].shape, (n0 + n1,))
        self.assertTrue(np.all(batched["batch"][:n0] == 0))
        self.assertTrue(np.all(batched["batch"][n0:] == 1))

        # Batched edge_index slices match shifted per-graph edge_index.
        np.testing.assert_array_equal(batched["edge_index"][:, :e0], g0["edge_index"])
        np.testing.assert_array_equal(batched["edge_index"][:, e0:], g1["edge_index"] + n0)

        # No cross-graph edges, no self-loops, all indices in [0, n0+n1), symmetric, no dupes.
        bei = batched["edge_index"]
        self.assertGreaterEqual(int(bei.min()), 0)
        self.assertLess(int(bei.max()), n0 + n1)
        self.assertTrue(np.all(bei[0] != bei[1]))
        self.assertTrue(np.all(batched["batch"][bei[0]] == batched["batch"][bei[1]]))
        bedges = _edge_set(bei)
        self.assertEqual(len(bedges), e0 + e1)
        self.assertEqual(bedges, {(v, u) for u, v in bedges})

        # Edge features preserved verbatim.
        np.testing.assert_array_equal(batched["edge_attr"][:e0], g0["edge_attr"])
        np.testing.assert_array_equal(batched["edge_attr"][e0:], g1["edge_attr"])

        # Batched CSR matches batched edge_index.
        bindptr = batched["csr_indptr"]
        bindices = batched["csr_indices"]
        self.assertEqual(bindptr.shape, (n0 + n1 + 1,))
        self.assertEqual(int(bindptr[-1]), e0 + e1)
        np.testing.assert_array_equal(bindices, bei[1])

    def test_build_csr_handles_unsorted_edges(self) -> None:
        ei = np.array([[1, 0, 1], [0, 1, 2]], dtype=np.int64)
        indptr, indices = build_csr_from_edges(ei, num_nodes=3)
        self.assertEqual(indptr.tolist(), [0, 1, 3, 3])
        self.assertEqual(indices.tolist(), [1, 0, 2])


if __name__ == "__main__":
    unittest.main()
