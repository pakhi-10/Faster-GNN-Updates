"""Flat mesh graph construction (cells -> undirected edges, CSR) and mask-free batching."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def build_edges_from_cells(cells: np.ndarray, num_nodes: int) -> np.ndarray:
    """Build undirected, deduplicated, bidirectional edges (no self-loops) from triangles.

    Returns edge_index of shape (2, E) with dtype int64, sorted lexicographically by (src, dst).
    """
    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}")
    cells_arr = np.asarray(cells, dtype=np.int64)
    if cells_arr.ndim != 2 or cells_arr.shape[1] != 3:
        raise ValueError(f"Expected cells of shape (Nt, 3), got {cells_arr.shape}")
    if cells_arr.shape[0] == 0:
        return np.empty((2, 0), dtype=np.int64)

    if int(cells_arr.min()) < 0 or int(cells_arr.max()) >= num_nodes:
        raise ValueError(
            f"Cell vertex index out of range [0, {num_nodes}): "
            f"min={int(cells_arr.min())}, max={int(cells_arr.max())}"
        )

    # All 3 edges of each triangle, then both directions.
    a, b, c = cells_arr[:, 0], cells_arr[:, 1], cells_arr[:, 2]
    src = np.concatenate([a, b, c, b, c, a])
    dst = np.concatenate([b, c, a, a, b, c])

    # Remove self-loops.
    non_self = src != dst
    src = src[non_self]
    dst = dst[non_self]
    if src.size == 0:
        return np.empty((2, 0), dtype=np.int64)

    # Deduplicate and sort lexicographically by (src, dst).
    keys = src * np.int64(num_nodes) + dst
    unique_keys = np.unique(keys)
    u_src = unique_keys // np.int64(num_nodes)
    u_dst = unique_keys % np.int64(num_nodes)
    return np.stack([u_src, u_dst], axis=0)


def compute_edge_features(mesh_pos: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """Compute [dx, dy, distance] edge features where rel_pos = pos[dst] - pos[src]."""
    pos = np.asarray(mesh_pos, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError(f"Expected mesh_pos of shape (N, 2), got {pos.shape}")
    src, dst = edge_index[0], edge_index[1]
    rel_pos = pos[dst] - pos[src]
    dist = np.linalg.norm(rel_pos, axis=1, keepdims=True)
    return np.concatenate([rel_pos, dist], axis=1).astype(np.float32, copy=False)


def build_csr_from_edges(
    edge_index: np.ndarray, num_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR adjacency (indptr, indices) aligned with sorted edge_index."""
    if edge_index.shape[1] == 0:
        return np.zeros(num_nodes + 1, dtype=np.int64), np.empty(0, dtype=np.int64)

    src, dst = edge_index[0], edge_index[1]
    if not np.all(src[:-1] <= src[1:]):
        order = np.lexsort((dst, src))
        src = src[order]
        dst = dst[order]

    counts = np.bincount(src, minlength=num_nodes)
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    indices = dst.astype(np.int64, copy=True)
    return indptr, indices


def build_trajectory_graph(traj: dict[str, np.ndarray]) -> dict[str, np.ndarray | int]:
    """Build flat mesh graph (edges, edge features, CSR neighbors) once for a trajectory."""
    mesh_pos = traj["mesh_pos"]
    cells = traj["cells"]
    num_nodes = int(mesh_pos.shape[0])

    edge_index = build_edges_from_cells(cells, num_nodes)
    edge_attr = compute_edge_features(mesh_pos, edge_index)
    csr_indptr, csr_indices = build_csr_from_edges(edge_index, num_nodes)

    return {
        "num_nodes": num_nodes,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "csr_indptr": csr_indptr,
        "csr_indices": csr_indices,
    }


def batch_graphs(graphs: Sequence[dict[str, np.ndarray | int]]) -> dict[str, np.ndarray | int]:
    """Concatenate graphs with index offsets and no padding."""
    if not graphs:
        raise ValueError("Cannot batch an empty sequence of graphs.")

    edge_indices: list[np.ndarray] = []
    edge_attrs: list[np.ndarray] = []
    batch_ids: list[np.ndarray] = []
    csr_indptrs: list[np.ndarray] = []
    csr_indices_list: list[np.ndarray] = []
    node_offsets = [0]
    edge_offsets = [0]

    node_offset = 0
    edge_offset = 0
    for g_id, g in enumerate(graphs):
        n = int(g["num_nodes"])
        ei = np.asarray(g["edge_index"], dtype=np.int64)
        ea = np.asarray(g["edge_attr"], dtype=np.float32)
        indptr = np.asarray(g["csr_indptr"], dtype=np.int64)
        indices = np.asarray(g["csr_indices"], dtype=np.int64)
        e = int(ei.shape[1])

        edge_indices.append(ei + node_offset)
        edge_attrs.append(ea)
        batch_ids.append(np.full(n, g_id, dtype=np.int64))
        csr_indptrs.append(indptr[:-1] + edge_offset)
        csr_indices_list.append(indices + node_offset)

        node_offset += n
        edge_offset += e
        node_offsets.append(node_offset)
        edge_offsets.append(edge_offset)

    csr_indptrs.append(np.array([edge_offset], dtype=np.int64))

    return {
        "num_nodes": node_offset,
        "num_graphs": len(graphs),
        "edge_index": np.concatenate(edge_indices, axis=1),
        "edge_attr": np.concatenate(edge_attrs, axis=0),
        "csr_indptr": np.concatenate(csr_indptrs, axis=0),
        "csr_indices": np.concatenate(csr_indices_list, axis=0),
        "batch": np.concatenate(batch_ids, axis=0),
        "node_offsets": np.array(node_offsets, dtype=np.int64),
        "edge_offsets": np.array(edge_offsets, dtype=np.int64),
    }
