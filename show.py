"""
show_h5.py - inspect the converted MeshGraphNets / SFEM .h5 files.

Usage (from C:\\Users\\pakhi\\Desktop\\our):
  python show_h5.py                          # overview of all expected datasets
  python show_h5.py --file cylinder_flow     # show one tree in detail (first trajectory)
  python show_h5.py --file cylinder_flow --traj 5   # 6th trajectory
  python show_h5.py --file sfem --rows 10    # print more rows of each array
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

DATASETS = [
    "airfoil", "cylinder_flow", "deforming_plate",
    "flag_minimal", "flag_simple", "flag_dynamic", "flag_dynamic_sizing",
    "sphere_simple", "sphere_dynamic", "sphere_dynamic_sizing",
    "sfem",
]


def find_tree_groups(f):
    """Return paths of every group named 'tree' (one per trajectory/mesh)."""
    found = []

    def visit(name, obj):
        if isinstance(obj, h5py.Group) and name.split("/")[-1] == "tree":
            found.append(name)

    f.visititems(visit)
    return sorted(found)


def tree_kind(g):
    """quadtree if centres are 2D / 4 children, octree if 3D / 8 children."""
    dim = g["center"].shape[1] if "center" in g else None
    nchild = g["children"].shape[1] if "children" in g else None
    if dim == 2 and nchild in (None, 4):
        return "quadtree"
    if dim == 3 and nchild in (None, 8):
        return "octree"
    return f"unknown (center dim={dim}, children={nchild})"


def overview(folder):
    print(f"{'dataset':24s} {'status':10s} {'size GB':>8s} {'trees':>6s}  tree type")
    print("-" * 70)
    for name in DATASETS:
        path = Path(folder) / f"{name}.h5"
        if not path.exists():
            print(f"{name:24s} {'MISSING':10s}")
            continue
        size = path.stat().st_size / 1e9
        try:
            with h5py.File(path, "r") as f:
                trees = find_tree_groups(f)
                kind = tree_kind(f[trees[0]]) if trees else "NO TREE FOUND"
                print(f"{name:24s} {'ok':10s} {size:8.2f} {len(trees):6d}  {kind}")
        except Exception as e:  # unreadable / half-written file
            print(f"{name:24s} {'ERROR':10s} {size:8.2f}  {e}")


def show_tree(path, traj, rows):
    with h5py.File(path, "r") as f:
        print(f"File: {path}")
        print("Top-level keys:", list(f.keys()))
        trees = find_tree_groups(f)
        if not trees:
            print("No 'tree' group found.")
            return
        print(f"Trees found: {len(trees)}")
        tp = trees[traj]
        print(f"Showing: /{tp}   ({tree_kind(f[tp])})\n")
        g = f[tp]

        # 1. raw arrays
        print("== Arrays in the tree group ==")
        for name, ds in g.items():
            if isinstance(ds, h5py.Dataset):
                print(f"\n{name}  shape={ds.shape}  dtype={ds.dtype}")
                print(np.array(ds[:rows]))
        if g.attrs:
            print("\nAttributes:", dict(g.attrs))

        need = ("level", "is_leaf", "count", "order", "start", "children", "parent")
        if not all(k in g for k in need):
            print("\n(Some expected arrays are missing, skipping derived checks.)")
            return
        level, is_leaf = g["level"][:], g["is_leaf"][:].astype(bool)
        count, order, start = g["count"][:], g["order"][:], g["start"][:]
        children, parent = g["children"][:], g["parent"][:]
        n_tree = len(level)

        # 2. summary
        print("\n== Summary ==")
        print(f"tree nodes: {n_tree}   leaves: {is_leaf.sum()}   "
              f"internal: {(~is_leaf).sum()}   mesh nodes (len(order)): {len(order)}")
        print(f"depth (max level): {level.max()}")
        print(f"nodes per leaf: max={count[is_leaf].max()}  mean={count[is_leaf].mean():.2f}")
        print("level  nodes  leaves")
        for l in range(level.max() + 1):
            m = level == l
            print(f"{l:5d}  {m.sum():5d}  {(m & is_leaf).sum():6d}")
        print("values <0 in children (empty marker):", np.unique(children[children < 0]))
        print("parent value at root:", parent[level == 0])

        # 3. consistency checks
        print("\n== Checks ==")
        print("leaf counts add up to len(order):", count[is_leaf].sum() == len(order))
        print("order is a permutation of 0..N-1:",
              np.array_equal(np.sort(order), np.arange(len(order))))
        ok = True
        for i in np.where(~is_leaf)[0]:
            kids = children[i][children[i] >= 0]
            mine = np.sort(order[start[i]:start[i] + count[i]])
            union = np.sort(np.concatenate(
                [order[start[k]:start[k] + count[k]] for k in kids]))
            if not np.array_equal(mine, union):
                ok = False
                break
        print("every internal node = union of its children's slices:", ok)

        # 4. worked example: biggest leaf and its path to the root
        leaves = np.where(is_leaf)[0]
        big = leaves[np.argmax(count[leaves])]
        print("\n== Example ==")
        print(f"biggest leaf: tree node {big}, level {level[big]}, "
              f"mesh nodes = order[{start[big]}:{start[big] + count[big]}] = "
              f"{order[start[big]:start[big] + count[big]]}")
        path_up, node = [], big
        while node >= 0 and len(path_up) <= level.max() + 1:
            path_up.append(int(node))
            node = parent[node]
        print("path to root (leaf -> root):", path_up)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="converted", help="folder with the .h5 files")
    ap.add_argument("--file", help="dataset name, e.g. cylinder_flow (omit for overview)")
    ap.add_argument("--traj", type=int, default=0, help="which tree/trajectory to show")
    ap.add_argument("--rows", type=int, default=5, help="rows of each array to print")
    a = ap.parse_args()

    if a.file:
        show_tree(Path(a.dir) / f"{a.file.replace('.h5', '')}.h5", a.traj, a.rows)
    else:
        overview(a.dir)