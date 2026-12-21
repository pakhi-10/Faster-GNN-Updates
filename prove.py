"""
prove.py - print the variables stored inside a converted .h5 dataset.

  python prove.py cylinder_flow               # first trajectory
  python prove.py flag_simple --traj 3        # fourth trajectory
  python prove.py sfem --rows 4 --dir converted
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

MAX_FULL_READ = 2_000_000  # elements; larger arrays are only sampled


def find_tree_groups(f):
    found = []

    def visit(name, obj):
        if isinstance(obj, h5py.Group) and name.split("/")[-1] == "tree":
            found.append(name)

    f.visititems(visit)
    return sorted(found)


def describe(name, ds, rows):
    print(f"\n{name}   shape={ds.shape}   dtype={ds.dtype}")
    if ds.shape == ():
        print("  value:", ds[()])
        return
    if ds.size <= MAX_FULL_READ:
        view, note = np.asarray(ds[()]), ""
    else:
        view, note = np.asarray(ds[:1])[0], "  (large array: values/stats from index 0 of first axis)"
    if view.dtype.kind in "iufb" and view.size:
        print(f"  min={view.min():.6g}  max={view.max():.6g}  mean={view.mean():.6g}{note}")
    elif note:
        print(note)
    print("  first values:")
    print("  " + np.array2string(view[:rows], threshold=50, edgeitems=3).replace("\n", "\n  "))


def walk(g, prefix, rows):
    for key, obj in g.items():
        path = f"{prefix}/{key}"
        if isinstance(obj, h5py.Dataset):
            describe(path, obj, rows)
        else:
            print(f"\n[{path}/]")
            walk(obj, path, rows)


def tree_demo(g):
    need = ("level", "is_leaf", "count", "order", "start", "parent")
    if not all(k in g for k in need):
        return
        sl = ns = slice(None)
    if "tree_node_offsets" in g:   # per-timestep trees: show timestep 0
        tn, no = g["tree_node_offsets"][:2], g["node_offsets"][:2]
        sl, ns = slice(int(tn[0]), int(tn[1])), slice(int(no[0]), int(no[1]))
        print("\n(per-timestep trees: showing timestep 0)")
    level, is_leaf = g["level"][sl], g["is_leaf"][sl].astype(bool)
    count, start, parent = g["count"][sl], g["start"][sl], g["parent"][sl]
    order = g["order"][ns]
    leaves = np.where(is_leaf)[0]
    big = leaves[np.argmax(count[leaves])]
    kind = "octree" if g["center"].shape[1] == 3 else "quadtree"
    print("\n" + "=" * 60)
    print(f"TREE SUMMARY ({kind})")
    print(f"tree nodes={len(level)}  leaves={is_leaf.sum()}  depth={level.max()}  "
          f"mesh nodes={len(order)}  max nodes/leaf={count[leaves].max()}")
    print(f"biggest leaf = tree node {big}: mesh nodes = "
          f"order[{start[big]}:{start[big] + count[big]}] = {order[start[big]:start[big] + count[big]]}")
    path, node = [], big
    while node >= 0 and len(path) <= level.max() + 1:
        path.append(int(node))
        node = parent[node]
    print("path leaf -> root:", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="e.g. cylinder_flow")
    ap.add_argument("--dir", default="converted")
    ap.add_argument("--traj", type=int, default=0)
    ap.add_argument("--rows", type=int, default=5)
    a = ap.parse_args()

    path = Path(a.dir) / f"{a.dataset.replace('.h5', '')}.h5"
    with h5py.File(path, "r") as f:
        print(f"File: {path}   top-level keys: {list(f.keys())}")
        trees = find_tree_groups(f)
        if not trees:
            raise SystemExit("No 'tree' group found in this file.")
        tp = trees[a.traj]
        traj = tp.rsplit("/", 1)[0] if "/" in tp else "/"
        print(f"Trajectories with trees: {len(trees)}   showing: /{traj.strip('/')}")
        walk(f[traj], "/" + traj.strip("/"), a.rows)
        tree_demo(f[tp])